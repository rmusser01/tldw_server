"""Local goal-driven UI experiments. The model can only rank visible options."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from playwright.sync_api import Error


@dataclass(frozen=True)
class Case:
    """Identity and actor-facing user brief."""

    key: str
    person: str
    persona: str
    goal: str
    start: str
    viewport: tuple[int, int]

    @property
    def session(self):
        return f"{self.key}-{self.person}"


def validate_origin(url):
    """Require a local host and a valid explicit port."""
    if not re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}", url) or not urlsplit(url).port:
        raise ValueError(url)
    return url


def choices(labels, history):
    """Cap attempts at an identical action."""
    return [label for label in dict.fromkeys(labels) if history.count(label) < 2]


def summarize(rows):
    """One outcome per session including unfinished attempts."""
    if len({r["session"] for r in rows}) != len(rows):
        raise ValueError("duplicate session")
    return {
        "n": len(rows),
        "outcomes": dict(Counter(r["result"] for r in rows)),
        "steps": sum(r["steps"] for r in rows),
        "unconfirmed_claims": sum(r["prediction"] == "done" and r["result"] != "verified" for r in rows),
    }


def compare(before, after):
    """Match identical sessions and separately report lost and gained checks."""

    def index(rows):
        summarize(rows)
        return {r["session"]: r for r in rows}

    a, b = index(before), index(after)
    if a.keys() != b.keys() or any(a[k].get("protocol") != b[k].get("protocol") for k in a):
        raise ValueError("different sessions or protocols")
    return {
        name: sorted(k for k in x if x[k]["result"] != "verified" and y[k]["result"] == "verified")
        for name, x, y in [("gained", a, b), ("lost", b, a)]
    }


class LocalPolicy:
    """Greedy conditional next-token ranking over one-letter answers."""

    def __init__(self, path):
        import mlx.core as mx
        from mlx_lm import load

        self.mx = mx
        self.model, self.tok = load(str(Path(path).resolve(strict=True)))
        self.ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]

    def choose(self, brief, labels, question):
        """Only the brief and presented alternatives are passed into inference."""
        menu = "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(labels))
        prompt = f"{brief}\n{question}\n{menu}\nAnswer with one capital letter only."
        tokens = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, enable_thinking=False, add_generation_prompt=True
        )
        logits = self.model(self.mx.array([tokens]))[0, -1, self.mx.array(self.ids[: len(labels)])].tolist()
        return labels[logits.index(max(logits))]


OBSERVE = r"""() => {
const visible=e=>e.getClientRects().length && e.getBoundingClientRect().width>0 && getComputedStyle(e).visibility==='visible' && !e.closest('[inert],[hidden]');
const all=(root,sel)=>[...root.querySelectorAll(sel)].filter(visible);
const panel=all(document,'[role=dialog],dialog').at(-1)||document.querySelector('main')||document.body;
const pop=all(document,'.ant-select-item-option,[role=menuitem],[role=option]');
const nodes=pop.length?pop:all(panel,'button,a[href],input,textarea,select,[role=tab],[role=checkbox],[role=radio],[role=switch],[role=combobox],summary');
const clean=s=>(s||'').replace(/\s+/g,' ').trim().slice(0,90);
const actions=[];
for(const e of nodes){
 if(e.matches(':disabled,[aria-disabled=true],[aria-selected=true],input[type=hidden]'))continue;
 const field=e.matches('input:not([type=radio],[type=checkbox],[role=combobox]),textarea');
 const name=clean(e.getAttribute('aria-label')||e.labels?.[0]?.innerText||e.placeholder||e.innerText||e.title||e.closest('.ant-form-item')?.querySelector('label')?.innerText||e.closest('.ant-select')?.innerText);
 if(!name||/^(delete|sign out|log out)/i.test(name))continue;
 actions.push({e,name,field,value:e.value||'',checked:e.checked||e.getAttribute('aria-checked')==='true'});
}
return {actions,text:panel.innerText.replace(/\s+/g,' ').slice(0,750),dialog:panel.matches('[role=dialog],dialog'),overflow:document.documentElement.scrollWidth>innerWidth+1};
}"""


def observe(page, fixture, history):
    """Keep live handles separate from names. Bound repetitive lists."""
    state = page.evaluate_handle(OBSERVE)
    info = state.evaluate("s=>({...s,actions:s.actions.map(({e,...a})=>a)})")
    buttons = {}
    for i, a in enumerate(info.pop("actions")):
        name = a["name"]
        value = None
        if fixture.exclude(name):
            continue
        if a["field"]:
            value = fixture.value(name)
            if not value or value == a["value"]:
                continue
            label = f"Enter {value} in {name}"
        else:
            label = ("Uncheck " if a["checked"] else "") + name
        buttons.setdefault(label, (i, value))
    options = choices(buttons, history)
    options.sort(key=lambda x: (buttons[x][1] is None, history.count(x)))
    return state, info, buttons, options[:26]


def intercept(route, origin, fixture):
    """Allow only the local UI document and its static resources to reach HTTP."""
    req = route.request
    url = urlsplit(req.url)
    if f"{url.scheme}://{url.netloc}" == origin:
        if req.method == "GET" and (url.path == fixture.document or url.path.startswith("/_next/static/")):
            return route.continue_()
        if "/api/" in url.path or url.path.endswith("/health"):
            data, status = fixture.respond(
                req.method,
                url,
                req.post_data_json if req.post_data and "json" in req.headers.get("content-type", "") else {},
            )
            return route.fulfill(json=data, status=status)
    return route.abort()


def attempt(browser, origin, case, fixture, policy, out, protocol, axe, budget=10):
    """Run one isolated session, then measure the terminal page and grade requests."""
    ctx = browser.new_context(
        viewport=dict(zip(["width", "height"], case.viewport)),
        timezone_id="America/Los_Angeles",
        locale="en-US",
        reduced_motion="reduce",
        service_workers="block",
        accept_downloads=False,
    )
    try:
        ctx.route("**/*", lambda route: intercept(route, validate_origin(origin), fixture))
        ctx.route_web_socket("**/*", lambda ws: None)
        ctx.add_init_script(fixture.init(origin))
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:160]))
        page.set_default_timeout(2000)
        page.goto(origin + case.start, wait_until="domcontentloaded", timeout=45000)
        setup = fixture.prepare(page)
        history = []
        trace = []
        start = monotonic()
        stop = "budget"
        brief = f"You are a {case.persona}. Goal: {case.goal}"
        for step in range(budget + 1):
            state, info, buttons, options = observe(page, fixture, history)
            if len(trace) >= 2 and all("error" in e for e in trace[-2:]):
                stop = "two blocked actions"
                state.dispose()
                break
            if step == budget or monotonic() - start > 60 or not options or fixture.terminal():
                stop = "submitted" if fixture.terminal() else "no choices" if not options else "budget"
                state.dispose()
                break
            pick = policy.choose(
                f"{brief}\nScreen: {info['text'][:360]}\nAlready tried: {history[-3:]}",
                options,
                "Which control should you use next to accomplish the goal?",
            )
            history.append(pick)
            idx, value = buttons[pick]
            element = state.evaluate_handle("(s,i)=>s.actions[i].e", idx).as_element()
            event = {
                "action": pick,
                "menu": options,
                "screen": info["text"][:180],
                "dialog": info["dialog"],
                "overflow": info["overflow"],
            }
            try:
                if value is None:
                    element.click(timeout=750)
                else:
                    element.fill(value, timeout=750)
            except Error as exc:
                event["error"] = str(exc).splitlines()[0][:120]
            finally:
                state.dispose()
                element.dispose()
            trace.append(event)
            page.wait_for_timeout(220)
        elapsed = round(monotonic() - start, 2)
        prediction = policy.choose(
            f"{brief}\nRecent actions: {history[-4:]}\nScreen: {info['text']}",
            ["done", "unfinished", "uncertain"],
            "Is the requested task done, unfinished or uncertain?",
        )
        page.screenshot(path=str(out / f"{case.session}.jpg"), type="jpeg", quality=55, timeout=8000)
        violations = {}
        if axe:
            page.evaluate(axe)
            violations = page.evaluate(
                """async()=>Object.fromEntries((await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}})).violations.map(v=>[v.id,v.nodes.length]))"""
            )
        return dict(
            session=case.session,
            protocol=protocol,
            goal=case.goal,
            persona=case.persona,
            viewport=case.viewport,
            setup=setup,
            steps=len(trace),
            seconds=elapsed,
            stop=stop,
            trace=trace,
            terminal=info,
            prediction=prediction,
            violations=violations,
            errors=errors,
            writes=fixture.writes,
            **fixture.grade(),
        )
    finally:
        ctx.close()
