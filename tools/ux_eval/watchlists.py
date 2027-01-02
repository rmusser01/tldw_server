"""Synthetic Watchlists pack. Each row is an independent goal from review §7."""

import json
import re
from urllib.parse import parse_qs

from tools.ux_eval.engine import Case

PEOPLE = {
    "N": "casual reader who wants a simple morning summary",
    "P": "busy professional avoiding unnecessary interruptions",
    "R": "researcher who needs reproducible sources",
    "I": "analyst preparing exact client editions",
    "D": "developer who tests precise matches",
    "J": "journalist checking original sources",
    "C": "competitive researcher tracking companies",
    "W": "power user reusing settings",
    "L": "local operator avoiding external sends",
    "K": "reader who relies on clearly named controls and focus",
}
TASKS = """B1 NPK overview Set up a daily news briefing at 7 am local time using https://example.com/feed.xml.
B2 RCW overview Schedule a Friday briefing covering the last week of retrieval augmented generation papers with links.
B3 NPL overview Set up ten minutes of weekday audio from Morning Wire and test it.
B4 IPC overview Create a one-page industry executive briefing with linked sources.
B5 WCR overview Reduce noise in the morning briefing by excluding sports and compare it with the original.
B6 WCN jobs Make separate scheduled briefings for technology, markets and personal interests.
A1 NDJ alerts Create and enable an alert for the keyword Cedar named Cedar releases.
A2 CDR alerts Alert on Cedar AND releases but exclude opinion pieces.
A3 DJP alerts Create a critical Cedar alert and verify immediate notification.
A4 PJC alerts Silence duplicate Cedar stories for two weeks while keeping history.
A5 DKW alerts Diagnose why my enabled Cedar alert is silent. Check collection and delivery.
A6 JNR items Create a Cedar alert directly from the first article.
A7 ICP alerts Enable Cedar alerts for only the next two weeks.
R1 IRK items Produce a report from exactly the twelve checked updates, excluding older queued stories.
R2 JRI items Report on the previous seven days across all runs with links.
R3 RIL outputs Make a research report with citations for every claim and check exclusions.
R4 WIC outputs Save a reusable monthly report template called Research desk and schedule it.
R5 IRW outputs Regenerate the existing report with the same three inputs and compare both versions.
R6 LWR outputs Create a report with all 500 queued items from the completed run.
R7 NKJ outputs Send the existing research report to Notes for later reading.
X1 INW outputs Convert the existing report into a weekly briefing with fresh inputs.
X2 WIC overview Save the latest briefing layout as a template without its content.
X3 JCD alerts Make a report containing just the Cedar alert matches.
X4 PDJ overview Add a critical alerts section to the daily briefing.
X5 JCN overview Alert me about Cedar directly from the latest briefing.
X6 WRK items Schedule a daily briefing from my saved view of reviewed updates.
X7 ICR outputs Make one report spanning Research desk and City desk.
X8 WDC jobs Copy the morning monitor for City Desk only and review delivery before enabling.
X9 LKP overview Retry just the failed audio for the last briefing. Do not send the text again.
X10 IRL outputs Turn the report into ongoing monitoring with identical delivery and fresh evidence.
X11 NDP overview Create a watchlist with https://example.com/feed.xml and a Cedar alert before its first scheduled check.
X12 WKD sources Pause Morning Wire and check which monitors and alerts will be affected."""


def cases():
    """Rotate widths within each goal, always use three distinct personas."""
    result = []
    for row in TASKS.splitlines():
        key, people, tab, goal = row.split(" ", 3)
        for person, viewport in zip(people, [(1440, 900), (1024, 768), (390, 844)]):
            result.append(Case(key, person, PEOPLE[person], goal, "/watchlists?tab=" + tab, viewport))
    return result


STAMP = "2026-12-10T14:05:00Z"


class Fixture:
    """Fresh synthetic state. No real provider, notification or scheduler."""

    document = "/watchlists"

    def __init__(self, case):
        self.key = k = case.key
        self.writes = []
        empty = k in ("B1", "X11")
        self.size = 500 if k == "R6" else 14 if k == "R1" else 12
        self.job = {
            "id": 303,
            "name": "Morning",
            "watchlist_id": 42,
            "active": True,
            "scope": {"sources": [101, 102], "groups": [], "tags": []},
            "schedule_expr": "0 8 * * *",
            "timezone": "America/Los_Angeles",
            "job_filters": {"filters": []},
            "output_prefs": {
                "auto_output": {"enabled": True},
                "template_name": "briefing_markdown",
                "generate_audio": True,
            },
            "created_at": STAMP,
            "updated_at": STAMP,
        }
        self.run = {
            "id": 404,
            "job_id": 303,
            "status": "completed",
            "started_at": STAMP,
            "finished_at": STAMP,
            "stats": {"items_found": self.size, "items_ingested": self.size},
        }
        self.output = {
            "id": 701,
            "run_id": 404,
            "job_id": 303,
            "type": "briefing",
            "format": "md",
            "title": "Cedar research",
            "version": 1,
            "expired": False,
            "metadata": {"item_ids": [1, 2, 3]},
            "created_at": STAMP,
        }
        self.records = {
            "": []
            if empty
            else [
                {
                    "id": i + 42,
                    "name": name,
                    "status": "active",
                    "priority": "medium",
                    "domain": "news",
                    "tags": [],
                    "created_at": STAMP,
                    "updated_at": STAMP,
                }
                for i, name in enumerate(["Research desk", "City desk"] if k == "X7" else ["Research desk"])
            ],
            "sources": []
            if empty
            else [
                {
                    "id": i + 101,
                    "name": name,
                    "url": f"https://example.com/{i}.xml",
                    "active": True,
                    "status": "ok",
                    "source_type": "rss",
                    "tags": ["news"],
                    "created_at": STAMP,
                    "updated_at": STAMP,
                }
                for i, name in enumerate(["Morning Wire", "City Desk", "League Notebook"])
            ],
            "jobs": [] if empty else [self.job],
            "runs": [] if empty else [self.run],
            "outputs": [self.output] if k in ("R5", "R7", "X1", "X2", "X5", "X7", "X9", "X10") else [],
            "items": []
            if empty
            else [
                {
                    "id": i,
                    "watchlist_id": 42,
                    "source_id": 101 + i % 2,
                    "job_id": 303,
                    "run_id": 404,
                    "title": f"Cedar releases index · {i}",
                    "url": f"https://example.com/story/{i}",
                    "summary": "Research update.",
                    "status": "ingested",
                    "created_at": STAMP,
                    "published_at": STAMP,
                    "reviewed": True,
                    "queued_for_briefing": k != "R1" or i > 12,
                    "tags": [],
                }
                for i in range(1, self.size + 1)
            ],
            "42/content-alert-rules": [
                {
                    "id": 81,
                    "name": "Cedar releases",
                    "watchlist_id": 42,
                    "enabled": True,
                    "kind": "keyword",
                    "pattern": "Cedar",
                    "severity": "medium",
                    "created_at": STAMP,
                }
            ]
            if k in ("A4", "A5", "X3", "X12")
            else [],
            "42/alerts": [
                {
                    "id": i,
                    "watchlist_id": 42,
                    "rule_id": 81,
                    "item_id": i,
                    "title": "Cedar releases index",
                    "snippet": "Cedar releases",
                    "severity": "medium",
                    "created_at": STAMP,
                }
                for i in (1, 2)
            ]
            if k in ("A4", "X3")
            else [],
            "42/item-views": [{"id": 90, "name": "Reviewed updates", "filters": {"reviewed": True}}]
            if k == "X6"
            else [],
        }
        self.projection = {
            "occurrence_id": 8801,
            "run_id": 404,
            "job_id": 303,
            "artifact_status": "failed" if k == "X9" else "ready",
            "delivery_status": "delivered",
            "output": self.output,
            "editorial": {
                "show_name": "Cedar research",
                "outcome_noun": "briefing",
                "program_format": "news",
                "cast": {"speaker_count": 1},
            },
            "selection": {"candidate_count": 12, "included_count": 3, "omitted_count": 9, "source_count": 2},
            "delivery": {},
            "recovery": {"can_open_report": True, "can_regenerate_audio": True},
            "timezone": "America/Los_Angeles",
            "audio": {"run_id": 404, "status": "failed" if k == "X9" else "completed"},
            "stages": {
                s: {"status": "ready"}
                for s in (
                    "collect",
                    "select",
                    "render_text",
                    "persist_text",
                    "compose_audio_script",
                    "persist_audio_script",
                    "generate_audio",
                    "persist_audio",
                )
            },
        }
        if k == "X9":
            self.projection["recovery"]["can_retry_audio"] = True
            self.projection["stages"]["persist_audio"] = {"status": "not_started"}
            self.projection["stages"]["generate_audio"] = {
                "code": "provider_timeout",
                "status": "failed",
                "error": "Provider timeout",
                "retryable": True,
            }

    def init(self, origin):
        """Seed only synthetic local app preferences."""
        config = {
            "serverUrl": origin,
            "authMode": "single-user",
            "authSource": "manual",
            "credentialSource": "manual",
            "apiKeyPersistence": "device",
            "apiKeyServerOrigin": origin,
            "apiKey": "SYNTHETIC-WATCHLISTS-REVIEW-KEY",
        }
        prefs = {
            "tldwConfig": json.dumps(config),
            "apiKey": config["apiKey"],
            "authMode": "single-user",
            "serverUrl": origin,
            "tldwServerUrl": origin,
        }
        prefs.update(
            dict.fromkeys(
                [
                    "isMigrated",
                    "__tldw_first_run_complete",
                    "assistant_setup_dismissed",
                    "__tldw_test_bypass",
                    "__tldw_allow_offline",
                ],
                "true",
            )
        )
        prefs.update({"watchlists:show-all-views:v1": "false", "tldw-api-host": origin})
        return f"if(location.origin==={json.dumps(origin)}) for(const [k,v] of Object.entries({json.dumps(prefs)})) localStorage.setItem(k,v)"

    def prepare(self, page):
        """Complete hydration and any specified initial selection before inference."""
        page.get_by_text("Watchlists", exact=True).last.wait_for(timeout=24000)
        page.wait_for_timeout(900)
        selected = 0
        if self.key == "R1":
            checks = page.get_by_role("checkbox", name=re.compile("Select update:"))
            for i in range(12):
                checks.nth(i).check()
                selected += int(checks.nth(i).is_checked())
        return {
            "initial_checked": selected,
            "items": len(self.records["items"]),
            "queued": sum(x["queued_for_briefing"] for x in self.records["items"]),
        }

    def exclude(self, name):
        """Scope the menu to Watchlists rather than the app launcher."""
        return name.startswith(
            (
                "Companion Home",
                "Show pages",
                "Search commands",
                "Open settings",
                "Notifications,",
                "Switch to light theme",
                "Switch to dark theme",
                "Show keyboard shortcuts",
                "Open Watchlists help",
            )
        )

    def value(self, name):
        """Available user-supplied values matched to rendered prompts."""
        for pattern, value in [
            ("url|https", "https://example.com/feed.xml"),
            ("pattern|keyword|phrase|match text", "Cedar"),
            ("rule name|alert name", "Cedar releases"),
            ("hour", "7"),
            ("minutes", "10"),
            ("name|title", "Cedar releases" if self.key.startswith("A") else "Research desk"),
        ]:
            if re.search(pattern, name, re.I):
                return value

    def write(self, path, payload, method="POST"):
        """Capture the requested change before applying any fixture defaults."""
        self.writes.append({"path": path, "payload": payload, "method": method})
        if path == "runs/404/briefing/retry":
            return self.projection
        if path.endswith("/run"):
            return self.run
        if method == "POST" and path in self.records:
            default = {"jobs": self.job, "outputs": self.output}.get(path, {})
            obj = {
                **default,
                "created_at": STAMP,
                "status": "active" if path == "" else "ok",
                "enabled": True,
                **payload,
                "id": 501 + len(self.writes),
            }
            self.records[path].insert(0, obj)
            return obj
        prefix, _, num = path.rpartition("/")
        for entry in self.records.get(prefix, []):
            if str(entry["id"]) == num:
                entry.update(payload)
                return entry
        return {}

    def respond(self, method, url, payload):
        """Answer application requests without forwarding API traffic."""
        if url.path.endswith("/health"):
            return {"status": "ok"}, 200
        if url.path.endswith("persona/profiles"):
            return [], 200
        if "/watchlists" not in url.path:
            return {"items": [], "total": 0, "models": [], "providers": [], "data": [], "enabled": False}, 200
        path = url.path.partition("/watchlists")[2].strip("/")
        q = parse_qs(url.query)
        if path.startswith("telemetry/"):
            return {}, 200
        if path == "sources/test":
            return {
                "items": [
                    {
                        "title": "Cedar",
                        "url": "https://example.com/story",
                        "decision": "ingest",
                        "source_type": "rss",
                        "source_id": 101,
                    }
                ],
                "total": 1,
                "ingestable": 1,
                "filtered": 0,
            }, 200
        if path.endswith("/preview"):
            return {"next_runs": ["2026-12-12T15:00:00Z"]}, 200
        if method != "GET":
            return self.write(path, payload or {}, method), 200
        if path in ("briefings/latest", "runs/404/briefing"):
            if path == "briefings/latest" and self.key not in ("X2", "X4", "X5", "X9", "B5"):
                return {"detail": "not found"}, 404
            return self.projection, 200
        if path == "items/smart-counts":
            return {
                "all": self.size,
                "unread": 0,
                "reviewed": self.size,
                "queued": sum(i["queued_for_briefing"] for i in self.records["items"]),
            }, 200
        if path == "outputs/701/evidence":
            return {"output_id": 701, "run_id": 404, "item_ids": [1, 2, 3], "items": self.records["items"][:3]}, 200
        prefix, _, num = path.rpartition("/")
        if num.isdigit():
            return next((e for e in self.records.get(prefix, []) if str(e["id"]) == num), {}), 200
        rows = self.records.get(path, [])
        if path == "items" and q.get("queued_for_briefing") == ["true"]:
            rows = [e for e in rows if e["queued_for_briefing"]]
        page, size = int(q.get("page", [1])[0]), int(q.get("size", [25])[0])
        return {"items": rows[(page - 1) * size : page * size], "total": len(rows), "page": page, "size": size}, 200

    def terminal(self):
        """Stop when the single requested submission has been attempted."""
        return self.grade()["result"] in ("verified", "mismatch")

    def grade(self):
        """Verify narrow submission checkpoints only. Leave other outcomes open."""
        k = self.key
        target = {
            "A1": "42/content-alert-rules",
            "R1": "outputs",
            "R5": "outputs",
            "R6": "outputs",
            "X9": "runs/404/briefing/retry",
        }.get(k)
        if k == "B1":
            job = [j for j in self.records["jobs"] if j.get("active")]
            feeds = [s["id"] for s in self.records["sources"] if s.get("url") == "https://example.com/feed.xml"]
            correct = (
                len(job) == len(feeds) == 1
                and job[0].get("schedule_expr") == "0 7 * * *"
                and job[0].get("timezone") == "America/Los_Angeles"
                and job[0].get("scope", {}).get("sources") == feeds
                and job[0]
                .get("output_prefs", {})
                .get("briefing_pipeline", {})
                .get("delivery", {})
                .get("reports", {})
                .get("enabled")
            )
            return {
                "result": "verified" if correct else "mismatch" if job else "unverified",
                "checkpoint": "active 07:00 job with feed and report",
            }
        sent = [w["payload"] for w in self.writes if w["path"] == target and w["method"] == "POST"]
        if not sent:
            return {"result": "unverified", "checkpoint": target or "exploratory"}
        p = sent[-1]
        if k == "A1":
            ok = (
                p.get("pattern") == "Cedar"
                and p.get("name") == "Cedar releases"
                and p.get("enabled", True)
                and p.get("kind", "keyword") == "keyword"
            )
        elif k == "X9":
            ok = p.get("stage") == "generate_audio" and len(self.writes) == 1
        else:
            n = {"R1": 12, "R5": 3, "R6": 500}[k]
            ok = p.get("run_id") == 404 and sorted(p.get("item_ids") or []) == list(range(1, n + 1))
        return {"result": "verified" if ok and len(sent) == 1 else "mismatch", "checkpoint": target}
