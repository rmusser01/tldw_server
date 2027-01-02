"""Put the frozen pairs through the real comparison and score them. Run it by hand: it calls the configured model.

    python -m tldw_Server_API.tests.Research_Workspace.disagreement_run OUT.jsonl [--pairs pair-02,pair-05]
        [--parallel 2] [--call-seconds 60] [--dev]

CLAIMS_VERIFICATION_PROVIDER and CLAIMS_VERIFICATION_MODEL choose the model, as for the server. The model sees the
question and the two texts, never a label, an ID or a file name. Finished pairs in OUT.jsonl are kept, so a stopped run
can go on.

Tune prompts and rules only on --dev, which runs disagreement_dev_pairs.json and prints each expected label. The frozen
pairs are for measuring.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tldw_Server_API.app.core.AuthNZ.initialize import ensure_authnz_schema_ready_once
from tldw_Server_API.app.core.Claims_Extraction import claims_engine
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides
from tldw_Server_API.app.core.Research_Workspace import comparison_evidence as evidence
from tldw_Server_API.app.core.Research_Workspace.disagreements import Scope, relate
from tldw_Server_API.tests.Research_Workspace.disagreement_eval import evaluate, inputs

_DEV = Path(__file__).with_name("disagreement_dev_pairs.json")


def pair_label(labels: Iterable[str]) -> str:
    """One label for two texts that can hold several findings. A conflict anywhere counts, as the owner would see it."""
    found = set(labels)
    return next((x for x in ("direct_conflict", "context_difference", "agreement") if x in found), "unresolved")


def select(left: str, right: str) -> evidence.Selection:
    """Give two texts the shape of an owner's two selected sources."""
    keys = ("left", "right")
    links = [
        {"id": key, "selected": True, "media_id": n, "version": 1, "source_type": "media"}
        for n, key in enumerate(keys, 1)
    ]
    rows = {
        n: {"id": n, "uuid": f"doc-{n}", "version": 1, "owner_user_id": 1, "content": text}
        for n, text in enumerate((left, right), 1)
    }
    db = SimpleNamespace(owner_user_id="1", workspace_store=SimpleNamespace(list_workspace_sources=lambda _: links))
    media = SimpleNamespace(get_media_by_id=lambda mid, **_: rows.get(mid))
    return evidence.resolve_selection(db, media, "evaluation", keys)


async def predict(question: str, left: str, right: str, *, analyze_fn: Any = None) -> dict:
    """Run one comparison without any scope from the owner. An unread source makes the pair a failure, not a label."""
    selection = select(left, right)
    result = await evidence.extract_positions(selection, question, Scope(), analyze_fn=analyze_fn)
    relations = relate(result.positions, result.wordings).relations
    unread = [s.source_id for s in result.searches if s.state == "incomplete"]
    return {
        **(
            {"failure": f"incomplete: {', '.join(unread)}"}
            if unread
            else {"label": pair_label(r.label for r in relations)}
        ),
        "policy": selection.policy_digest,
        "searches": [asdict(s) for s in result.searches],
        "positions": [
            {
                **{n: getattr(p, n) for n in ("source_id", "assertion", "direction", "status")},
                "scope": {k: v for k, v in asdict(p.scope).items() if v is not None},
                "gaps": dict(p.scope_gaps),
            }
            for p in result.positions
        ],
        "relations": [{n: getattr(r, n) for n in ("label", "explanation", "tags", "unknown")} for r in relations],
    }


async def main() -> None:
    """Run the pairs that have no result yet, then score a complete set."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pairs", default="")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--call-seconds", type=float, help="allow a slow local model more time per call")
    parser.add_argument("--dev", action="store_true", help="run the development pairs, not the frozen ones")
    options = parser.parse_args()
    known = json.loads(_DEV.read_text(encoding="utf-8")) if options.dev else []
    pairs, expected = known or inputs(), {pair["id"]: pair["label"] for pair in known}
    if options.call_seconds:
        claims_engine.CLAIMS_PROVIDER_CALL_TIMEOUT_SECONDS = options.call_seconds
    wanted = set(filter(None, options.pairs.split(",")))
    provider, model, temperature = evidence.judge_config()
    await ensure_authnz_schema_ready_once()  # The provider's key is looked up there first.

    def finished() -> dict[str, dict]:
        lines = options.out.read_text(encoding="utf-8").splitlines() if options.out.exists() else []
        return {row["id"]: row for row in map(json.loads, lines) if "label" in row}

    done, limit = finished(), asyncio.Semaphore(options.parallel)

    async def run(pair: dict[str, str]) -> None:
        async with limit:
            started = time.monotonic()
            try:
                answer = await predict(pair["question"], pair["left"], pair["right"])
            except Exception as exc:  # noqa: BLE001 - one failed pair is recorded and must not end the others
                answer = {"failure": f"{type(exc).__name__}: {exc}"[:300]}
        row = {"id": pair["id"], **answer, "seconds": round(time.monotonic() - started, 1)}
        row |= {"provider": provider, "model": model, "temperature": temperature}
        with options.out.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        wanted_label = f"(expected {expected[row['id']]})" if row["id"] in expected else ""
        print(row["id"], row.get("label") or row["failure"], wanted_label, row["seconds"], flush=True)

    todo = [p for p in pairs if p["id"] not in done and (not wanted or p["id"] in wanted)]
    async with standalone_llm_provider_overrides():
        await asyncio.gather(*map(run, todo))
    rows = finished()
    if len({(r["provider"], r["model"], r["temperature"], r["policy"]) for r in rows.values()}) > 1:
        raise SystemExit("The file mixes results from different models or rules. Start a new one.")
    print(dict(Counter(r["label"] for r in rows.values())), f"{len(rows)} of {len(pairs)} pairs have a label")
    if not options.dev and len(rows) == len(pairs):
        print(json.dumps(evaluate([{"id": k, "label": r["label"]} for k, r in rows.items()]), indent=1))


if __name__ == "__main__":
    asyncio.run(main())
