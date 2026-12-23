"""Create and inspect synthetic Jobs and Kanban data in managed Playwright stores."""

import hashlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path


def temporary_store(path: Path) -> Path:
    """Restrict direct fixture access to Playwright's temporary SQLite storage."""
    resolved = path.resolve()
    if not resolved.is_relative_to(Path(os.environ["ADMIN_E2E_TEMP_ROOT"]).resolve()):
        raise ValueError("Expected a temporary Playwright store")
    return resolved


def failed_jobs(token: str) -> list[dict[str, str | int]]:
    """Fail one job in each domain with a retry budget and no registered consumer."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    manager = JobManager(db_path=temporary_store(Path(os.environ["JOBS_DB_PATH"])), backend="sqlite")
    jobs = []
    worker = "admin-e2e"
    for domain in ("admin-e2e-alpha", "admin-e2e-beta"):
        job_type = f"fixture-{token}"
        scope = {"domain": domain, "queue": "default", "job_type": job_type}
        job = manager.create_job(**scope, payload={}, owner_user_id=worker)
        claimed = manager.acquire_next_job(**scope, worker_id=worker, lease_seconds=60)
        if not claimed or claimed["id"] != job["id"]:
            raise RuntimeError("Unable to claim the synthetic job")
        if not manager.fail_job(
            job["id"],
            worker_id=worker,
            lease_id=claimed["lease_id"],
            error="Synthetic fixture failure",
            retryable=False,
        ):
            raise RuntimeError("Unable to fail the synthetic job")
        jobs.append({"id": job["id"], "domain": domain, "job_type": job_type})
    return jobs


def index_snapshot(user_id: int, token: str, *, seed: bool) -> dict[str, object]:
    """Seed separate FTS segments and read the searchable cards after each commit."""
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB

    path = temporary_store(DatabasePaths.resolve_kanban_db_path(user_id))
    if seed:
        with closing(KanbanDB(str(path), str(user_id))) as db:
            board = db.create_board(token, client_id=token)
            queue = db.create_list(board["id"], "Ready", client_id=token)
            for index in range(3):
                db.create_card(queue["id"], f"{token} {user_id} {index}", client_id=f"{token}-{index}")
    with closing(KanbanDB(str(path), str(user_id), existing_only=True)) as db:
        cards, count = db.search_cards(token)
        if count != 3:
            raise RuntimeError(f"Expected three searchable cards, got {count}")
    return {
        "digest": hashlib.sha256(path.read_bytes()).hexdigest(),
        "titles": sorted(card["title"] for card in cards),
    }


if __name__ == "__main__":
    if os.environ.get("ENABLE_ADMIN_E2E_TEST_MODE") != "true":
        raise RuntimeError("Requires the managed Playwright backend")
    action, key, *users = sys.argv[1:]
    if action == "jobs":
        print(json.dumps(failed_jobs(key)))
    elif action in {"cards", "read"}:
        print(json.dumps([index_snapshot(int(uid), key, seed=action == "cards") for uid in users]))
    else:
        raise ValueError("Unknown fixture action")
