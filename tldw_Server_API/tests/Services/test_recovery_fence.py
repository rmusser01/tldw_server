"""Recovery fence contracts. No production stores or recovery operations."""
import hashlib
import os
import select
import subprocess
import sys
import time
from dataclasses import replace

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="local POSIX fence")

EVIDENCE = "a" * 64


def test_documented_controller_uses_the_worker_fence():
    from tldw_Server_API.app.core import recovery_fence as documented
    from tldw_Server_API.app.core.Utils import recovery_fence as worker

    assert documented.Controller is worker.Controller
    assert documented.Refused is worker.Refused
    assert documented.require_connection is worker.require_connection
    assert documented.ExternalPolicy is worker.ExternalPolicy
    assert documented.RecoveryRecord is worker.RecoveryRecord
    assert documented.RecoverySources is worker.RecoverySources


@pytest.fixture
def strict(fence):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    gate, local = fence
    controller = gate.Controller(local.root.parent / "strict")
    key = Ed25519PrivateKey.generate()
    controller.initialize(1, policy=gate.ExternalPolicy(
        key.public_key().public_bytes_raw().hex(), EVIDENCE, ("scheduler", "legacy"), ("hub", "jobs")
    ))

    base = local.root.parent
    (base / "snapshot").write_bytes(b"archive")
    (base / "hub").write_bytes(
        b'{"event":{"revoke":true},"position":8,"store":"hub"}\n'
        b'{"event":{"deny":true},"position":9,"store":"hub"}\n'
    )
    (base / "jobs").write_bytes(b"")
    sources = gate.RecoverySources(base / "snapshot", {s: base / s for s in ("hub", "jobs")})

    def sign(phase, roster=(), **changes):
        record = gate.RecoveryRecord(
            artifact=hashlib.sha256(sources.artifact.read_bytes()).hexdigest(),
            history={s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in sources.history.items()},
            positions={"hub": (7, 9), "jobs": (20, 20)}, sources=sources,
            excluded=("legacy", "scheduler"), report="e" * 64, expires=int(time.time()) + 60,
        )
        record = replace(record, **changes)
        return replace(record, signature=key.sign(record.message(controller.state(), phase, roster)))

    return gate, controller, sign


@pytest.mark.parametrize("change", ["artifact", "tamper", "missing", "link", "gap", "repeat",
                                     "wrong_store", "truncated", "extra", "empty", "bad_json"])
def test_external_verifies_actual_bytes_and_signed_coverage(strict, change):
    gate, controller, sign = strict
    state = controller.quiesce(0)
    proof = sign("excluded")
    hub = proof.sources.history["hub"]
    first, last = hub.read_bytes().splitlines(keepends=True)
    if change == "artifact":
        proof.sources.artifact.write_bytes(b"changed")
    elif change == "tamper":
        hub.write_bytes(first.replace(b"true", b"false") + last)
    elif change == "missing":
        hub.unlink()
    elif change == "link":
        hub.rename(hub.with_suffix(".real"))
        hub.symlink_to(hub.with_suffix(".real"))
    else:
        # Even a correctly signed digest cannot excuse a broken sequence.
        hub.write_bytes({
            "gap": last, "repeat": first + first, "truncated": first,
            "extra": first + last + last, "empty": b"",
            "wrong_store": first.replace(b"hub", b"jobs") + last,
            "bad_json": first + b"not an event\n",
        }[change])
        proof = sign("excluded")
    with pytest.raises(gate.Refused):
        controller.advance(1, "excluded", proof)
    assert controller.state() == state


def test_external_record_cannot_override_source_verification(strict):
    gate, controller, sign = strict

    class Unchecked(gate.RecoveryRecord):
        def verify_sources(self):
            pass

    controller.quiesce(0)
    proof = sign("excluded")
    proof.sources.artifact.unlink()
    with pytest.raises(gate.Refused):
        controller.advance(1, "excluded", Unchecked(**vars(proof)))


def test_external_checks_again_at_replacement_and_release(strict, monkeypatch):
    gate, controller, sign = strict
    monkeypatch.setenv("TLDW_RECOVERY_DIR", str(controller.root))
    controller.quiesce(0)
    proof = sign("excluded")
    for bad in (replace(proof, sources=None), sign("excluded", positions={"hub": (7, 9)}),
                sign("excluded", positions={"hub": (7, 9), "jobs": (True, True)})):
        with pytest.raises(gate.Refused):
            controller.advance(1, "excluded", bad)
    controller.advance(1, "excluded", proof)
    shifted = sign("replacement", positions={"hub": (7, 9), "jobs": (21, 21)})
    with pytest.raises(gate.Refused), controller.replacement(2, evidence=shifted):
        pytest.fail("identical empty bytes cannot move the sealed checkpoint")
    permit = sign("replacement")
    permit.sources.artifact.write_bytes(b"other")
    with pytest.raises(gate.Refused), controller.replacement(2, evidence=permit):
        pytest.fail("changed artifact admitted")
    permit.sources.artifact.write_bytes(b"archive")
    with controller.replacement(2, evidence=permit):
        pass
    for phase in ("replaced", "reconciled", "cold"):
        controller.advance(controller.state()["revision"], phase, sign(phase))
    roster = [gate.start_worker()]
    controller.advance(controller.state()["revision"], "verified", sign("verified", roster), roster=roster)
    release = sign("released")
    release.sources.history["jobs"].write_bytes(b"late commit\n")
    with pytest.raises(gate.Refused):
        controller.advance(controller.state()["revision"], "released", release)
    assert not gate.admitted()


def test_external_evidence_cannot_be_skipped_or_replayed(strict, monkeypatch):
    gate, controller, sign = strict
    monkeypatch.setenv("TLDW_RECOVERY_DIR", str(controller.root))
    controller.quiesce(0)
    proof = sign("excluded")
    for invalid in (
        EVIDENCE, replace(proof, report="f" * 64), sign("excluded", excluded=("legacy",)),
        sign("excluded", history={"jobs": "d" * 64}), sign("excluded", expires=1),
        sign("replaced"), replace(proof, signature=b""),
    ):
        with pytest.raises(gate.Refused):
            controller.advance(1, "excluded", invalid)
    controller.advance(1, "excluded", proof)
    with pytest.raises(gate.Refused):
        controller.advance(2, "replaced", sign("replaced"))
    for invalid in (None, proof, sign("replacement", artifact="f" * 64)):
        with pytest.raises(gate.Refused), controller.replacement(2, evidence=invalid):
            pytest.fail("invalid evidence opened replacement")
    permit = sign("replacement")
    with pytest.raises(InterruptedError), controller.replacement(2, evidence=permit):
        raise InterruptedError
    with pytest.raises(gate.Refused), controller.replacement(3, evidence=permit):
        pytest.fail("replayed approval")
    with pytest.raises(gate.Refused):
        controller.advance(3, "replaced", sign("replaced"))
    with controller.replacement(3, evidence=sign("replacement")):
        gate.require_replacement()
    rev = controller.state()["revision"]
    with pytest.raises(gate.Refused):
        controller.advance(rev, "replaced", sign("replaced", history={"hub": "f" * 64, "jobs": "d" * 64}))
    controller.advance(rev, "replaced", sign("replaced"))
    controller.advance(rev + 1, "draining", EVIDENCE)
    with pytest.raises(gate.Refused):
        controller.advance(rev + 2, "excluded", proof)


def test_external_expiry_during_publish_consumes_revision(strict, monkeypatch):
    from types import SimpleNamespace

    gate, controller, sign = strict
    monkeypatch.setenv("TLDW_RECOVERY_DIR", str(controller.root))
    controller.quiesce(0)
    controller.advance(1, "excluded", sign("excluded"))
    permit = sign("replacement")
    publish = gate._publish

    def delayed(*args):
        publish(*args)
        monkeypatch.setattr(gate, "time", SimpleNamespace(time=lambda: permit.expires))

    monkeypatch.setattr(gate, "_publish", delayed)
    with pytest.raises(gate.Refused), controller.replacement(2, evidence=permit):
        pytest.fail("expired during publication")
    assert controller.state()["revision"] == 3
    assert controller.state()["finished"] is False


def test_external_writer_blocks_exclusion_and_stale_restart(strict, monkeypatch, tmp_path):
    gate, controller, sign = strict
    monkeypatch.setenv("TLDW_RECOVERY_DIR", str(controller.root))

    def cycle(stale=None):
        def step(phase, roster=None):
            controller.advance(controller.state()["revision"], phase, sign(phase, roster or ()), roster=roster)

        controller.quiesce(controller.state()["revision"])
        if stale:
            with pytest.raises(gate.Refused):
                controller.advance(controller.state()["revision"], "excluded", stale)
        step("excluded")
        with controller.replacement(controller.state()["revision"], evidence=sign("replacement")):
            pass
        for phase in ("replaced", "reconciled", "cold"):
            step(phase)
        worker = gate.start_worker()
        with pytest.raises(gate.Refused):
            controller.advance(controller.state()["revision"], "verified", sign("verified"), roster=[worker])
        step("verified", [worker])
        step("released")
        return controller.state()["generation"]

    generation = cycle()
    target = tmp_path / "observed"
    code = """
import sys
from pathlib import Path
from tldw_Server_API.app.core.recovery_fence import Controller, Refused
try:
    with Controller(Path(sys.argv[1])).external_writer("scheduler", sys.argv[2]):
        print("writing", flush=True)
        if input() == "finish":
            Path(sys.argv[3]).write_text("committed")
except Refused:
    print("closed", flush=True)
"""
    args = [sys.executable, "-B", "-c", code, str(controller.root), generation, str(target)]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert _line(proc) == "writing"
            advance(controller, "draining")
            gate._close_lock(gate._process.participant.fd)
            gate._process.participant = None
            assert subprocess.check_output(args, text=True, timeout=10).strip() == "closed"
            stale = sign("excluded")
            with pytest.raises(gate.Refused):
                controller.quiesce(controller.state()["revision"])
            proc.communicate("finish\n", timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
    assert target.read_text() == "committed"
    assert subprocess.check_output(args, text=True, timeout=10).strip() == "closed"
    with pytest.raises(gate.Refused):
        controller.advance(controller.state()["revision"], "excluded", stale)
    assert cycle(stale) != generation
    assert subprocess.check_output(args, text=True, timeout=10).strip() == "closed"
    with pytest.raises(gate.Refused), controller.external_writer("unknown", controller.state()["generation"]):
        pytest.fail("unlisted writer")


def _line(process):
    if not select.select([process.stdout], [], [], 15)[0]:
        process.kill()
        pytest.fail("consumer did not report readiness")
    return process.stdout.readline().strip()


@pytest.fixture
def fence(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Utils import recovery_fence as gate

    root = tmp_path / "control"
    monkeypatch.setenv("TLDW_RECOVERY_DIR", str(root))
    monkeypatch.setattr(gate._process, "participant", None)
    controller = gate.Controller(root)
    controller.initialize(1)
    yield gate, controller
    if gate._process.participant is not None:
        gate._close_lock(gate._process.participant.fd)


def advance(controller, phase):
    return controller.advance(controller.state()["revision"], phase, EVIDENCE)


def cold(controller):
    for phase in ("excluded", "replaced", "reconciled", "cold"):
        advance(controller, phase)


def release(gate, controller):
    identity = gate.start_worker()
    controller.advance(controller.state()["revision"], "verified", EVIDENCE, roster=[identity])
    assert not gate.admitted()
    advance(controller, "released")
    assert gate.admitted()


def test_restart_exclusion_and_stale_controller(fence):
    gate, controller = fence
    with pytest.raises(gate.Refused):
        gate.start_worker()
    cold(controller)
    release(gate, controller)
    revision = controller.state()["revision"]
    advance(controller, "draining")
    assert not gate.admitted()
    gate.require_connection()
    with pytest.raises(gate.Refused):
        controller.advance(revision, "draining", EVIDENCE)
    with pytest.raises(gate.Refused):
        advance(controller, "excluded")
    assert controller.state()["phase"] == "draining"


def test_interruption_and_missing_evidence_never_reopen(fence):
    gate, controller = fence
    advance(controller, "excluded")
    advance(controller, "replaced")
    restarted = gate.Controller(controller.root)
    with pytest.raises(gate.Refused):
        advance(restarted, "released")
    with pytest.raises(gate.Refused):
        restarted.advance(restarted.state()["revision"], "reconciled", "")
    with pytest.raises(gate.Refused):
        gate.start_worker()
    assert not gate.admitted()


def test_missing_roster_and_replacement_after_verification(fence):
    gate, controller = fence
    cold(controller)
    with pytest.raises(gate.Refused):
        controller.advance(controller.state()["revision"], "verified", EVIDENCE, roster=["b" * 32])
    worker = gate.start_worker()
    controller.advance(controller.state()["revision"], "verified", EVIDENCE, roster=[worker])
    gate._close_lock(gate._process.participant.fd)
    gate._process.participant = None
    with pytest.raises(gate.Refused):
        advance(controller, "released")
    with pytest.raises(gate.Refused):
        gate.start_worker()


@pytest.mark.parametrize("failure", ["malformed", "missing_slot", "unset"])
def test_control_loss_blocks_even_a_released_worker(fence, failure, monkeypatch):
    gate, controller = fence
    cold(controller)
    release(gate, controller)
    if failure == "malformed":
        (controller.root / "state.json").write_text("{")
    elif failure == "missing_slot":
        (controller.root / "worker-0").unlink()
    else:
        monkeypatch.delenv("TLDW_RECOVERY_DIR")
    assert not gate.admitted()
    with pytest.raises(gate.Refused):
        gate.require_connection()


def test_continuations_and_backup_overwrite_blocked(fence, tmp_path):
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.DB_Backups import backup_sqlite_database_file
    from tldw_Server_API.app.core.Jobs.manager import JobManager, PreparedDispositionKind

    gate, controller = fence
    cold(controller)
    manager = JobManager(db_path=tmp_path / "work.db", backend="sqlite")
    with pytest.raises(gate.Refused):
        manager.complete_audio_stage({}, worker_id="a", next_type="b", queue="default", payload={})
    for kind in (PreparedDispositionKind.RETRY, PreparedDispositionKind.DEFER):
        with pytest.raises(gate.Refused):
            manager.apply_prepared_disposition(SimpleNamespace(disposition=SimpleNamespace(kind=kind)))
    source, dest = tmp_path / "ordinary.db", tmp_path / "backup.db"
    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE example (id INTEGER)")
    backup_sqlite_database_file(source, dest)
    with pytest.raises(gate.Refused):
        backup_sqlite_database_file(source, dest)


def test_fork_during_admission_does_not_hold_controller_lock(fence):
    gate, controller = fence
    cold(controller)
    release(gate, controller)
    code = """import os, sys
from tldw_Server_API.app.core.Utils import recovery_fence as gate
with gate._locked(gate._root()):
    if os.fork():
        os._exit(0)
    print("child", flush=True)
    sys.stdin.readline()
    os._exit(0)
"""
    with subprocess.Popen(
        [sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as parent:
        try:
            assert _line(parent) == "child"
            assert parent.wait(timeout=10) == 0
            advance(controller, "draining")
        finally:
            parent.stdin.close()


def test_interrupted_replacement_consumes_revision_and_stays_closed(fence):
    gate, controller = fence
    excluded = advance(controller, "excluded")
    code = """import os
from pathlib import Path
from tldw_Server_API.app.core.Utils import recovery_fence as gate
controller = gate.Controller(Path(os.environ["TLDW_RECOVERY_DIR"]))
with controller.replacement(controller.state()["revision"]):
    print("replacing", flush=True)
    input()
"""
    with subprocess.Popen(
        [sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as operator:
        try:
            assert _line(operator) == "replacing"
            with pytest.raises(gate.Refused):
                controller.state()
        finally:
            operator.kill()
    assert controller.state()["phase"] == "excluded"
    with pytest.raises(gate.Refused):
        controller.advance(excluded["revision"], "replaced", EVIDENCE)
    with pytest.raises(gate.Refused):
        gate.start_worker()


def test_real_consumer_death_and_new_generation(fence):
    gate, controller = fence
    cold(controller)
    code = """from tldw_Server_API.app.core.Utils import recovery_fence as gate
print(gate.start_worker(), flush=True)
input()
print(gate.admitted(), flush=True)
input()
print(gate.admitted(), flush=True)
"""
    with subprocess.Popen(
        [sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:
        try:
            identity = _line(child)
            controller.advance(controller.state()["revision"], "verified", EVIDENCE, roster=[identity])
            advance(controller, "released")
            with pytest.raises(gate.Refused):
                gate.start_worker()
            child.stdin.write("\n")
            child.stdin.flush()
            assert _line(child) == "True"
            advance(controller, "draining")
            with pytest.raises(gate.Refused):
                advance(controller, "excluded")
            assert child.communicate("\n", timeout=10)[0].strip() == "False"
        finally:
            if child.poll() is None:
                child.kill()
    assert child.returncode == 0
    cold(controller)
    release(gate, controller)
    assert gate.start_worker() != identity


def test_ingress_refuses_even_health_and_websocket_during_recovery(fence):
    from fastapi import FastAPI
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from tldw_Server_API.app.core.Security.drain_gate_middleware import DrainGateMiddleware

    gate, controller = fence
    cold(controller)
    app = FastAPI()
    app.add_middleware(DrainGateMiddleware)
    calls = []

    @app.get("/health")
    def health():
        calls.append("http")
        return {}

    @app.websocket("/ws")
    async def ws():
        calls.append("websocket")

    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        with pytest.raises(WebSocketDisconnect) as denied:
            with client.websocket_connect("/ws"):
                pytest.fail("unexpected connection")
        assert denied.value.code == 1013
        assert not calls
        release(gate, controller)
        assert client.get("/health").status_code == 200
        advance(controller, "draining")
        assert client.get("/health").status_code == 503
        assert calls == ["http"]


def test_jobs_cold_start_and_drain_with_active_lease(fence, tmp_path, monkeypatch):
    _exercise_jobs_drain(fence, tmp_path, monkeypatch, None)


@pytest.mark.integration
@pytest.mark.postgres
def test_postgres_jobs_drain_with_active_lease(fence, tmp_path, monkeypatch, pg_temp_db):
    _exercise_jobs_drain(fence, tmp_path, monkeypatch, str(pg_temp_db["dsn"]))


def _exercise_jobs_drain(fence, tmp_path, monkeypatch, dsn):
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    gate, controller = fence
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.delenv("JOBS_PG_SKIP_SCHEMA_INIT", raising=False)
    path = tmp_path / "jobs.sqlite"
    with pytest.raises(gate.Refused):
        JobManager(db_path=path, db_url=dsn)
    assert not path.exists()
    cold(controller)
    manager = JobManager(db_path=path, db_url=dsn, enforce_leases=True)
    scope = {"domain": "test", "queue": "default"}
    submission = dict(**scope, job_type="example", payload={}, owner_user_id="1")
    claim = dict(**scope, lease_seconds=60, worker_id="worker")
    with pytest.raises(gate.Refused):
        manager.create_job(**submission)
    release(gate, controller)
    manager.create_job(**submission)
    active = manager.acquire_next_job(**claim)
    manager.create_job(**submission, max_retries=0)
    exhausted = manager.acquire_next_job(**claim)
    manager.create_job(**submission, max_retries=2)
    retry = manager.acquire_next_job(**claim)
    queued = manager.create_job(**submission)
    assert active is not None
    assert exhausted is not None and retry is not None
    advance(controller, "draining")
    assert manager.acquire_next_jobs(**claim, limit=2) == []
    assert manager.acquire_slides_reconciliation_lease(
        holder_uuid="worker", lease_seconds=30, config_revision="revision"
    ) is None
    with pytest.raises(gate.Refused):
        manager.create_job(**submission)
    with pytest.raises(gate.Refused):
        manager.retry_now_jobs(job_id=queued["id"])
    lease = {"worker_id": "worker", "lease_id": active["lease_id"]}
    assert manager.renew_owned_job_lease(active["id"], seconds=60, **lease)
    assert manager.complete_job(active["id"], expected_uuid=active["uuid"], **lease)
    assert manager.fail_job(
        exhausted["id"], worker_id="worker", lease_id=exhausted["lease_id"],
        expected_uuid=exhausted["uuid"], error="exhausted", retryable=True,
    )
    assert manager.get_job(exhausted["id"])["status"] == "failed"
    with pytest.raises(gate.Refused):
        manager.fail_job(
            retry["id"], worker_id="worker", lease_id=retry["lease_id"],
            expected_uuid=retry["uuid"], error="retry", retryable=True, quarantine=False,
        )
    unchanged = manager.get_job(retry["id"])
    assert unchanged["status"] == "processing"
    assert unchanged["lease_id"] == retry["lease_id"] and unchanged["retry_count"] == 0
    assert manager.get_job(queued["id"])["status"] == "queued"
    (controller.root / "state.json").unlink()
    with pytest.raises(gate.Refused):
        manager.get_job(queued["id"])


def test_admission_holds_fence_through_claim(fence, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    gate, controller = fence
    cold(controller)
    manager = JobManager(db_path=tmp_path / "claims.db", backend="sqlite")
    release(gate, controller)
    connect = manager._connect
    attempts = []

    def racing_connect(**kwargs):
        attempts.append(True)
        with pytest.raises(gate.Refused):
            advance(controller, "draining")
        return connect(**kwargs)

    monkeypatch.setattr(manager, "_connect", racing_connect)
    manager.acquire_next_job(domain="test", queue="default", worker_id="worker", lease_seconds=30)
    assert attempts
    advance(controller, "draining")


def test_secondary_admissions_and_requeues_refuse(fence, tmp_path):
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    gate, controller = fence
    cold(controller)
    manager = JobManager(db_path=tmp_path / "secondary.db", backend="sqlite")
    for phase in ("cold", "verified", "draining"):
        if phase == "verified":
            controller.advance(controller.state()["revision"], phase, EVIDENCE, roster=[gate.start_worker()])
        if phase == "draining":
            advance(controller, "released")
            advance(controller, "draining")
        with pytest.raises(gate.Refused):
            manager.admit_resource_job(None, request=None)
        with pytest.raises(gate.Refused):
            manager.admit_idempotent_operation(None)
        with pytest.raises(gate.Refused):
            manager.release_job(1)


def test_socket_rechecks_messages(fence):
    from fastapi import FastAPI, WebSocket
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from tldw_Server_API.app.core.Security.drain_gate_middleware import DrainGateMiddleware

    gate, controller = fence
    cold(controller)
    app = FastAPI()
    app.add_middleware(DrainGateMiddleware)
    messages = []

    @app.websocket("/ws")
    async def echo(websocket: WebSocket):
        await websocket.accept()
        async for text in websocket.iter_text():
            messages.append(text)
            await websocket.send_text(text)

    with TestClient(app) as client:
        release(gate, controller)
        with client.websocket_connect("/ws") as connection:
            connection.send_text("before")
            assert connection.receive_text() == "before"
            advance(controller, "draining")
            connection.send_text("after")
            with pytest.raises(WebSocketDisconnect):
                connection.receive_text()
    assert messages == ["before"]


def test_fork_cannot_keep_dead_worker_admitted(fence):
    gate, controller = fence
    cold(controller)
    code = """import os, sys
from tldw_Server_API.app.core.Utils import recovery_fence as gate
print(gate.start_worker(), flush=True)
input()
if os.fork():
    os._exit(0)
print("child", flush=True)
sys.stdin.readline()
os._exit(0)
"""
    with subprocess.Popen(
        [sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as parent:
        try:
            identity = _line(parent)
            controller.advance(controller.state()["revision"], "verified", EVIDENCE, roster=[identity])
            parent.stdin.write("\n")
            parent.stdin.flush()
            assert _line(parent) == "child"
            assert parent.wait(timeout=10) == 0
            with pytest.raises(gate.Refused):
                advance(controller, "released")
        finally:
            parent.stdin.close()


def test_exclusive_restore_requires_current_controller_and_retains_protection(fence, tmp_path):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.DB_Backups import restore_sqlite_database_file

    gate, controller = fence
    source = tmp_path / "source.db"
    target = tmp_path / "destination.db"

    def restore():
        restore_sqlite_database_file(source_db_path=str(source), target_db_path=str(target))

    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE ordinary (id INTEGER)")
    with pytest.raises(gate.Refused):
        restore()
    assert not target.exists()
    excluded = advance(controller, "excluded")
    with pytest.raises(gate.Refused):
        with controller.replacement(excluded["revision"] - 1):
            restore()
    with controller.replacement(excluded["revision"]):
        with pytest.raises(gate.Refused):
            advance(controller, "replaced")
        restore()
        with closing(sqlite3.connect(target)) as db:
            assert db.execute("SELECT * FROM ordinary").fetchall() == []
        with closing(sqlite3.connect(source)) as db:
            db.execute("CREATE TABLE conversation_tool_preferences (id INTEGER)")
        with pytest.raises(sqlite3.OperationalError, match="requires_offline_handoff"):
            restore()
    assert controller.state()["phase"] == "excluded"
    with pytest.raises(gate.Refused):
        restore()


def test_surviving_peer_refuses_after_roster_loss(fence, tmp_path, monkeypatch):
    gate, _ = fence
    controller = gate.Controller(tmp_path / "pair")
    controller.initialize(2)
    monkeypatch.setenv("TLDW_RECOVERY_DIR", str(controller.root))
    cold(controller)
    original = gate.start_worker()
    code = """from tldw_Server_API.app.core.Utils import recovery_fence as gate
print(gate.start_worker(), flush=True)
input()
"""
    with subprocess.Popen(
        [sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as peer:
        try:
            second = _line(peer)
            controller.advance(controller.state()["revision"], "verified", EVIDENCE, roster=[original, second])
            advance(controller, "released")
            assert gate.admitted()
            peer.communicate("\n", timeout=10)
        finally:
            if peer.poll() is None:
                peer.kill()
    assert not gate.admitted()
    with pytest.raises(gate.Refused):
        gate.require_connection()
