"""Horizon 3 (H3.4) tests for Agent Lessons to Notes and Managed Skill / Instruction Promotion (X11-X12)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.agent_lessons import router as agent_lessons_router
from tldw_Server_API.app.api.v1.endpoints.skills import get_skills_service, router as skills_router
from tldw_Server_API.app.core.Agent_Orchestration.agent_lessons_service import (
    AgentLessonError,
    AgentLessonsService,
)
from tldw_Server_API.app.core.Context_Integrity.models import ContextIntegrityBootState
from tldw_Server_API.app.core.Context_Integrity.resolver import (
    ContextIntegrityBlocked,
    ContextIntegrityResolver,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.core.Skills.skills_service import SkillsService


def test_subagent_draft_only_and_owner_note_commit_with_version_and_idempotency(tmp_path: Path) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=11, db_dir=str(orch_dir))
    chacha_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test_client")
    svc = AgentLessonsService(user_id=11, orchestration_db=orch_db)

    # Subagent can draft proposal (pending_review)
    draft = svc.create_proposal(
        actor_role="subagent",
        title="Always verify WAL mode",
        markdown="- Check SQLite WAL pragma before long writes.",
        source_session_id="acp_child_1",
        source_attempt_id="att_1",
    )
    assert draft["status"] == "pending_review"
    assert draft["actor_role"] == "subagent"

    # Subagent CANNOT foreground-commit (403 subagent_cannot_commit_lesson)
    with pytest.raises(AgentLessonError) as sub_exc:
        svc.apply_proposal(
            proposal_id=draft["proposal_id"],
            caller_role="subagent",
            expected_payload_sha256=draft["payload_sha256"],
            chacha_db=chacha_db,
        )
    assert sub_exc.value.status_code == 403
    assert sub_exc.value.code == "subagent_cannot_commit_lesson"

    # Wrong payload digest rejected with 409
    with pytest.raises(AgentLessonError) as digest_exc:
        svc.apply_proposal(
            proposal_id=draft["proposal_id"],
            caller_role="owner",
            expected_payload_sha256="0" * 64,
            chacha_db=chacha_db,
        )
    assert digest_exc.value.status_code == 409
    assert digest_exc.value.code == "payload_digest_mismatch"

    # Owner commits exact payload into an ordinary Note once
    applied = svc.apply_proposal(
        proposal_id=draft["proposal_id"],
        caller_role="owner",
        expected_payload_sha256=draft["payload_sha256"],
        chacha_db=chacha_db,
        idempotency_key="idem-lesson-1",
    )
    assert applied["status"] == "applied"
    assert applied["idempotent_replay"] is False
    note = chacha_db.get_note_by_id(applied["note_id"])
    assert note is not None
    assert note["title"] == "Always verify WAL mode"

    # Same Idempotency-Key replays cleanly without duplicating the Note
    replayed = svc.apply_proposal(
        proposal_id=draft["proposal_id"],
        caller_role="owner",
        expected_payload_sha256=draft["payload_sha256"],
        chacha_db=chacha_db,
        idempotency_key="idem-lesson-1",
    )
    assert replayed["idempotent_replay"] is True
    assert replayed["note_id"] == applied["note_id"]

    # Updating an existing Note enforces optimistic expected_note_version (409 on drift!)
    update_prop = svc.create_proposal(
        actor_role="supervisor",
        title="Always verify WAL mode (v2)",
        markdown="- Updated lesson guidance.",
        target_note_id=applied["note_id"],
        expected_note_version=int(note["version"]),
    )
    # Concurrent edit bumps live note version before apply
    chacha_db.update_note(
        applied["note_id"],
        {"content": "Manual edit by user"},
        expected_version=int(note["version"]),
    )
    with pytest.raises(AgentLessonError) as ver_exc:
        svc.apply_proposal(
            proposal_id=update_prop["proposal_id"],
            caller_role="owner",
            expected_payload_sha256=update_prop["payload_sha256"],
            chacha_db=chacha_db,
        )
    assert ver_exc.value.status_code == 409
    assert ver_exc.value.code == "note_version_conflict"

    orch_db.close()
    chacha_db.close_connection()


@pytest.mark.asyncio
async def test_workspace_instruction_promotion_and_managed_skill_explicit_owner_retrust(tmp_path: Path) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=11, db_dir=str(orch_dir))
    chacha_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test_client")
    root_dir = tmp_path / "workspace_root"
    root_dir.mkdir()
    agents_md = root_dir / "AGENTS.md"
    agents_md.write_text("# Workspace Rules\n", encoding="utf-8")
    initial_sha = hashlib.sha256(agents_md.read_bytes()).hexdigest()

    ws = chacha_db.workspace_store.upsert_workspace("ws-lessons", "Lessons Workspace")
    chacha_db.workspace_store.upsert_workspace_primary_root(
        ws["id"],
        {
            "root_id": "root-v1",
            "backend": "host_local",
            "absolute_root": str(root_dir),
            "display_name": "workspace_root",
            "root_state": "ready",
        },
    )

    svc = AgentLessonsService(user_id=11, orchestration_db=orch_db)
    prop = svc.create_proposal(
        actor_role="supervisor",
        title="Prefer explicit sha256 guards",
        markdown="Always validate content sha256 before mutating workspace files.",
    )

    # Wrong root_id rejected with 409 workspace_root_changed
    with pytest.raises(AgentLessonError) as root_exc:
        await svc.promote_proposal(
            proposal_id=prop["proposal_id"],
            caller_role="owner",
            destination="workspace_instructions",
            chacha_db=chacha_db,
            workspace_id=ws["id"],
            expected_root_id="root-stale",
            expected_file_sha256=initial_sha,
        )
    assert root_exc.value.code == "workspace_root_changed"

    # Mutating AGENTS.md after preview rejected with 409 instruction_file_changed
    agents_md.write_text("# Workspace Rules\nManual edit\n", encoding="utf-8")
    with pytest.raises(AgentLessonError) as file_exc:
        await svc.promote_proposal(
            proposal_id=prop["proposal_id"],
            caller_role="owner",
            destination="workspace_instructions",
            chacha_db=chacha_db,
            workspace_id=ws["id"],
            expected_root_id="root-v1",
            expected_file_sha256=initial_sha,
        )
    assert file_exc.value.code == "instruction_file_changed"

    # Matching current sha256 promotes cleanly!
    live_sha = hashlib.sha256(agents_md.read_bytes()).hexdigest()
    promoted_inst = await svc.promote_proposal(
        proposal_id=prop["proposal_id"],
        caller_role="owner",
        destination="workspace_instructions",
        chacha_db=chacha_db,
        workspace_id=ws["id"],
        expected_root_id="root-v1",
        expected_file_sha256=live_sha,
    )
    assert promoted_inst["status"] == "promoted"
    assert "Prefer explicit sha256 guards" in agents_md.read_text(encoding="utf-8")

    # Now test Managed Skill promotion under ENFORCING ContextIntegrityResolver (X12)!
    resolver = ContextIntegrityResolver(
        ContextIntegrityBootState(
            mode="enforce",
            degraded=False,
            manifest_sequence=1,
            manifest_digest="boot-digest",
            approved_digests_by_asset_id={},
            findings=(),
        )
    )
    skills_base = tmp_path / "skills_user"
    skills_base.mkdir()
    skills_svc = SkillsService(
        user_id=11,
        base_path=skills_base,
        db=chacha_db,
        integrity_resolver=resolver,
    )

    skill_prop = svc.create_proposal(
        actor_role="supervisor",
        title="Verify git worktree hygiene",
        markdown="Run git status before applying subagent worktrees.",
    )
    promoted_skill = await svc.promote_proposal(
        proposal_id=skill_prop["proposal_id"],
        caller_role="owner",
        destination="managed_skill",
        chacha_db=chacha_db,
        skills_service=skills_svc,
        skill_name="worktree-hygiene",
        approve_trust=False,
        actor_id="11",
    )
    assert promoted_skill["trusted"] is False
    assert promoted_skill["skill_version"] == 1

    # Skill MUST remain blocked under enforce mode until explicit owner re-trust!
    with pytest.raises(ContextIntegrityBlocked):
        await skills_svc.get_skill("worktree-hygiene", enforce_integrity=True)

    # Mount skills_router + test POST /api/v1/skills/{name}/trust HTTP endpoint
    app = FastAPI()
    app.include_router(skills_router, prefix="/api/v1/skills")
    app.include_router(agent_lessons_router, prefix="/api/v1")
    fake_user = SimpleNamespace(id=11, id_int=11, username="owner", roles=["admin"], is_admin=True)
    app.dependency_overrides[get_request_user] = lambda: fake_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: chacha_db
    app.dependency_overrides[get_skills_service] = lambda: skills_svc
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal

    app.dependency_overrides[get_auth_principal] = lambda: SimpleNamespace(user_id=11, kind="user", roles=["admin"])
    client = TestClient(app)

    # Wrong digest rejected with 409
    bad_trust = client.post(
        "/api/v1/skills/worktree-hygiene/trust",
        json={
            "expected_version": 1,
            "expected_content_sha256": "f" * 64,
        },
    )
    assert bad_trust.status_code == 409

    # Exact matching version + content_sha256 grants owner trust!
    ok_trust = client.post(
        "/api/v1/skills/worktree-hygiene/trust",
        json={
            "expected_version": 1,
            "expected_content_sha256": promoted_skill["content_sha256"],
        },
    )
    assert ok_trust.status_code == 200
    assert ok_trust.json()["trusted"] is True

    # Now get_skill with enforce_integrity=True succeeds!
    loaded = await skills_svc.get_skill("worktree-hygiene", enforce_integrity=True)
    assert loaded["name"] == "worktree-hygiene"

    # Subsequent skill update invalidates trust until re-approved again (digest-bound!)
    await skills_svc.update_skill(
        "worktree-hygiene",
        content="---\nname: worktree-hygiene\ndescription: Updated\n---\n\nNew unreviewed instruction.\n",
        expected_version=1,
    )
    with pytest.raises(ContextIntegrityBlocked):
        await skills_svc.get_skill("worktree-hygiene", enforce_integrity=True)

    orch_db.close()
    chacha_db.close_connection()
