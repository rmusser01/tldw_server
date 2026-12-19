"""Exercise the actual Claims policy exception and application lifespan guard."""

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "valid"), [("error", False), ("error", True), ("warning", False), ("off", False)]
)
async def test_claims_validation_controls_startup(monkeypatch, mode: str, valid: bool) -> None:
    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.Claims_Extraction import prompt_validation as validation
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.services import startup_claims_prompt_validation as claims
    from tldw_Server_API.app.services import startup_pre_core as startup
    from tldw_Server_API.app.services.app_lifecycle import get_or_create_lifecycle_state

    app = FastAPI()
    monkeypatch.setattr(main, "READINESS_STATE", {"ready": False})
    monkeypatch.setattr(JobManager, "_ACQUIRE_GATE_ENABLED", True)
    monkeypatch.setattr(startup, "_run_startup_preflight_checks", AsyncMock())
    for name in (
        "_start_prompts_close_worker",
        "_validate_startup_mcp_configuration",
        "_validate_startup_acp_configuration",
        "_validate_startup_content_backend",
    ):
        monkeypatch.setattr(startup, name, lambda **kwargs: None)
    monkeypatch.setattr(claims, "_get_claims_settings", lambda: {"CLAIMS_PROMPT_VALIDATION_MODE": mode})
    # Missing content selects the built-in valid template.
    monkeypatch.setattr(validation, "load_prompt", lambda *_: None if valid else "Missing fields")

    class ReachedWarmup(Exception):
        """Stop immediately after validation to avoid launching unrelated workers."""

    def stop_at_warmup(**kwargs) -> None:
        raise ReachedWarmup()

    monkeypatch.setattr(startup, "_warm_lazy_evaluations_managers", stop_at_warmup)
    should_fail = mode == "error" and not valid
    expected = validation.ClaimsPromptValidationError if should_fail else ReachedWarmup
    with pytest.raises(expected):
        async with main.lifespan(app):
            pytest.fail("Startup yielded after the pre-core stop")
    assert not get_or_create_lifecycle_state(app).ready
    assert not main.READINESS_STATE["ready"]
    assert JobManager._ACQUIRE_GATE_ENABLED
