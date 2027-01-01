"""FVA settings expose the active verification configuration through the claims API."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints import claims
from tldw_Server_API.app.api.v1.schemas.claims_schemas import FVASettingsResponse
from tldw_Server_API.app.core import config


@pytest.mark.parametrize("overrides", [{}, {"FVA_MAX_BUDGET_RATIO": 0.42, "FVA_MIN_CONFIDENCE_FOR_SKIP": 0.81}])
def test_fva_settings_route_returns_configured_thresholds(monkeypatch, overrides):
    monkeypatch.setattr(config, "settings", overrides)
    app = FastAPI()
    app.include_router(claims.router, prefix="/api/v1")
    app.dependency_overrides[claims.get_auth_principal] = lambda: object()
    with TestClient(app, raise_server_exceptions=False) as client:
        result = client.get("/api/v1/claims/verify/fva/settings")
    assert result.status_code == 200
    payload = result.json()
    assert payload == {
        "enabled": True,
        "confidence_threshold": 0.7,
        "contested_threshold": 0.4,
        "max_concurrent_falsifications": 5,
        "timeout_seconds": 30.0,
        "force_claim_types": [],
        "anti_context_cache_size": 0,
        "max_budget_ratio": overrides.get("FVA_MAX_BUDGET_RATIO", 0.3),
        "min_confidence_for_skip": overrides.get("FVA_MIN_CONFIDENCE_FOR_SKIP", 0.9),
    }
    definition = app.openapi()["components"]["schemas"]["FVASettingsResponse"]
    assert set(definition["properties"]) == payload.keys()
    assert definition["additionalProperties"] is False
    legacy = {
        key: value for key, value in payload.items() if key not in {"max_budget_ratio", "min_confidence_for_skip"}
    }
    defaults = FVASettingsResponse.model_validate(legacy)
    assert (defaults.max_budget_ratio, defaults.min_confidence_for_skip) == (0.3, 0.9)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        FVASettingsResponse.model_validate({**payload, "other_setting": True})
