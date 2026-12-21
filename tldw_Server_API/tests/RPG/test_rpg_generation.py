"""Campaign estimates are versioned and independent of provider billing."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGNotFoundError, RPGValidationError
from tldw_Server_API.app.core.RPG.generation import GenerationConfig, GenerationRequest, GenerationState, Rates
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


def test_atomic_campaign_usage_and_receipts():
    repo = RPGRepository.initialized(CharactersRAGDB(":memory:", "usage"))
    gm = RPGService(repo=repo, owner_user_id=4)
    first = gm.create_campaign("City", None, "fate", "c")
    other = gm.create_campaign("Sea", None, "fate", "o")
    config = GenerationConfig(budget_cents=3, rates=Rates(voice=2, imagery=1), speech_model="local")
    voice = GenerationRequest(kind="voice", model="local")

    def update(version, key, request=voice):
        return gm.update_campaign(first.id, expected_version=version, idempotency_key=key, generation_request=request)

    gm.update_campaign(first.id, expected_version=1, idempotency_key="save", generation_config=config)
    assert update(2, "a").campaign.version == 3
    assert update(2, "a").replayed
    with pytest.raises(RPGConflictError):
        update(2, "b")
    with pytest.raises(RPGConflictError):
        update(2, "a", GenerationRequest(kind="voice", model="different"))
    with pytest.raises(RPGValidationError, match="budget"):
        update(3, "b")
    with pytest.raises(RPGNotFoundError):
        RPGService(repo=repo, owner_user_id=9).update_campaign(
            first.id,
            expected_version=3,
            idempotency_key="foreign",
            generation_request=voice,
        )
    update(3, "image", GenerationRequest(kind="imagery", model="art"))
    changed = gm.update_campaign(
        first.id, expected_version=4, idempotency_key="change", generation_config=GenerationConfig(budget_cents=0)
    )
    assert changed.campaign.settings["generation"]["usage"]["voice"]["estimated_cents"] == 2
    result = update(5, "free").campaign
    assert result.settings["generation"]["usage"]["voice"] == {
        "requests": 2,
        "estimated_cents": 2,
        "last_model": "local",
    }
    assert "generation" not in gm.get_campaign_detail(other.id)[0].settings


@given(rate=st.integers(0, 1000), budget=st.integers(0, 3000))
def test_budget_boundary(rate, budget):
    state = GenerationState(config=GenerationConfig(budget_cents=budget, rates=Rates(narration=rate)))
    request = GenerationRequest(kind="narration", model="gm")
    if rate > budget:
        with pytest.raises(RPGValidationError):
            state.reserve(request)
        assert not state.usage
    else:
        state.reserve(request)
        assert state.usage["narration"].estimated_cents == rate


@pytest.mark.parametrize(
    "invalid",
    [
        {"rates": {"voice": -1}},
        {"rates": {"other": 5}},
        {"budget_cents": True},
        {"budget_cents": -1},
        {"speech_model": " "},
        {"usage": {}},
    ],
)
def test_invalid_settings(invalid):
    with pytest.raises(ValidationError):
        GenerationConfig.model_validate(invalid)
