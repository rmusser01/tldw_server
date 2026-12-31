"""Provider-backed searches require identity before spending server resources."""

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.endpoints import paper_search, research


@pytest.mark.parametrize(
    ("router", "path"),
    [(paper_search.router, "/pubmed"), (research.router, "/semantic-scholar-search")],
)
def test_provider_search_requires_user_before_validation(router, path: str) -> None:
    """Anonymous callers stop at identity verification before missing parameters or provider calls."""
    app = FastAPI()
    app.include_router(router)

    def refuse() -> None:
        raise HTTPException(status_code=401)

    app.dependency_overrides[get_request_user] = refuse
    with TestClient(app) as client:
        assert client.get(path).status_code == 401
