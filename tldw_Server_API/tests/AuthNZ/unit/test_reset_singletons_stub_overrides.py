"""The autouse ``reset_singletons`` stubs must still resolve the request user.

``authnz_full_fixtures`` re-exports that fixture, so once any collected module opts
into the plugin it runs for every test in the session, companion API tests included.
"""

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import UsageEventLogger, get_usage_event_logger
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.main import app as main_app


def test_stub_usage_logger_records_the_request_user() -> None:
    stub = main_app.dependency_overrides[get_usage_event_logger]
    probe = FastAPI()

    @probe.get("/probe")
    def probe_route(log: UsageEventLogger = Depends(stub)) -> dict[str, str]:
        return {"user_id": log.user_id}

    async def request_user() -> User:
        return User(id=7, username="probe", email=None, is_active=True)

    probe.dependency_overrides[get_request_user] = request_user

    assert TestClient(probe).get("/probe").json() == {"user_id": "7"}
