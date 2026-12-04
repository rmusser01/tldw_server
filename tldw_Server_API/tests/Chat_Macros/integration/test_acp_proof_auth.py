"""AuthNZ and owner transport regressions; no agent or external provider."""

import os
import secrets
import time
from datetime import timedelta

import pytest
from jose import jwt

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerTransport


@pytest.mark.asyncio
async def test_real_authnz_api_attaches_to_the_existing_worker_session(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import api_probe

    dispatched = []

    async def current_owner(user_id, command):
        return user_id == probe.owner_user_id and command.session_id == "jobs-child"

    async def dispatch(command):
        dispatched.append(command.method)
        return {"session_id": command.session_id, "worker_pid": os.getpid(), "params": command.params}

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        assert probe.owner_user_id == 1  # Owner of the Stage 1 synthetic Jobs receipt.
        lookup = await probe.request("lookup", operation_id="attach-receipt")
        prompt = await probe.request("prompt", operation_id="prompt-receipt", params={"text": "synthetic"})

    assert lookup == {"session_id": "jobs-child", "worker_pid": os.getpid(), "params": {}}
    assert prompt["params"] == {"text": "synthetic"}
    assert probe.api_pid != os.getpid()
    assert dispatched == ["lookup", "prompt"]
    assert not probe.owner_socket.exists()
    assert not probe.api_socket.exists()


@pytest.mark.asyncio
async def test_api_rejects_wrong_user_bad_access_tokens_and_create_before_worker(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    checked = []

    async def current_owner(user_id, command):
        checked.append(user_id)
        return True

    async def dispatch(command):
        pytest.fail("API denial reached dispatch")

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        revoked = probe.issue_access()
        await probe.revoke_access(revoked)
        forged = jwt.encode(jwt.get_unverified_claims(probe.issue_access()), secrets.token_hex(32), algorithm="HS256")
        for token, status in (
            (probe.issue_access(other_user=True), 403),
            (revoked, 401),
            (forged, 401),
            (probe.issue_access(expires_delta=timedelta(seconds=-60)), 401),
            (str(probe.owner_user_id), 401),
        ):
            with pytest.raises(ProbeRequestError) as rejected:
                await probe.request("lookup", operation_id="attach-receipt", access_token=token)
            assert rejected.value.status_code == status

        with pytest.raises(ProbeRequestError, match="unsupported_owner_command"):
            await probe.request("create", operation_id="never-create")
        with pytest.raises(ProbeRequestError, match="stale_owner_epoch") as stale:
            await probe.request("lookup", operation_id="attach-receipt", epoch=2)
        assert stale.value.status_code == 409

    assert checked == []


@pytest.mark.asyncio
async def test_worker_checks_delegation_scope_expiry_and_current_access_before_dispatch(tmp_path):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, _fingerprint, api_probe

    dispatched = []
    allowed = True

    async def current_owner(user_id, command):
        return allowed and user_id == probe.owner_user_id

    async def dispatch(command):
        dispatched.append(command)
        return {"attached": True}

    async with api_probe(tmp_path, "jobs-child", dispatch=dispatch, current_owner=current_owner) as probe:
        access = probe.issue_access()
        await probe.request("lookup", operation_id="attach-receipt", access_token=access)
        (original,) = dispatched
        claims = jwt.get_unverified_claims(original.delegation)
        transport = OwnerTransport(probe.owner_socket)

        for changes in (
            {"owner_id": "other-worker"},
            {"session_id": "other-session"},
            {"generation": 2},
            {"epoch": 2},
            {"operation_id": "other-receipt"},
            {"method": "prompt"},
            {"params": {"different": True}},
            {"delegation": access},
            {"delegation": jwt.encode(claims, secrets.token_hex(32), algorithm="HS256")},
            {"delegation": jwt.encode({**claims, "aud": "other-worker"}, probe._delegation_key, algorithm="HS256")},
            {
                "delegation": jwt.encode(
                    {**claims, "exp": int(time.time()) - 1}, probe._delegation_key, algorithm="HS256"
                )
            },
        ):
            with pytest.raises(LinkedACPError, match="inaccessible_owner"):
                await transport.request(original.model_copy(update=changes))

        for changes, code in (
            ({"epoch": 2}, "stale_owner_epoch"),
            ({"session_id": "other-session"}, "inaccessible_owner"),
            ({"method": "create"}, "unsupported_owner_command"),
        ):
            out_of_scope = original.model_copy(update=changes)
            signed = jwt.encode(
                {**claims, "command": _fingerprint(out_of_scope)}, probe._delegation_key, algorithm="HS256"
            )
            with pytest.raises(LinkedACPError, match=code):
                await transport.request(out_of_scope.model_copy(update={"delegation": signed}))

        # A fresh API credential cannot bypass the worker's current resource policy.
        allowed = False
        with pytest.raises(ProbeRequestError, match="inaccessible_owner"):
            await probe.request("lookup", operation_id="attach-receipt")
        allowed = True

        # Revocation after delegation, not just revocation before API admission.
        await probe.revoke_access(access)
        with pytest.raises(LinkedACPError, match="inaccessible_owner"):
            await transport.request(original)

    assert len(dispatched) == 1
