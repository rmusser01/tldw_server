"""Token reservation resource and ownership checks on an isolated Redis namespace."""

from __future__ import annotations

import json

import pytest

from tldw_Server_API.app.core.Resource_Governance import RedisResourceGovernor, RGRequest

pytestmark = [pytest.mark.asyncio, pytest.mark.rate_limit]


class _Policy:
    def __init__(self, limit: int) -> None:
        self.limit = limit

    def get_policy(self, _policy_id: str) -> dict:
        return {"tokens": {"per_min": self.limit}, "scopes": ["global", "user"]}


def _request(units: int) -> RGRequest:
    return RGRequest(entity="user:tenant", categories={"tokens": {"units": units}}, tags={"policy_id": "p"})


@pytest.mark.parametrize("limit", [1, 1999, 4096])
@pytest.mark.parametrize("settlement", ["refund", "commit"])
async def test_two_scopes_take_two_bulk_removals(
    real_redis, rg_unique_ns, monkeypatch, limit: int, settlement: str
) -> None:
    """Use ordinary redis-py calls and keep both handles readable across workers."""
    owner = RedisResourceGovernor(policy_loader=_Policy(limit), ns=rg_unique_ns)
    peer = RedisResourceGovernor(policy_loader=_Policy(limit), ns=rg_unique_ns)
    client = await owner._client_get()
    peer._client = client
    calls = []
    execute = client.execute_command

    async def record(command, *args, **kwargs):
        calls.append(command)
        return await execute(command, *args, **kwargs)

    monkeypatch.setattr(client, "execute_command", record)
    allowed, handle = await owner.reserve(_request(limit))
    assert allowed.allowed and handle and owner._last_used_multi_lua
    stored = await client.hget(owner._keys.handle(handle), "members")
    members = json.loads(stored)["tokens"]
    keys = [owner._keys.win("p", "tokens", sc, ev) for sc, ev in (("global", "*"), ("user", "tenant"))]
    for key, scope in zip(keys, ("global:*", "user:tenant"), strict=True):
        assert set(members[scope]) == set(await client.zrange(key, 0, -1))
    calls.clear()
    for _ in range(2):
        if settlement == "refund":
            await peer.refund(handle, {"tokens": limit}, op_id="cancel")
        else:
            await peer.commit(handle, {"tokens": 0}, op_id="settle")
    assert calls.count("ZREM") == 2
    assert [await client.zcard(key) for key in keys] == [0, 0]
    # One bounded, opaque identifier per quantum, including the worst-case window.
    assert len(stored) <= 2 * 1999 * 32 + 128


@pytest.mark.parametrize("watch", [False, True], ids=["lua", "watch"])
@pytest.mark.parametrize("settlement", ["refund", "commit"])
async def test_partial_settlement_preserves_other_handles_at_expiry(
    real_redis, rg_unique_ns, watch: bool, settlement: str
) -> None:
    now = [1_700_000_000.0]
    gov = RedisResourceGovernor(policy_loader=_Policy(4096), ns=rg_unique_ns, time_source=lambda: now[0])
    if watch:
        gov._multi_lua_sha = "f" * 40
    first, handle = await gov.reserve(_request(3072))
    assert first.allowed and handle and gov._last_used_multi_lua is not watch
    now[0] += 1
    second, other = await gov.reserve(_request(1024))
    assert second.allowed and other
    if settlement == "refund":
        await gov.refund(handle, {"tokens": 2048})
    else:
        await gov.commit(handle, {"tokens": 1024})

    async def remaining() -> int:
        return (await gov.peek_with_policy("user:tenant", ["tokens"], "p"))["tokens"]["remaining"]

    now[0] += 58.999
    assert await remaining() == 2048
    now[0] = 1_700_000_060.0
    assert await remaining() == 3072
    now[0] += 1
    assert await remaining() == 4096


async def test_legacy_members_coexist_with_new_grants(real_redis, rg_unique_ns) -> None:
    """Read a pre-batching handle and settle only its own token members."""
    gov = RedisResourceGovernor(policy_loader=_Policy(16), ns=rg_unique_ns, time_source=lambda: 2000.0)
    client = await gov._client_get()
    legacy = {}
    for sc, ev in (("global", "*"), ("user", "tenant")):
        key = gov._keys.win("p", "tokens", sc, ev)
        ids = [f"old:{sc}:{ev}:{index}" for index in range(6)]
        legacy[f"{sc}:{ev}"] = ids
        await client.zadd(key, dict.fromkeys(ids, 2000.0))
    await client.hset(
        gov._keys.handle("old"),
        mapping={
            "entity": "user:tenant",
            "policy_id": "p",
            "categories": json.dumps({"tokens": 6}),
            "members": json.dumps({"tokens": legacy}),
        },
    )
    decision, handle = await gov.reserve(_request(10))
    assert decision.allowed and handle
    await gov.commit("old", actuals={"tokens": 2})
    await gov.refund(handle, deltas={"tokens": 10})
    for sc, ev in (("global", "*"), ("user", "tenant")):
        key = gov._keys.win("p", "tokens", sc, ev)
        assert await client.zrange(key, 0, -1) == legacy[f"{sc}:{ev}"][:2]


async def test_chunked_request_writes_keep_token_and_lease_offsets(real_redis, rg_unique_ns) -> None:
    """Cross a Lua unpack batch with rate windows and a lease in the same script."""

    class Loader:
        def get_policy(self, _policy_id: str) -> dict:
            return {
                "requests": {"rpm": 2100},
                "tokens": {"per_min": 4096},
                "jobs": {"max_concurrent": 2, "ttl_sec": 30},
                "scopes": ["global", "user"],
            }

    gov = RedisResourceGovernor(policy_loader=Loader(), ns=rg_unique_ns, time_source=lambda: 2000.25)
    req = RGRequest(
        entity="user:tenant",
        categories={"requests": {"units": 2001}, "tokens": {"units": 4096}, "jobs": {"units": 1}},
        tags={"policy_id": "p"},
    )
    decision, handle = await gov.reserve(req)
    assert decision.allowed and handle and gov._last_used_multi_lua
    client = await gov._client_get()
    for sc, ev in (("global", "*"), ("user", "tenant")):
        for category, count in (("requests", 2001), ("tokens", 1024)):
            key = gov._keys.win("p", category, sc, ev)
            assert await client.zcount(key, 2000.25, 2000.25) == count
        lease = gov._keys.lease("p", "jobs", sc, ev)
        assert await client.zcount(lease, 2030.25, 2030.25) == 1


@pytest.mark.parametrize("legacy", [False, True], ids=["compact", "legacy"])
@pytest.mark.parametrize("settlement", ["refund", "commit"])
async def test_short_scope_lists_recover_only_owned_members_in_one_removal(
    real_redis, rg_unique_ns, monkeypatch, legacy: bool, settlement: str
) -> None:
    """Incomplete scoped membership must never shift a refund to another handle."""
    gov = RedisResourceGovernor(policy_loader=_Policy(16), ns=rg_unique_ns)
    client = await gov._client_get()
    _, handle = await gov.reserve(_request(8))
    assert handle
    hkey = gov._keys.handle(handle)
    members = json.loads(await client.hget(hkey, "members"))
    windows = {}
    for scope, ids in members["tokens"].items():
        key = gov._keys.win("p", "tokens", *scope.split(":", 1))
        if legacy:
            score = await client.zscore(key, ids[0])
            await client.zrem(key, *ids)
            ids = [f"{handle}:{scope}:{i}" for i in range(8)]
            await client.zadd(key, dict.fromkeys(ids, score))
        windows[key] = set(ids)
        members["tokens"][scope] = ids[:1] if scope == "global:*" else []
    await client.hset(hkey, mapping={"members": json.dumps(members)})
    _, other = await gov.reserve(_request(8))
    assert other
    calls = []
    remove = client.zrem

    async def record(key, *ids):
        calls.append(key)
        return await remove(key, *ids)

    monkeypatch.setattr(client, "zrem", record)
    if settlement == "refund":
        await gov.refund(handle, {"tokens": 8}, op_id="cancel")
        await gov.refund(handle, {"tokens": 8}, op_id="cancel")
    else:
        await gov.commit(handle, {"tokens": 4})
    for key, owned in windows.items():
        live = set(await client.zrange(key, 0, -1))
        assert len(live & owned) == (0 if settlement == "refund" else 4)
        assert len(live - owned) == 8
        assert calls.count(key) == 1
