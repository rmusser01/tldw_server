"""Regression tests for saved bindings, live reservations and bounded launch probes."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Local_LLM import handler_utils
from tldw_Server_API.app.core.Local_LLM.LlamaCpp_Handler import LlamaCppHandler
from tldw_Server_API.app.core.Local_LLM.llamacpp_process_runner import LlamaCppProcessRunner
from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_store import JsonLlamaCppProfileStore
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import (
    LlamaCppPortPolicy,
    LlamaCppProfile,
    LlamaCppProfileConflictError,
    LlamaCppRuntime,
    LlamaCppRuntimeState,
)
from tldw_Server_API.app.core.Local_LLM.llamacpp_supervisor_service import LlamaCppSupervisor
from tldw_Server_API.app.core.Local_LLM.Llamafile_Handler import LlamafileHandler
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamaCppConfig, LlamafileConfig

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(
    "left,right,conflict",
    [
        ("[::1]", "::1", True),
        ("[::]", "::1", True),
        ("[0:0:0:0:0:0:0:1]", "::1", True),
        ("ALL", "::1", True),
        ("[::1]", "::2", False),
        ("localhost", "LOCALHOST", True),
    ],
)
def test_saved_and_running_reservations_agree(
    tmp_path: Path, left: str, right: str, conflict: bool, reverse: bool
) -> None:
    if reverse:
        left, right = right, left
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    first = LlamaCppProfile(profile_id="one", name="One", host=left)
    second = LlamaCppProfile(profile_id="two", name="Two", host=right)
    store.upsert(first)
    supervisor = LlamaCppSupervisor(config=LlamaCppConfig(), store=store)
    runner = Mock()
    runner.status.return_value = LlamaCppRuntime(
        profile_id="one", state=LlamaCppRuntimeState.RUNNING, host=left, port=first.port
    )
    supervisor._runners["one"] = runner
    if conflict:
        with pytest.raises(LlamaCppProfileConflictError, match="one, two"):
            store.upsert(second)
        with pytest.raises(LlamaCppProfileConflictError, match="one"):
            supervisor._validate_runtime_port_available(second)
        assert store.list_profiles() == [first]
    else:
        store.upsert(second)
        supervisor._validate_runtime_port_available(second)
        assert store.list_profiles() == [first, second]


def test_wildcard_conflict_names_first_concrete_reservation(tmp_path: Path) -> None:
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    for name, host in [("alpha", "::1"), ("beta", "::2")]:
        store.upsert(LlamaCppProfile(profile_id=name, name=name, host=host))
    with pytest.raises(LlamaCppProfileConflictError, match="alpha, wildcard"):
        store.upsert(LlamaCppProfile(profile_id="wildcard", name="Wildcard", host="[::]"))


def test_reservation_work_stays_linear_for_unrelated_ports() -> None:
    """Count key operations directly so the test does not depend on wall-clock timing."""
    operations = 0

    class CountedPort(int):
        def __hash__(self) -> int:
            nonlocal operations
            operations += 1
            return int.__hash__(self)

        def __eq__(self, other: object) -> bool:
            nonlocal operations
            operations += 1
            return int.__eq__(self, other)

    profiles = [
        LlamaCppProfile(profile_id=str(i), name=str(i), host=host).model_copy(update={"port": CountedPort(8080 + i)})
        for i, host in enumerate(["::1"] * 64 + ["::"] * 64)
    ]
    JsonLlamaCppProfileStore._validate_unique_explicit_ports(profiles)
    assert operations <= 2 * len(profiles)


@pytest.mark.parametrize("path", ["shared", "llamacpp", "llamafile", "runner"])
@pytest.mark.parametrize(
    "start,limit,auto,free,expected",
    [
        (65535, 10, True, None, [65535]),
        (65534, 100, True, 65535, [65534, 65535]),
        (8080, 2, True, 8082, [8080, 8081, 8082]),
        (8080, 2, True, 8080, [8080]),
        (8080, 0, True, None, [8080]),
        (8080, 2, False, None, []),
    ],
)
def test_launch_port_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    start: int,
    limit: int,
    auto: bool,
    free: int | None,
    expected: list[int],
) -> None:
    calls: list[int] = []
    host = "127.0.0.1"

    def probe(bind: str, port: int) -> bool:
        assert bind == host
        calls.append(port)
        return port == free

    if path == "shared":
        monkeypatch.setattr(handler_utils, "is_port_free", probe)
        selected = handler_utils.pick_port(host, start, auto, limit)
    elif path == "runner":
        runner = LlamaCppProcessRunner(LlamaCppConfig(models_dir=tmp_path, port_probe_max=limit), "one")
        monkeypatch.setattr(runner, "_is_port_free", probe)
        profile = LlamaCppProfile(
            profile_id="one",
            name="One",
            port=start,
            port_policy=LlamaCppPortPolicy.AUTOSELECT if auto else LlamaCppPortPolicy.EXPLICIT,
        )
        if free is None:
            with pytest.raises(ServerError, match="No available" if auto else "Explicit"):
                runner._resolve_port(host, profile)
            assert calls == (expected if auto else [start])
            return
        selected = runner._resolve_port(host, profile)
    else:
        monkeypatch.setattr(handler_utils, "apply_env_overrides", lambda config: None)
        monkeypatch.setattr(LlamaCppHandler, "_setup_signal_handlers", lambda self: None)
        monkeypatch.setattr(LlamafileHandler, "_setup_signal_handlers", lambda self: None)
        handler: LlamaCppHandler | LlamafileHandler
        if path == "llamacpp":
            handler = LlamaCppHandler(
                LlamaCppConfig(models_dir=tmp_path, port_autoselect=auto, port_probe_max=limit), {}
            )
        else:
            handler = LlamafileHandler(
                LlamafileConfig(
                    llamafile_dir=tmp_path, models_dir=tmp_path, port_autoselect=auto, port_probe_max=limit
                ),
                {},
            )
        monkeypatch.setattr(handler, "_is_port_free", probe)
        selected = handler._pick_port(host, start)
    assert calls == expected
    assert selected == (free if free is not None else start)


@pytest.mark.parametrize("start,expected", [(0, [1, 2]), (65536, [])])
def test_invalid_candidates_never_reach_socket_probe(
    monkeypatch: pytest.MonkeyPatch, start: int, expected: list[int]
) -> None:
    probe = Mock(return_value=False)
    monkeypatch.setattr(handler_utils, "is_port_free", probe)
    assert handler_utils.pick_port("localhost", start, max_probe=2) == start
    assert [call.args[1] for call in probe.call_args_list] == expected


@given(start=st.integers(-20, 65550), limit=st.integers(-1, 24), offset=st.integers(0, 25))
def test_first_free_port_only_probes_valid_candidates_in_order(start: int, limit: int, offset: int) -> None:
    probes: list[int] = []
    free = start + offset

    def check(host: str, candidate: int) -> bool:
        probes.append(candidate)
        return candidate == free

    candidates = [start + i for i in range(limit + 1) if 1 <= start + i <= 65535]
    assert handler_utils.first_free_port("localhost", start, limit, check) == (free if free in candidates else None)
    assert probes == (candidates[: candidates.index(free) + 1] if free in candidates else candidates)
