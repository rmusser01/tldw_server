"""Exercise the checked-in test's lifetime boundary without a loop or listener."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "tldw_Server_API/tests/unit/test_llamacpp_strict_async_transport.py"
TARGET = "test_raw_route_disconnect_retires_runtime_operation_monitor_and_real_socket"


def lifetime():
    """Keep the actual baseline, listener context, request try/finally and census."""
    tree = ast.parse(SOURCE.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == TARGET)

    def assignment(node, name):
        return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)

    def census(node):
        return isinstance(node, ast.Assert) and "all_tasks" in ast.unparse(node)

    body = []
    for node in original.body:
        if isinstance(node, ast.AsyncWith):
            node = copy.deepcopy(node)
            node.body = [
                child
                for child in node.body
                if assignment(child, "before") or assignment(child, "task") or isinstance(child, ast.Try)
            ]
            body.append(node)
        elif assignment(node, "before") or census(node):
            body.append(copy.deepcopy(node))
    selected = ast.AsyncFunctionDef(
        name="selected_lifetime",
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=body,
        decorator_list=[],
    )
    return ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))


def inline(coroutine):
    """Advance only immediate controlled awaitables, without an event loop."""
    try:
        coroutine.send(None)
    except StopIteration:
        return
    finally:
        coroutine.close()
    raise AssertionError("Controlled lifetime unexpectedly suspended")


class Task:
    def __init__(self, finished=False):
        self.finished = finished
        self.cancelled = False

    def done(self):
        return self.finished

    def cancel(self):
        self.cancelled = True
        self.finished = True


class Boundary:
    def __init__(
        self,
        *,
        disconnect=False,
        product_leak=False,
        initial_leak=False,
        unfinished=False,
        bad_runtime=False,
        bad_payload=False,
        body_error=None,
        cleanup_error=None,
    ):
        self.events = []
        self.initial = Task()
        self.rearmed = Task()
        self.product = Task()
        self.request = Task()
        self.tasks = {Task()}
        self.product_leak = product_leak
        self.initial_leak = initial_leak
        self.unfinished = unfinished
        self.body_error = body_error
        self.cleanup_error = cleanup_error
        self.disconnect = disconnect
        self.bad_runtime = bad_runtime
        self.bad_payload = bad_payload
        self.gathered = []
        self.created = []
        self.timeouts = []
        self.gather_options = []

    async def __aenter__(self):
        self.events.append("listener_enter")
        self.tasks.add(self.initial)
        payloads = [] if self.disconnect else [{}]
        if self.bad_payload:
            payloads.append({})
        return "controlled-upstream", self, self, payloads

    async def __aexit__(self, *exception):
        self.events.append("listener_exit")
        self.rearmed.finished = True
        if not self.initial_leak:
            self.initial.finished = True
        if self.cleanup_error is not None:
            raise self.cleanup_error

    async def wait(self):
        self.events.append("event_wait")

    def put_nowait(self, message):
        self.events.append(message["type"])

    def create_task(self, awaitable):
        self.created.append(awaitable)
        self.events.append("request_created")
        self.tasks.add(self.request)
        if not self.initial_leak:
            self.initial.finished = True
            self.tasks.add(self.rearmed)
        if self.product_leak:
            self.tasks.add(self.product)
        return self.request

    async def wait_for(self, awaitable, timeout):
        self.timeouts.append(timeout)
        if awaitable is self.request:
            self.events.append("request_awaited")
            if self.unfinished:
                raise TimeoutError("primary request did not finish")
            self.request.finished = True
        else:
            await awaitable

    async def gather(self, *tasks, return_exceptions):
        self.gather_options.append(return_exceptions)
        self.gathered.extend(tasks)

    def list_items(self):
        self.events.append("review_checked")
        if self.body_error is not None:
            raise self.body_error
        return {"items": []}

    @property
    def _closed(self):
        self.events.append("runtime_checked")
        return not self.bad_runtime

    def run(self):
        namespace = {
            "asyncio": SimpleNamespace(
                all_tasks=lambda: set(self.tasks),
                create_task=self.create_task,
                wait_for=self.wait_for,
                gather=self.gather,
            ),
            "upstream": lambda **kwargs: self,
            "app": lambda *args: self.request,
            "scope": object(),
            "messages": SimpleNamespace(get=lambda: None, put_nowait=self.put_nowait),
            "send": object(),
            "sent": [{"type": "http.response.start", "status": 499}],
            "review": self,
            "runtimes": [self],
            "disconnect_before_inference": self.disconnect,
        }
        # Only the fixed checked-in test envelope is compiled, never app imports/setup.
        exec(compile(lifetime(), str(SOURCE), "exec"), namespace)
        inline(namespace["selected_lifetime"]())


@pytest.mark.parametrize("disconnect", (False, True))
def test_rearmed_listener_is_counted_only_after_its_owned_context_retires(disconnect):
    boundary = Boundary(disconnect=disconnect)
    boundary.run()
    assert boundary.events.index("request_awaited") < boundary.events.index("review_checked")
    assert boundary.events.index("review_checked") < boundary.events.index("runtime_checked")
    assert boundary.events.index("runtime_checked") < boundary.events.index("listener_exit")
    assert boundary.request.done() and not boundary.request.cancelled
    assert boundary.gathered == []
    assert len(boundary.created) == 1 and boundary.created[0] is boundary.request
    assert boundary.timeouts == ([2] if disconnect else [2, 2, 2])


def test_arbitrary_product_task_remains_visible_after_listener_retirement():
    boundary = Boundary(product_leak=True)
    with pytest.raises(AssertionError):
        boundary.run()
    assert boundary.events[-1] == "listener_exit"
    assert not boundary.product.done() and not boundary.product.cancelled


def test_baseline_precedes_initial_listener_so_its_retained_task_is_not_hidden():
    boundary = Boundary(initial_leak=True)
    with pytest.raises(AssertionError):
        boundary.run()
    assert boundary.events[-1] == "listener_exit"
    assert not boundary.initial.done()


def test_unfinished_primary_request_still_fails_and_only_it_is_cancelled():
    boundary = Boundary(unfinished=True, product_leak=True)
    with pytest.raises(TimeoutError, match="primary request did not finish"):
        boundary.run()
    assert boundary.request.cancelled and boundary.gathered == [boundary.request]
    assert len(boundary.gather_options) == 1 and boundary.gather_options[0] is True
    assert not boundary.product.cancelled
    assert boundary.events[-1] == "listener_exit"


@pytest.mark.parametrize("error_stage", ("body", "cleanup"))
def test_original_body_and_fixture_cleanup_errors_remain_visible(error_stage):
    primary = RuntimeError("controlled failure")
    boundary = Boundary(**{f"{error_stage}_error": primary})
    with pytest.raises(RuntimeError) as caught:
        boundary.run()
    assert caught.value is primary
    assert boundary.events[-1] == "listener_exit"


@pytest.mark.parametrize("verdict", ("runtime", "payload"))
def test_original_retirement_and_payload_assertions_precede_fixture_cleanup(verdict):
    boundary = Boundary(**{f"bad_{verdict}": True})
    with pytest.raises(AssertionError):
        boundary.run()
    assert boundary.events[-1] == "listener_exit"
    assert "review_checked" in boundary.events


@pytest.mark.parametrize("mutation", ("request_argument", "timeout", "gather_false", "gather_integer"))
def test_external_oracles_reject_drift_in_actual_request_arguments(monkeypatch, mutation):
    """Change only the selected real envelope; its external argument oracles must fail."""
    original_lifetime = lifetime

    def mutated_lifetime():
        tree = original_lifetime()
        changed = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if mutation == "request_argument" and node.func.attr == "create_task":
                node.args[0] = ast.copy_location(ast.Constant(None), node.args[0])
                changed += 1
            elif mutation == "timeout" and node.func.attr == "wait_for":
                node.args[1] = ast.copy_location(ast.Constant(20), node.args[1])
                changed += 1
            elif mutation.startswith("gather_") and node.func.attr == "gather":
                option = next(item for item in node.keywords if item.arg == "return_exceptions")
                option.value = ast.copy_location(ast.Constant(False if mutation == "gather_false" else 1), option.value)
                changed += 1
        assert changed
        return ast.fix_missing_locations(tree)

    monkeypatch.setitem(globals(), "lifetime", mutated_lifetime)
    with pytest.raises(AssertionError):
        if mutation.startswith("gather_"):
            test_unfinished_primary_request_still_fails_and_only_it_is_cancelled()
        else:
            test_rearmed_listener_is_counted_only_after_its_owned_context_retires(False)
