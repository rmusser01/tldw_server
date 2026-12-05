"""Exercise the checked-in test's lifetime boundary without a loop or listener."""

import ast
import copy
from collections import deque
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


def queued_lifetime():
    """Select actual owned teardown/census and installed stdlib accept/stop only."""
    tree = ast.parse(SOURCE.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "upstream")
    teardown = next(node for node in owner.body if isinstance(node, ast.Try)).finalbody
    original = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == TARGET)
    census = next(node for node in original.body if isinstance(node, ast.Assert) and "all_tasks" in ast.unparse(node))
    selected = ast.parse(
        "async def selected_teardown():\n pass\nasync def selected_census():\n await selected_teardown()"
    )
    selected.body[0].body = copy.deepcopy(teardown)
    selected.body[1].body.append(copy.deepcopy(census))
    stdlib = Path(ast.__file__).with_name("asyncio")
    for filename, class_name, method_name in (
        ("windows_events.py", "IocpProactor", "accept"),
        ("proactor_events.py", "BaseProactorEventLoop", "_stop_serving"),
    ):
        module = ast.parse((stdlib / filename).read_text())
        cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        selected.body.append(
            next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
        )
    return ast.fix_missing_locations(selected)


class QueuedCancellation(BaseException):
    """Controlled cancellation identity; no actual task or native loop exists."""


class QueuedFuture:
    def __init__(self, queue):
        self.queue = queue
        self.finished = False
        self.error = None
        self.value = None
        self.callbacks = []

    def done(self):
        return self.finished

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value

    def __await__(self):
        if not self.finished:
            yield self
        return self.result()

    def add_done_callback(self, callback):
        if self.finished:
            self.queue.call_soon(callback, self)
        else:
            self.callbacks.append(callback)

    def finish(self, *, value=None, error=None):
        self.finished, self.value, self.error = True, value, error
        for callback in self.callbacks:
            self.queue.call_soon(callback, self)
        self.callbacks.clear()

    def cancel(self):
        self.finish(error=QueuedCancellation())


class QueuedTask(QueuedFuture):
    def __init__(self, queue, coroutine):
        super().__init__(queue)
        self.coroutine = coroutine

    def advance(self, _future=None):
        try:
            future = self.coroutine.send(None)
        except StopIteration as finished:
            self.finish(value=finished.value)
        except (AssertionError, RuntimeError, QueuedCancellation) as error:
            self.finish(error=error)
        else:
            future.add_done_callback(self.advance)


class QueuedBoundary:
    """Finite FIFO fake callbacks, never an event loop, transport or task loader."""

    def __init__(
        self,
        *,
        accept_started=False,
        product_leak=False,
        accept_leak=False,
        handler=False,
        error_stage=None,
        error=None,
    ):
        self.ready = deque()
        self.tasks = set()
        self.before = set()
        self.created = []
        self.events = []
        self.waiter = None
        self.wait_calls = 0
        self.close_calls = 0
        self.gathered = []
        self.gather_options = []
        self.error_stage, self.error = error_stage, error
        self.product = Task()
        self.handler = Task()
        self.handlers = {self.handler} if handler else set()
        self.tasks.update(self.handlers)
        if product_leak:
            self.tasks.add(self.product)
        self.accept_future = QueuedFuture(self)
        namespace = {
            "server": self,
            "handlers": self.handlers,
            "before": self.before,
            "asyncio": SimpleNamespace(create_task=self.create_task, gather=self.gather, all_tasks=self.all_tasks),
            "tasks": SimpleNamespace(ensure_future=lambda coroutine, loop: self.create_task(coroutine)),
            "exceptions": SimpleNamespace(CancelledError=QueuedCancellation),
            "NULL": None,
            "_overlapped": SimpleNamespace(Overlapped=lambda _: SimpleNamespace(AcceptEx=lambda *args: None)),
        }
        # Only fixed checked-in teardown/census and installed stdlib methods, with fake globals.
        exec(compile(queued_lifetime(), "owned-queued-retirement", "exec"), namespace)
        self.namespace = namespace
        self.listener = SimpleNamespace(family=2, fileno=lambda: 4, close=lambda: self.events.append("listener_closed"))
        connection = SimpleNamespace(fileno=lambda: 5, close=lambda: self.events.append("accept_connection_closed"))
        self._proactor = SimpleNamespace(
            _loop=self,
            _register_with_iocp=lambda _: None,
            _get_accept_socket=lambda _: connection,
            _register=lambda *args: self.accept_future,
            _stop_serving=lambda _: None,
        )
        namespace["accept"](self._proactor, self.listener)
        self.accept_task = next(iter(self.tasks - self.handlers - {self.product}))
        self._accept_futures = {} if accept_leak else {4: self.accept_future}
        if accept_started:
            callback, args = self.ready.popleft()
            callback(*args)

    def call_soon(self, callback, *args):
        self.ready.append((callback, args))

    def create_task(self, coroutine):
        self.created.append(coroutine)
        task = QueuedTask(self, coroutine)
        self.tasks.add(task)
        self.call_soon(task.advance)
        return task

    def close(self):
        self.close_calls += 1
        self.events.append("listener_close")
        self.namespace["_stop_serving"](self, self.listener)

    def wait_closed(self):
        self.wait_calls += 1

        async def wait():
            self.events.append("wait_closed_awaited")
            if self.error_stage == "wait":
                raise self.error

        self.waiter = wait()
        return self.waiter

    async def gather(self, *tasks, return_exceptions):
        self.gathered.extend(tasks)
        self.gather_options.append(return_exceptions)
        if self.error_stage == "gather":
            raise self.error

    def all_tasks(self):
        self.events.append("census")
        return set(self.tasks)

    def run(self, *, census=True, primary=None):
        async def with_primary():
            try:
                raise primary
            finally:
                await self.namespace["selected_teardown"]()

        coroutine = (
            with_primary()
            if primary is not None
            else self.namespace["selected_census" if census else "selected_teardown"]()
        )
        root = QueuedTask(self, coroutine)
        self.tasks.add(root)
        self.before.add(root)
        try:
            # The fixture executes in an already-running owner, not a newly scheduled child.
            root.advance()
            for _ in range(100):
                if root.done():
                    return root.result()
                if not self.ready:
                    raise AssertionError("Controlled retirement suspended without a queued callback")
                callback, args = self.ready.popleft()
                callback(*args)
            raise AssertionError("Controlled retirement exceeded its finite callback cap")
        finally:
            for task in self.tasks:
                if isinstance(task, QueuedTask) and not task.done():
                    task.coroutine.close()


@pytest.mark.parametrize("accept_started", (False, True))
def test_actual_teardown_joins_queued_accept_cancellation_before_the_unfiltered_census(accept_started):
    boundary = QueuedBoundary(accept_started=accept_started)
    boundary.run()
    assert boundary.events.index("listener_close") < boundary.events.index("accept_connection_closed")
    assert boundary.events.index("accept_connection_closed") < boundary.events.index("census")
    assert boundary.accept_task.done() and isinstance(boundary.accept_task.error, QueuedCancellation)
    assert boundary.close_calls == boundary.wait_calls == 1
    assert len(boundary.created) == 2 and boundary.created[1] is boundary.waiter
    assert boundary.gathered == [] and boundary.gather_options == [True]


def test_queued_retirement_still_exposes_an_arbitrary_product_task():
    boundary = QueuedBoundary(product_leak=True)
    with pytest.raises(AssertionError):
        boundary.run()
    assert not boundary.product.done() and not boundary.product.cancelled


def test_queued_retirement_still_exposes_an_accept_future_that_was_not_cancelled():
    boundary = QueuedBoundary(accept_leak=True)
    with pytest.raises(AssertionError):
        boundary.run()
    assert not boundary.accept_future.done() and not boundary.accept_task.done()
    assert "accept_connection_closed" not in boundary.events


@pytest.mark.parametrize("stage", ("wait", "gather"))
@pytest.mark.parametrize("error_type", (RuntimeError, QueuedCancellation))
def test_queued_teardown_forwards_the_same_cleanup_error_or_cancellation(stage, error_type):
    error = error_type("controlled cleanup failure")
    boundary = QueuedBoundary(handler=True, product_leak=True, error_stage=stage, error=error)
    with pytest.raises(error_type) as caught:
        boundary.run()
    assert caught.value is error
    assert boundary.close_calls == boundary.wait_calls == 1
    assert boundary.handler.cancelled is (stage == "gather")
    assert not boundary.product.cancelled


def test_actual_teardown_cancels_and_gathers_only_its_owned_handlers_once():
    boundary = QueuedBoundary(handler=True, product_leak=True)
    boundary.run(census=False)
    assert boundary.handler.cancelled and boundary.gathered == [boundary.handler]
    assert boundary.gather_options == [True]
    assert not boundary.product.cancelled


@pytest.mark.parametrize("error_type", (RuntimeError, QueuedCancellation))
def test_actual_teardown_preserves_the_same_primary_body_error_or_cancellation(error_type):
    primary = error_type("controlled primary failure")
    boundary = QueuedBoundary(handler=True, product_leak=True)
    with pytest.raises(error_type) as caught:
        boundary.run(primary=primary)
    assert caught.value is primary
    assert boundary.close_calls == boundary.wait_calls == 1
    assert boundary.handler.cancelled and not boundary.product.cancelled
