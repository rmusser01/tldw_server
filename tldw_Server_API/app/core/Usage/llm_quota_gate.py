"""Check the LLM quota at the call, for work no request boundary admitted (LLM usage accounting spec §4b, §5).

``user_to_check`` decides whether a call is checked at all. ``check_user_sync``
and ``check_user_async`` run the decision on the accounting loop, wherever the
call runs, and raise ``LLMQuotaExceededError`` when it refuses. These token and cost
prechecks remain best-effort. The separate daily call reservation is mandatory
for assigned users, including calls already prechecked at the HTTP boundary.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.config import usage_quotas_enabled
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.Usage.llm_accounting import get_accounting_loop
from tldw_Server_API.app.core.Usage.llm_call_context import (
    USER_KEY_SOURCE,
    current_llm_call_context,
    current_llm_user_id,
    in_accounted_call,
)
from tldw_Server_API.app.core.Usage.quota_checks import (
    LLM_CALLS_PER_DAY_KEY,
    LLM_COST_PER_DAY_KEY,
    LLM_COST_PER_MONTH_KEY,
    LLM_TOKENS_PER_MONTH_KEY,
    LLMQuotaRefusal,
    as_quota_user_id,
    consume_daily_llm_call,
    llm_quota_refusal,
)
from tldw_Server_API.app.core.Usage.quota_resolver import cached_limits

# How long a check handed to the accounting loop waits for its answer before admitting the call.
CHECK_TIMEOUT_SECONDS = 2.0
_LLM_LIMIT_KEYS = (LLM_TOKENS_PER_MONTH_KEY, LLM_COST_PER_DAY_KEY, LLM_COST_PER_MONTH_KEY)
_WARNED: set[str] = set()


def _warn_once(key: str, message: str) -> None:
    """Log a warning the first time ``key`` happens in this process, and at debug after that."""
    if key in _WARNED:
        logger.debug(message)
        return
    _WARNED.add(key)
    logger.warning(message)


def user_to_check(credential_source: str | None = None) -> int | None:
    """The user this call is checked for, or None when it is not checked.

    Not checked: a call on the user's own key (``credential_source`` ``user``),
    no user, an exempt or admitted (``prechecked``) context, a call nested in an
    accounted call, quotas off, or a user whose cached limits set no LLM key.
    """
    try:
        if credential_source == USER_KEY_SOURCE or in_accounted_call():
            return None
        context = current_llm_call_context()
        if context.exempt or context.prechecked:
            return None
        user_id = as_quota_user_id(current_llm_user_id())
        if user_id is None or not usage_quotas_enabled():
            return None
        limits = cached_limits(user_id)
        if limits is not None and all(limits.get(key) is None for key in _LLM_LIMIT_KEYS):
            return None
        return user_id
    except Exception as error:  # noqa: BLE001 - a check must never break an LLM call
        logger.bind(exception_type=type(error).__name__).warning("LLM quota check could not start; call admitted")
        return None


def daily_call_user(credential_source: str | None) -> int | None:
    """Capture the chargeable user before handing a stream to a different context."""
    if credential_source == USER_KEY_SOURCE or in_accounted_call() or current_llm_call_context().exempt:
        return None
    uid = as_quota_user_id(current_llm_user_id())
    if uid is None or not usage_quotas_enabled():
        return None
    limits = cached_limits(uid)
    if limits is not None and limits.get(LLM_CALLS_PER_DAY_KEY) is None:
        return None
    return uid


def _raise_if_refused(refusal: LLMQuotaRefusal | None) -> None:
    """Raise the 402 for a refusal."""
    if refusal is not None:
        raise LLMQuotaExceededError(**asdict(refusal))


def _running_loop() -> asyncio.AbstractEventLoop | None:
    """The loop running on this thread, or None."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _submit_daily(user_id: int, loop: asyncio.AbstractEventLoop) -> Future[LLMQuotaRefusal | None]:
    """Hand admission to the loop that owns the AuthNZ pool."""
    coro = consume_daily_llm_call(user_id)
    try:
        return asyncio.run_coroutine_threadsafe(coro, loop)
    except BaseException:
        coro.close()
        raise


async def reserve_daily_async(user_id: int | None) -> None:
    """Reserve before provider I/O, without exposing storage errors to clients."""
    if user_id is None:
        return
    try:
        loop = get_accounting_loop()
        if loop is None or loop is _running_loop():
            refusal = await consume_daily_llm_call(user_id)
        else:
            future = asyncio.wrap_future(_submit_daily(user_id, loop))
            refusal = await asyncio.wait_for(future, CHECK_TIMEOUT_SECONDS)
    except Exception as error:  # noqa: BLE001 - redact storage failures and deny dispatch
        logger.warning("Daily LLM admission unavailable ({})", type(error).__name__)
        raise HTTPException(503, "Daily LLM admission unavailable") from None
    _raise_if_refused(refusal)


async def _isolated_daily(user_id: int) -> LLMQuotaRefusal | None:
    """A blocking call cannot wait on its own event loop or borrow its pool."""
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

    pool = DatabasePool()
    try:
        await pool.initialize()
        return await consume_daily_llm_call(user_id, db_pool=pool)
    finally:
        await pool.close()


# Only for synchronous calls made directly on the accounting thread or outside
# a server. Keep the blocking bridge bounded and keep its pool off the server loop.
_daily_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm-daily")


def reserve_daily_sync(user_id: int | None) -> None:
    """Wait for an atomic reservation before a blocking provider can dispatch."""
    if user_id is None:
        return
    try:
        loop = get_accounting_loop()
        if loop is None or loop is _running_loop():
            future = _daily_worker.submit(lambda: asyncio.run(_isolated_daily(user_id)))
        else:
            future = _submit_daily(user_id, loop)
        try:
            refusal = future.result(timeout=CHECK_TIMEOUT_SECONDS)
        except TimeoutError:
            future.cancel()
            raise
    except Exception as error:  # noqa: BLE001 - redact storage failures and deny dispatch
        logger.warning("Daily LLM admission unavailable ({})", type(error).__name__)
        raise HTTPException(503, "Daily LLM admission unavailable") from None
    _raise_if_refused(refusal)


def check_user_sync(user_id: int) -> bool:
    """Check ``user_id`` from synchronous code; raise ``LLMQuotaExceededError`` when refused.

    Returns False when the check cannot run here, and the call goes ahead
    unchecked: on the accounting loop's own thread, where waiting would
    deadlock, or with no accounting loop. A check that times out or fails
    admits the call and returns True.
    """
    loop = get_accounting_loop()
    if loop is None:
        _warn_once(
            "no_loop",
            "No accounting loop is set, so synchronous LLM calls are not quota-checked "
            "(run job workers inside the server process)",
        )
        return False
    if _running_loop() is loop:
        _warn_once("on_loop", "A synchronous LLM call on the event loop's thread is not quota-checked")
        return False
    coro = llm_quota_refusal(user_id)
    try:
        future = asyncio.run_coroutine_threadsafe(coro, loop)
    except Exception as error:  # noqa: BLE001 - the loop closed between the two lines above
        coro.close()
        logger.bind(exception_type=type(error).__name__).warning("LLM quota check failed; call admitted")
        return True
    try:
        refusal = future.result(timeout=CHECK_TIMEOUT_SECONDS)
    except TimeoutError:
        future.cancel()
        logger.warning("LLM quota check timed out after {}s; call admitted", CHECK_TIMEOUT_SECONDS)
        return True
    except Exception as error:  # noqa: BLE001 - a check must never break an LLM call
        logger.bind(exception_type=type(error).__name__).warning("LLM quota check failed; call admitted")
        return True
    _raise_if_refused(refusal)
    return True


async def check_user_async(user_id: int) -> None:
    """Check ``user_id`` from a coroutine; raise ``LLMQuotaExceededError`` when refused.

    On the accounting loop, or with none captured, the decision is awaited
    here. From another loop it is handed to the accounting loop. A check that
    times out or fails admits the call.
    """
    try:
        running = asyncio.get_running_loop()
        target = get_accounting_loop() or running
        if target is running:
            refusal = await llm_quota_refusal(user_id)
        else:
            coro = llm_quota_refusal(user_id)
            try:
                future = asyncio.run_coroutine_threadsafe(coro, target)
            except Exception:
                coro.close()
                raise
            try:
                refusal = await asyncio.wait_for(asyncio.wrap_future(future), CHECK_TIMEOUT_SECONDS)
            except TimeoutError:
                logger.warning("LLM quota check timed out after {}s; call admitted", CHECK_TIMEOUT_SECONDS)
                return
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise  # the caller itself was cancelled
                logger.warning("LLM quota check was cancelled by the accounting loop; call admitted")
                return
    except Exception as error:  # noqa: BLE001 - a check must never break an LLM call
        logger.bind(exception_type=type(error).__name__).warning("LLM quota check failed; call admitted")
        return
    _raise_if_refused(refusal)


def check_llm_call_sync(credential_source: str | None = None) -> bool:
    """Check the current call from synchronous code. False when it could not be checked here."""
    user_id = user_to_check(credential_source)
    return True if user_id is None else check_user_sync(user_id)


async def check_llm_call_async(credential_source: str | None = None) -> None:
    """Check the current call from a coroutine."""
    user_id = user_to_check(credential_source)
    if user_id is not None:
        await check_user_async(user_id)
