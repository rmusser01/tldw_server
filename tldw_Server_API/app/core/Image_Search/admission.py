"""Application-governor admission shared by every image-search transport."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from ..Resource_Governance.governor import ResourceGovernor, RGRequest
from ..Resource_Governance.governor_redis import RedisResourceGovernor
from .contracts import ImageSearchError, SearchContext

_CLEANUP_TIMEOUT = 10


async def check_governor_topology(governor: ResourceGovernor, *, single_worker: bool) -> None:
    """Require real shared Redis, or explicitly application-scoped memory."""
    try:
        capabilities = await governor.capabilities()
    except Exception:  # noqa: BLE001 - infrastructure boundary must sanitize arbitrary governor errors
        raise ImageSearchError("backend_unavailable", "Image search admission unavailable") from None
    backend = capabilities.get("backend")
    if backend == "redis" and capabilities.get("real_redis") is True:
        return
    if single_worker and backend == "memory":
        return
    raise ImageSearchError("backend_unavailable", "Image search requires a shared governor")


async def _settle(task: asyncio.Task[None], deadline: float) -> None:
    """Settle only owned work, retaining one cleanup deadline across cancellations."""
    while not task.done():
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            task.cancel()
            # An unknown Redis outcome expires via the policy TTL; never admit it.
            task.add_done_callback(lambda completed: None if completed.cancelled() else completed.exception())
            raise ImageSearchError("backend_unavailable", "Image search admission cleanup timed out")
        try:
            await asyncio.wait_for(asyncio.shield(task), remaining)
        except asyncio.CancelledError:
            continue
        except TimeoutError:
            continue
        except Exception:  # noqa: BLE001 - sanitize the owned task's exception below
            break  # Retrieve the owned exception through the safe boundary below.
    try:
        task.result()
    except ImageSearchError:
        raise
    except Exception:  # noqa: BLE001 - cleanup errors must not expose credentials through exception chains
        raise ImageSearchError("backend_unavailable", "Image search admission cleanup failed") from None


@asynccontextmanager
async def admit(
    governor: ResourceGovernor,
    context: SearchContext,
    backend_id: str,
    *,
    cleanup_deadline: Callable[[], float | None] | None = None,
) -> AsyncIterator[None]:
    """Retain one backend lease and charge one user allowance, including retries."""
    backend_handle = None
    owned_cleanup_deadline = None
    cancellation_requested = False

    def cleanup_limit() -> float:
        nonlocal owned_cleanup_deadline
        if owned_cleanup_deadline is None:
            owned_cleanup_deadline = asyncio.get_running_loop().time() + _CLEANUP_TIMEOUT
        shared = cleanup_deadline() if cleanup_deadline else None
        return min(owned_cleanup_deadline, shared) if shared is not None else owned_cleanup_deadline

    async def reserve(request: RGRequest, denial_code: str) -> str:
        decision, handle = await governor.reserve(request)
        if not decision.allowed or not handle:
            reason = "backend_unavailable" if decision.details.get("reason") == "unavailable" else denial_code
            raise ImageSearchError(
                reason,
                "Image search admission denied",
                retry_after_seconds=decision.retry_after if reason == "rate_limited" else None,
            )
        return handle

    async def enter() -> None:
        nonlocal backend_handle
        backend_handle = await reserve(
            RGRequest(
                entity=f"service:image_search:{backend_id}",
                categories={"streams": {"units": 1}},
                tags={"policy_id": "image_search.backend", "strict_atomic": "true"},
            ),
            "rate_limited",
        )
        if cancellation_requested:
            return
        user_handle = await reserve(
            RGRequest(
                entity=f"user:{context.user_id}",
                categories={"requests": {"units": 1}},
                tags={"policy_id": "image_search.requests", "strict_atomic": "true"},
            ),
            "rate_limited",
        )
        # Never refund an admitted request, including ambiguous submission.
        await governor.commit(user_handle)
        if isinstance(governor, RedisResourceGovernor):
            await check_governor_topology(governor, single_worker=False)

    entering = asyncio.create_task(enter())
    try:
        try:
            await asyncio.shield(entering)
        except asyncio.CancelledError:
            cancellation_requested = True
            try:
                await _settle(entering, cleanup_limit())
            finally:
                raise asyncio.CancelledError from None
        except ImageSearchError:
            raise
        except Exception:  # noqa: BLE001 - infrastructure boundary must sanitize arbitrary governor errors
            raise ImageSearchError("backend_unavailable", "Image search admission unavailable") from None
        yield
    finally:
        if backend_handle:
            deadline = cleanup_limit()
            if deadline <= asyncio.get_running_loop().time():
                raise ImageSearchError("backend_unavailable", "Image search admission cleanup timed out")
            releasing = asyncio.create_task(governor.release(backend_handle))
            try:
                await asyncio.wait_for(asyncio.shield(releasing), max(0, deadline - asyncio.get_running_loop().time()))
            except asyncio.CancelledError:
                try:
                    await _settle(releasing, deadline)
                finally:
                    raise asyncio.CancelledError from None
            except TimeoutError:
                await _settle(releasing, deadline)
            except Exception:  # noqa: BLE001 - cleanup errors must not expose credentials through exception chains
                raise ImageSearchError("backend_unavailable", "Image search admission cleanup failed") from None
