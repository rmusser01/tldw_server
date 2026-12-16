# transaction_utils.py
# Description: Database transaction utilities for ensuring ACID properties
#
# Imports
import asyncio
import functools
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from typing import Any, Callable, Optional, TypeVar

from loguru import logger

from tldw_Server_API.app.core.DB_Management.async_db_wrapper import AsyncDatabaseWrapper
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.Utils.backoff import capped_exponential_delay

#######################################################################################################################
#
# Type definitions:

T = TypeVar('T')

#######################################################################################################################
#
# Functions:

def _enter_transaction(db: CharactersRAGDB, stack: ExitStack, max_retries: int) -> Iterator[float]:
    """Yield each admission delay and register the successful transaction's exit."""
    if max_retries < 1:
        raise CharactersRAGDBError(f"Transaction failed after {max_retries} retries")
    for attempt in range(1, max_retries + 1):
        try:
            stack.enter_context(db.transaction())
            return
        except ConflictError:
            if attempt == max_retries:
                raise
            delay = capped_exponential_delay(attempt, base_s=0.1, jitter=False)
            logger.warning("Transaction entry conflict, retrying in {}s (attempt {}/{})", delay, attempt, max_retries)
            yield delay


@contextmanager
def _transaction_stack() -> Iterator[ExitStack]:
    """Run rollback or commit before translating unexpected storage errors."""
    try:
        with ExitStack() as stack:
            yield stack
    except (InputError, CharactersRAGDBError) as exc:
        logger.error("Database transaction failed ({})", type(exc).__name__)
        raise
    except Exception as exc:  # noqa: BLE001 - preserve the database adapter's exception contract.
        logger.error("Unexpected database transaction error ({})", type(exc).__name__)
        raise CharactersRAGDBError(f"Transaction failed: {exc}") from exc


@asynccontextmanager
async def db_transaction(db: CharactersRAGDB, max_retries: int = 3) -> AsyncIterator[CharactersRAGDB]:
    """Join a transaction on the calling thread, yielding to the loop between entry attempts."""
    with _transaction_stack() as stack:
        for delay in _enter_transaction(db, stack, max_retries):
            await asyncio.sleep(delay)
        yield db


@contextmanager
def sync_db_transaction(db: CharactersRAGDB, max_retries: int = 3) -> Iterator[CharactersRAGDB]:
    """Keep entry, bounded admission retries, the body and exit on the calling worker."""
    with _transaction_stack() as stack:
        for delay in _enter_transaction(db, stack, max_retries):
            time.sleep(delay)
        yield db


@contextmanager
def sync_keyword_publication(db: CharactersRAGDB) -> Iterator[Any]:
    """Retry only admission. Never repeat user writes or a commit on the same snippet."""
    with ExitStack() as stack:
        for attempt in range(1, 4):
            try:
                conn = stack.enter_context(db._keyword_publication())
            except ConflictError:
                if attempt == 3:
                    raise
                time.sleep(capped_exponential_delay(attempt, base_s=0.1, jitter=False))
            else:
                yield conn
                return


async def run_transaction(
    adb: AsyncDatabaseWrapper,
    fn: Callable[[CharactersRAGDB], T],
    *,
    max_retries: int = 3,
) -> T:
    """
    Execute a synchronous function within a single-threaded transaction safely.

    This ensures that the transaction, and all DB calls inside `fn`, run on the
    same worker thread (using the wrapper's executor). This is the recommended
    pattern for multi-step operations from async code when you need true
    transactional guarantees.

    Args:
        adb: AsyncDatabaseWrapper for a CharactersRAGDB instance
        fn: A callable that receives the underlying CharactersRAGDB and returns a value
        max_retries: Number of retries on ConflictError

    Returns:
        The value returned by `fn`.
    """
    loop = asyncio.get_running_loop()
    retries = 0
    last_err: Optional[Exception] = None

    def _run_once() -> T:  # type: ignore[override]
        with adb.db.transaction():
            return fn(adb.db)

    while retries < max_retries:
        try:
            return await loop.run_in_executor(adb._executor, _run_once)  # type: ignore[attr-defined]
        except ConflictError as ce:
            last_err = ce
            retries += 1
            if retries < max_retries:
                wait_time = 0.1 * (2 ** retries)
                logger.warning(
                    f"Transaction conflict in run_transaction, retrying in {wait_time}s (attempt {retries}/{max_retries})"
                )
                await asyncio.sleep(wait_time)
            else:
                raise
        except InputError:
            raise
        except CharactersRAGDBError:
            # Non-conflict DB errors: surface to caller
            raise
        except Exception as e:  # noqa: BLE001
            # Unexpected error
            raise CharactersRAGDBError(f"Transaction failed: {e}") from e

    # Exhausted retries
    if last_err:
        raise last_err
    raise CharactersRAGDBError("Transaction failed after retries")


def transactional(max_retries: int = 3):
    """
    Decorator to make a function transactional with automatic retry logic.

    Args:
        max_retries: Maximum number of retries for transient failures

    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            # Try to find the db parameter
            db = None
            for arg in args:
                if isinstance(arg, CharactersRAGDB):
                    db = arg
                    break
            if not db:
                db = kwargs.get('db')

            if not db:
                # No database parameter found, run without transaction
                return await func(*args, **kwargs)

            async with db_transaction(db, max_retries):
                return await func(*args, **kwargs)

        return wrapper
    return decorator


async def save_conversation_with_messages(
    db: CharactersRAGDB | AsyncDatabaseWrapper,
    conversation_data: dict,
    messages: list[dict],
    max_retries: int = 3
) -> tuple[str, list[str]]:
    """
    Save a conversation and its messages in a single transaction.

    Args:
        db: Database instance
        conversation_data: Conversation data dictionary
        messages: List of message dictionaries
        max_retries: Maximum retry attempts

    Returns:
        Tuple of (conversation_id, list of message_ids)

    Raises:
        CharactersRAGDBError: On database errors
    """
    # If provided an AsyncDatabaseWrapper, execute within a single executor-held transaction
    if isinstance(db, AsyncDatabaseWrapper):
        def _work(sync_db: CharactersRAGDB) -> tuple[str, list[str]]:
            conversation_id = sync_db.add_conversation(conversation_data)
            if not conversation_id:
                raise CharactersRAGDBError("Failed to create conversation")
            message_ids: list[str] = []
            for message in messages:
                message_payload = dict(message)
                message_payload['conversation_id'] = conversation_id
                message_id = sync_db.add_message(message_payload)
                if not message_id:
                    raise CharactersRAGDBError(
                        f"Failed to add message to conversation {conversation_id}"
                    )
                message_ids.append(message_id)
            return conversation_id, message_ids

        return await run_transaction(db, _work, max_retries=max_retries)

    # Fallback: use async transaction wrapper that may block event loop if used directly in async contexts
    async with db_transaction(db, max_retries):
        conversation_id = db.add_conversation(conversation_data)  # type: ignore[attr-defined]
        if not conversation_id:
            raise CharactersRAGDBError("Failed to create conversation")
        message_ids = []
        for message in messages:
            message_payload = dict(message)
            message_payload['conversation_id'] = conversation_id
            message_id = db.add_message(message_payload)  # type: ignore[attr-defined]
            if not message_id:
                raise CharactersRAGDBError(
                    f"Failed to add message to conversation {conversation_id}"
                )
            message_ids.append(message_id)
        return conversation_id, message_ids


async def update_conversation_with_rollback(
    db: CharactersRAGDB | AsyncDatabaseWrapper,
    conversation_id: str,
    updates: dict,
    new_messages: Optional[list[dict]] = None
) -> bool:
    """
    Update a conversation and optionally add new messages, with rollback on failure.

    Args:
        db: Database instance
        conversation_id: ID of the conversation to update
        updates: Dictionary of updates to apply
        new_messages: Optional list of new messages to add

    Returns:
        True if successful, False otherwise
    """
    try:
        if isinstance(db, AsyncDatabaseWrapper):
            def _work(sync_db: CharactersRAGDB) -> bool:
                if updates:
                    success = sync_db.update_conversation(conversation_id, updates)
                    if not success:
                        raise CharactersRAGDBError(
                            f"Failed to update conversation {conversation_id}"
                        )
                if new_messages:
                    for message in new_messages:
                        message_payload = dict(message)
                        message_payload['conversation_id'] = conversation_id
                        message_id = sync_db.add_message(message_payload)
                        if not message_id:
                            raise CharactersRAGDBError(
                                f"Failed to add message to conversation {conversation_id}"
                            )
                return True

            return await run_transaction(db, _work)

        async with db_transaction(db):
            if updates:
                success = db.update_conversation(conversation_id, updates)  # type: ignore[attr-defined]
                if not success:
                    raise CharactersRAGDBError(
                        f"Failed to update conversation {conversation_id}"
                    )
            if new_messages:
                for message in new_messages:
                    message_payload = dict(message)
                    message_payload['conversation_id'] = conversation_id
                    message_id = db.add_message(message_payload)  # type: ignore[attr-defined]
                    if not message_id:
                        raise CharactersRAGDBError(
                            f"Failed to add message to conversation {conversation_id}"
                        )
            return True
    except Exception as e:
        logger.error("Failed to update conversation ({})", type(e).__name__)
        return False


#
# End of transaction_utils.py
#######################################################################################################################
