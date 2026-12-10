# async_db_wrapper.py
# Description: Async wrapper for database operations to prevent blocking the event loop
#
# Imports
import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, Optional, TypeVar

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.runtime import owner_checkout_held_on_caller
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Utils.executor_registry import register_executor

#######################################################################################################################
#
# Type definitions:

T = TypeVar('T')

#######################################################################################################################
#
# Constants:

# Thread pool for database operations
DB_THREAD_POOL = ThreadPoolExecutor(max_workers=10, thread_name_prefix="db_worker")
register_executor("db_thread_pool", DB_THREAD_POOL)

#######################################################################################################################
#
# Functions:

class AsyncDatabaseWrapper:
    """
    Async wrapper for CharactersRAGDB to prevent blocking the event loop.
    All database operations are executed in a thread pool.
    """

    def __init__(self, db: CharactersRAGDB):
        """
        Initialize the async database wrapper.

        Args:
            db: The synchronous database instance to wrap
        """
        self.db = db
        self._executor = DB_THREAD_POOL

    async def add_conversation(self, conversation_data: dict[str, Any]) -> Optional[str]:
        """
        Async version of add_conversation.

        Args:
            conversation_data: Conversation data dictionary

        Returns:
            Conversation ID if successful, None otherwise
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            functools.partial(self.db.add_conversation, conversation_data),
        )

    async def get_conversation_by_id(self, conversation_id: str) -> Optional[dict[str, Any]]:
        """
        Async version of get_conversation_by_id.

        Args:
            conversation_id: The conversation ID to retrieve

        Returns:
            Conversation data if found, None otherwise
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            functools.partial(self.db.get_conversation_by_id, conversation_id),
        )

    async def add_message(self, message_data: dict[str, Any]) -> Optional[str]:
        """
        Async version of add_message.

        Args:
            message_data: Message data dictionary

        Returns:
            Message ID if successful, None otherwise
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            functools.partial(self.db.add_message, message_data),
        )

    async def get_messages_for_conversation(
        self,
        conversation_id: str,
        limit: Optional[int] = None,
        offset: int = 0,
        page_size: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Async version of get_messages_for_conversation with pagination support.

        Args:
            conversation_id: The conversation ID
            limit: Maximum number of messages to retrieve
            offset: Number of messages to skip

        Returns:
            List of message dictionaries
        """
        # If a limit is provided, fetch a single page from the database.
        if limit is not None:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._executor,
                functools.partial(
                    self.db.get_messages_for_conversation,
                    conversation_id,
                    limit=limit,
                    offset=offset,
                ),
            )

        # Otherwise, stream pages from the database until exhaustion.
        results: list[dict[str, Any]] = []
        current_offset = offset
        loop = asyncio.get_running_loop()
        while True:
            page = await loop.run_in_executor(
                self._executor,
                functools.partial(
                    self.db.get_messages_for_conversation,
                    conversation_id,
                    limit=page_size,
                    offset=current_offset,
                ),
            )
            if not page:
                break
            results.extend(page)
            current_offset += page_size
            # small pause to avoid hammering DB
            await asyncio.sleep(0.005)
        return results

    async def get_character_card_by_id(self, character_id: Any) -> Optional[dict[str, Any]]:
        """
        Async version of get_character_card_by_id.

        Args:
            character_id: The character ID to retrieve

        Returns:
            Character card data if found, None otherwise
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            functools.partial(self.db.get_character_card_by_id, character_id),
        )

    async def get_character_card_by_name(self, name: str) -> Optional[dict[str, Any]]:
        """
        Async version of get_character_card_by_name.

        Args:
            name: The character name to search for

        Returns:
            Character card data if found, None otherwise
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            functools.partial(self.db.get_character_card_by_name, name),
        )

    async def batch_add_messages(
        self, messages: list[dict[str, Any]], *, admission: NativeAdmission | None = None,
    ) -> list[str | None]:
        """
        Add multiple messages in a single batch operation.

        Args:
            messages: List of message data dictionaries

        Returns:
            List of message IDs (None for failed inserts)
        """
        # A caller retaining the only checkout cannot wait for an executor checkout.
        # Keep its clean checkout on this thread, and refuse an open transaction.
        held = owner_checkout_held_on_caller(self.db)
        accepted = [dict(message) for message in messages]
        with nullcontext() if held else chacha_operation(independent=True):
            if admission is None:
                admission = self.db.capture_chat_write_admission()
            else:
                self.db.require_idle_chat_write_connection()
            targets = [
                self.db.conversation_store.capture_write_target(cid)
                for cid in sorted({message["conversation_id"] for message in accepted})
            ]

        def batch_insert() -> list[str]:
            results = []
            with (nullcontext() if held else chacha_operation(independent=True)), self.db.savepoint_transaction() as conn:
                self.db.require_chat_write_admission(admission, conn=conn)
                for target in targets:
                    self.db.conversation_store.require_write_target(target, conn=conn)
                for msg in accepted:
                    msg_id = self.db.add_message(msg, conn=conn)
                    if not msg_id:
                        raise CharactersRAGDBError("Failed to insert message in batch")
                    results.append(msg_id)
            return results

        if held:
            return batch_insert()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            batch_insert,
        )

    def __getattr__(self, name: str) -> Any:
        """
        Fallback for any methods not explicitly wrapped.
        Automatically wraps them in async execution.

        Args:
            name: Method name to access

        Returns:
            Async wrapper for the method
        """
        attr = getattr(self.db, name)
        if callable(attr):
            @functools.wraps(attr)
            async def async_wrapper(*args, **kwargs):
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(
                    self._executor,
                    functools.partial(attr, *args, **kwargs),
                )
            return async_wrapper
        return attr


def create_async_db(db: CharactersRAGDB) -> AsyncDatabaseWrapper:
    """
    Factory function to create an async database wrapper.

    Args:
        db: Synchronous database instance

    Returns:
        Async database wrapper
    """
    return AsyncDatabaseWrapper(db)


async def paginated_history_retrieval(
    db: AsyncDatabaseWrapper,
    conversation_id: str,
    page_size: int = 50,
    max_messages: Optional[int] = None
) -> list[dict[str, Any]]:
    """
    Retrieve conversation history in pages to manage memory.

    Args:
        db: Async database wrapper
        conversation_id: Conversation to retrieve
        page_size: Number of messages per page
        max_messages: Maximum total messages to retrieve

    Returns:
        List of messages (most recent first)
    """
    messages = []
    offset = 0

    while True:
        # Get a page of messages
        page = await db.get_messages_for_conversation(
            conversation_id,
            limit=page_size,
            offset=offset
        )

        if not page:
            break

        messages.extend(page)
        offset += page_size

        # Check if we've reached the maximum
        if max_messages and len(messages) >= max_messages:
            messages = messages[:max_messages]
            break

        # Small delay to prevent overwhelming the database
        await asyncio.sleep(0.01)

    return messages


async def cleanup_old_conversations(
    db: AsyncDatabaseWrapper,
    days_to_keep: int = 30,
    batch_size: int = 100
) -> int:
    """
    Clean up old conversations for data retention compliance.

    Args:
        db: Async database wrapper
        days_to_keep: Number of days to retain conversations
        batch_size: Number of conversations to delete per batch

    Returns:
        Number of conversations deleted
    """
    import datetime

    cutoff_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
    deleted_count = 0

    # This would need to be implemented in the base DB class
    # For now, we'll return a placeholder
    logger.info(f"Would clean up conversations older than {cutoff_date}")

    return deleted_count
