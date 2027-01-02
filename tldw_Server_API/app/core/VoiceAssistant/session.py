# VoiceAssistant/session.py
# Voice Session Manager - Maintains context across voice commands
#
#######################################################################################################################
import asyncio
import contextlib
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

from .db_helpers import get_voice_session
from .schemas import VoiceIntent, VoiceSessionContext, VoiceSessionState


class VoiceSessionManager:
    """
    Manages voice assistant sessions and their contexts.

    Sessions track:
    - Conversation history for context
    - Pending confirmations
    - Session state (idle, listening, processing, etc.)
    - Last action results
    """

    # Session timeout in seconds (30 minutes of inactivity)
    SESSION_TIMEOUT = 30 * 60

    # Maximum concurrent sessions per user
    MAX_SESSIONS_PER_USER = 5

    def __init__(self):
        """Initialize the session manager."""
        self._sessions: dict[str, VoiceSessionContext] = {}
        self._user_sessions: dict[int, set] = {}
        self._cleanup_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        """Start the session manager and cleanup task."""
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            logger.info("Voice session manager started")

    async def stop(self) -> None:
        """Stop the session manager."""
        if self._cleanup_task:
            self._cleanup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._cleanup_task
            self._cleanup_task = None
            logger.info("Voice session manager stopped")

    async def _cleanup_loop(self) -> None:
        """Periodically clean up expired sessions."""
        while True:
            try:
                await asyncio.sleep(60)  # Check every minute
                await self._cleanup_expired_sessions()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in session cleanup loop: {e}")

    async def _cleanup_expired_sessions(self) -> None:
        """Remove sessions that have exceeded the timeout."""
        now = datetime.utcnow()
        timeout_threshold = now - timedelta(seconds=self.SESSION_TIMEOUT)

        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if session.last_activity < timeout_threshold
        ]

        for session_id in expired:
            await self.end_session(session_id)

        if expired:
            logger.debug(f"Cleaned up {len(expired)} expired voice sessions")

    async def create_session(
        self,
        user_id: int,
        metadata: Optional[dict[str, Any]] = None,
        *,
        reserved_id: str | None = None,
    ) -> VoiceSessionContext:
        """
        Create a new voice session.

        Args:
            user_id: User ID for the session
            metadata: Optional session metadata

        Returns:
            The new session context
        """
        session = VoiceSessionContext(
            session_id=reserved_id or str(uuid.uuid4()),
            user_id=user_id,
            metadata=metadata or {},
        )
        await self._remember(session)
        session.awaiting_first_save = True
        return session

    async def _remember(self, session: VoiceSessionContext) -> None:
        """Only a new cache entry can displace the oldest session."""
        ids = self._user_sessions.setdefault(session.user_id, set())
        if session.session_id not in ids and len(ids) >= self.MAX_SESSIONS_PER_USER:
            oldest = await self._get_oldest_session(session.user_id)
            if oldest:
                await self.end_session(oldest)
        self._sessions[session.session_id] = session
        ids.add(session.session_id)

    async def _get_oldest_session(self, user_id: int) -> Optional[str]:
        """Get the oldest session for a user."""
        if user_id not in self._user_sessions:
            return None

        oldest_id = None
        oldest_time = datetime.utcnow()

        for session_id in self._user_sessions[user_id]:
            session = self._sessions.get(session_id)
            if session and session.created_at < oldest_time:
                oldest_time = session.created_at
                oldest_id = session_id

        return oldest_id

    async def get_session(
        self,
        session_id: str,
        touch: bool = True,
    ) -> Optional[VoiceSessionContext]:
        """
        Get a session by ID.

        Args:
            session_id: The session ID
            touch: Whether to update last_activity timestamp

        Returns:
            The session context if found, None otherwise
        """
        session = self._sessions.get(session_id)
        if session and touch:
            session.last_activity = datetime.utcnow()
        return session

    async def get_or_create_session(
        self,
        session_id: Optional[str],
        user_id: int,
        metadata: Optional[dict[str, Any]] = None,
        *,
        db: Any = None,
        reserved_id: str | None = None,
    ) -> tuple[VoiceSessionContext, bool]:
        """Resolve owned, live state before allocating a server-generated identifier."""
        if session_id:
            cached = await self.get_session(session_id, touch=False)
            session = cached
            if db is not None:
                # A different worker can complete or delete a turn even when our cache is warm.
                session = await asyncio.to_thread(chacha_operation()(get_voice_session), db, session_id)
            cutoff = datetime.utcnow() - timedelta(seconds=self.SESSION_TIMEOUT)
            # A core caller may allocate the session before its first command.
            if session is None and cached and cached.user_id == user_id and cached.awaiting_first_save:
                if cached.last_activity >= cutoff:
                    cached.awaiting_first_save = False
                    return cached, True
            if session and session.user_id == user_id and session.last_activity >= cutoff:
                if session == cached:
                    session = cached
                if db is None:
                    session.last_activity = datetime.utcnow()
                elif session.state != VoiceSessionState.PROCESSING:
                    await self._remember(session)
                return session, False
            if cached and cached.user_id == user_id:
                await self.end_session(session_id)

        session = await self.create_session(user_id, metadata, reserved_id=reserved_id)
        session.awaiting_first_save = False
        return session, True

    async def claim_turn(self, session: VoiceSessionContext, db: Any, activity: str) -> bool:
        """Claim the last observed snapshot, consuming any pending confirmation once."""
        if session.state == VoiceSessionState.PROCESSING:
            return False
        claimed: bool = await asyncio.to_thread(
            chacha_operation()(db.voice_store.transition_voice_session),
            session.session_id, session.user_id, activity=activity,
            previous=session.state.value, target=VoiceSessionState.PROCESSING.value,
        )
        if claimed:
            await self._remember(session)
        return claimed

    async def release_cancelled_turn(self, session: VoiceSessionContext, db: Any, activity: str) -> None:
        """Release our unfinished claim without restoring a consumed approval or overwriting a committed turn."""
        session_id = session.session_id
        released = await asyncio.to_thread(
            chacha_operation()(db.voice_store.transition_voice_session),
            session_id,
            session.user_id,
            activity=activity,
            previous=VoiceSessionState.PROCESSING.value,
            target=VoiceSessionState.IDLE.value,
        )
        if released and self._sessions.get(session_id) is session:
            # The cache may contain a partial user turn. Restore the durable history on next use.
            await self.end_session(session_id)

    def _clear_cached_pending(self, session_id: str, user_id: int) -> bool:
        """Clear pending confirmation on a cached session only when owned and not PROCESSING."""
        cached = self._sessions.get(session_id)
        if cached is None:
            return False
        if cached.user_id != user_id or cached.state == VoiceSessionState.PROCESSING:
            return False
        cached.pending_intent = None
        if cached.state == VoiceSessionState.AWAITING_CONFIRMATION:
            cached.state = VoiceSessionState.IDLE
        return True

    async def cancel_pending(self, session_id: str, user_id: int, db: Any) -> bool:
        """Cancel only a live owned confirmation, including one created on another worker."""
        if db is not None:
            session = await asyncio.to_thread(chacha_operation()(get_voice_session), db, session_id)
            if not session:
                self._clear_cached_pending(session_id, user_id)
                return True
            if session.user_id != user_id:
                return True
            if not session.pending_intent:
                if session.state != VoiceSessionState.PROCESSING:
                    self._clear_cached_pending(session_id, user_id)
                return True
            if session.last_activity < datetime.utcnow() - timedelta(seconds=self.SESSION_TIMEOUT):
                self._clear_cached_pending(session_id, user_id)
                return True
            if not await asyncio.to_thread(
                chacha_operation()(db.voice_store.transition_voice_session),
                session_id, user_id, activity=session.last_activity.isoformat(),
                previous=VoiceSessionState.AWAITING_CONFIRMATION.value, target=VoiceSessionState.IDLE.value,
            ):
                return False
            self._clear_cached_pending(session_id, user_id)
            return True
        cached = self._sessions.get(session_id)
        if cached is None:
            return True
        if cached.user_id != user_id:
            return False
        if cached.state == VoiceSessionState.PROCESSING:
            return False
        return self._clear_cached_pending(session_id, user_id)

    async def end_session(self, session_id: str) -> bool:
        """
        End a voice session.

        Args:
            session_id: The session ID to end

        Returns:
            True if session was ended, False if not found
        """
        session = self._sessions.pop(session_id, None)
        if session:
            if session.user_id in self._user_sessions:
                self._user_sessions[session.user_id].discard(session_id)
            logger.debug(f"Ended voice session {session_id}")
            return True
        return False

    async def update_state(
        self,
        session_id: str,
        state: VoiceSessionState,
    ) -> bool:
        """
        Update session state.

        Args:
            session_id: The session ID
            state: New state

        Returns:
            True if updated, False if session not found
        """
        session = await self.get_session(session_id)
        if session:
            session.state = state
            return True
        return False

    async def add_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        """
        Add a conversation turn to the session.

        Args:
            session_id: The session ID
            role: Role (user, assistant, system)
            content: Turn content
            metadata: Optional turn metadata

        Returns:
            True if added, False if session not found
        """
        session = await self.get_session(session_id)
        if session:
            session.add_turn(role, content, metadata)
            return True
        return False

    async def set_pending_intent(
        self,
        session_id: str,
        intent: Optional[VoiceIntent],
    ) -> bool:
        """
        Set or clear the pending intent awaiting confirmation.

        Args:
            session_id: The session ID
            intent: The intent to set, or None to clear

        Returns:
            True if set, False if session not found
        """
        session = await self.get_session(session_id)
        if session:
            session.pending_intent = intent
            if intent:
                session.state = VoiceSessionState.AWAITING_CONFIRMATION
            else:
                session.state = VoiceSessionState.IDLE
            return True
        return False

    async def get_pending_intent(self, session_id: str) -> Optional[VoiceIntent]:
        """
        Get the pending intent for a session.

        Args:
            session_id: The session ID

        Returns:
            The pending intent if any, None otherwise
        """
        session = await self.get_session(session_id, touch=False)
        return session.pending_intent if session else None

    async def set_last_action_result(
        self,
        session_id: str,
        result: dict[str, Any],
    ) -> bool:
        """
        Store the result of the last executed action.

        Args:
            session_id: The session ID
            result: Action result to store

        Returns:
            True if stored, False if session not found
        """
        session = await self.get_session(session_id)
        if session:
            session.last_action_result = result
            return True
        return False

    def get_session_count(self, user_id: Optional[int] = None) -> int:
        """
        Get the number of active sessions.

        Args:
            user_id: Optional user ID to count sessions for

        Returns:
            Number of active sessions
        """
        if user_id is not None:
            return len(self._user_sessions.get(user_id, set()))
        return len(self._sessions)


# Singleton instance
_session_manager_instance: Optional[VoiceSessionManager] = None


def get_voice_session_manager() -> VoiceSessionManager:
    """Get the singleton voice session manager instance."""
    global _session_manager_instance
    if _session_manager_instance is None:
        _session_manager_instance = VoiceSessionManager()
    return _session_manager_instance


#
# End of VoiceAssistant/session.py
#######################################################################################################################
