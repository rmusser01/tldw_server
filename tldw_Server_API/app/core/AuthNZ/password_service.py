# password_service.py
# Description: Password hashing and validation service using Argon2
#
# Imports
import asyncio
import re
import secrets
import string
import threading
from collections.abc import Callable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime
from typing import Any, Optional, TypeVar
from weakref import WeakValueDictionary

#
# 3rd-party imports
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, VerifyMismatchError
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import WeakPasswordError

#
# Local imports
from tldw_Server_API.app.core.AuthNZ.settings import Settings, get_settings
from tldw_Server_API.app.core.Utils.executor_registry import register_executor

#######################################################################################################################
#
# Password Service Class

# At the default Argon2 memory cost, two simultaneous hashes use about 64 MiB.
# A separate pool bounds actual CPU work across loops and leaves the I/O pool available.
_PASSWORD_PARALLELISM = 2
_PASSWORD_POOL_NAME = "auth_password"


class _PasswordWorkerPool(Executor):
    """Lazily constructed, registry-tracked thread pool for bounded Argon2 work."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(
                    max_workers=_PASSWORD_PARALLELISM,
                    thread_name_prefix="auth-password",
                )
                register_executor(_PASSWORD_POOL_NAME, self)
            return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


_password_workers = _PasswordWorkerPool()
_password_slots: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakValueDictionary()
_Result = TypeVar("_Result")


async def run_password_work(operation: Callable[..., _Result], *args: str) -> _Result:
    """Run one synchronous hash or verification without passing a connection to a worker."""
    loop = asyncio.get_running_loop()
    # Apply backpressure before submission. A cancelled waiter never submits its password.
    slots = _password_slots.get(loop)
    if slots is None:
        slots = asyncio.Semaphore(_PASSWORD_PARALLELISM)
        _password_slots[loop] = slots
    await slots.acquire()
    try:
        work = loop.run_in_executor(_password_workers, copy_context().run, operation, *args)
    except BaseException:
        slots.release()
        raise

    def finished(result: asyncio.Future) -> None:
        slots.release()
        if not result.cancelled():
            result.exception()  # Observe failures even after the request was cancelled.

    # Cancelling an await cannot stop a hash already executing in native code.
    work.add_done_callback(finished)
    return await asyncio.shield(work)


class PasswordService:
    """Service for password hashing, validation, and strength checking using Argon2"""

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize password service with Argon2 hasher"""
        self.settings = settings or get_settings()

        # Initialize Argon2 hasher with configured parameters
        self.hasher = PasswordHasher(
            time_cost=self.settings.ARGON2_TIME_COST,
            memory_cost=self.settings.ARGON2_MEMORY_COST,
            parallelism=self.settings.ARGON2_PARALLELISM,
            hash_len=32,
            salt_len=16
        )

        # Password requirements
        self.min_length = self.settings.PASSWORD_MIN_LENGTH

        # Common weak passwords to check against (based on NCSC/HaveIBeenPwned data)
        # This list includes the most commonly breached passwords
        self.common_passwords = {
            # Top breached passwords
            "password", "123456", "123456789", "12345678", "12345",
            "1234567", "1234567890", "qwerty", "abc123", "password1",
            "password123", "111111", "123123", "admin", "letmein",
            "welcome", "monkey", "dragon", "master", "qwertyuiop",
            "login", "passw0rd", "hello", "iloveyou", "trustno1",
            "sunshine", "princess", "football", "baseball", "shadow",
            "michael", "ashley", "654321", "superman", "qazwsx",
            "000000", "access", "batman", "bailey", "1q2w3e4r",
            "696969", "loveme", "mustang", "password2", "password12",
            # Keyboard patterns
            "qwerty123", "1qaz2wsx", "zxcvbnm", "asdfghjkl", "1q2w3e",
            "qwe123", "asd123", "zxc123", "!qaz2wsx", "1qazxsw2",
            "qweasdzxc", "asdfgh", "zxcvbn", "1234qwer", "qwer1234",
            # Year-based
            "2020", "2021", "2022", "2023", "2024", "2025",
            "pass2020", "pass2021", "pass2022", "pass2023", "pass2024",
            # Common word + number patterns
            "welcome1", "welcome123", "admin123", "admin1", "admin1234",
            "root", "toor", "pass", "pass123", "password1234",
            "test", "test123", "guest", "guest123", "changeme",
            "temp", "temp123", "default", "secret", "secret123",
            # Application-specific weak passwords
            "tldw", "tldw123", "tldwserver", "server", "server123",
            "apikey", "api123", "media", "media123", "video", "video123",
            # Additional common passwords from breach lists
            "jennifer", "hunter", "thomas", "charlie", "andrew",
            "joshua", "jessica", "amanda", "daniel", "matthew",
            "whatever", "freedom", "starwars", "jordan23", "cheese",
            "pepper", "guitar", "yankees", "ranger", "killer",
            "mercedes", "harley", "maverick", "ginger", "corvette",
            "computer", "internet", "database", "network",
        }

        logger.debug(
            f"PasswordService initialized with Argon2 (time_cost={self.settings.ARGON2_TIME_COST}, "
            f"memory_cost={self.settings.ARGON2_MEMORY_COST}KB, parallelism={self.settings.ARGON2_PARALLELISM})"
        )

    def hash_password(self, password: str) -> str:
        """
        Hash a password using Argon2id

        Args:
            password: Plain text password to hash

        Returns:
            Argon2 hash string

        Raises:
            WeakPasswordError: If password doesn't meet requirements
        """
        # Validate password strength first
        self.validate_password_strength(password)

        try:
            # Hash the password
            password_hash = self.hasher.hash(password)
            logger.debug("Password hashed successfully")
            return password_hash

        except Exception as e:
            logger.error(f"Failed to hash password: {e}")
            raise

    def verify_password(self, password: str, password_hash: str) -> tuple[bool, bool]:
        """
        Verify a password against its hash

        Args:
            password: Plain text password to verify
            password_hash: Argon2 hash to verify against

        Returns:
            Tuple of (is_valid, needs_rehash)
            - is_valid: True if password matches
            - needs_rehash: True if hash parameters have changed
        """
        try:
            # Verify the password
            self.hasher.verify(password_hash, password)

            # Check if rehashing is needed (parameters changed)
            needs_rehash = self.hasher.check_needs_rehash(password_hash)

            if needs_rehash:
                logger.info("Password hash needs rehashing due to parameter changes")

            return True, needs_rehash

        except VerifyMismatchError:
            # Password doesn't match
            logger.debug("Password verification failed - mismatch")
            return False, False

        except VerificationError as e:
            # Hash is malformed or corrupted
            logger.error(f"Password verification error - invalid hash: {e}")
            return False, False

        except Exception as e:
            # Unexpected error
            logger.error(f"Unexpected error during password verification: {e}")
            return False, False

    def validate_password_strength(self, password: str, username: Optional[str] = None) -> None:
        """
        Validate password meets security requirements

        Args:
            password: Password to validate
            username: Username to check password doesn't contain

        Raises:
            WeakPasswordError: If password doesn't meet requirements
        """
        errors = []

        # Check minimum length
        if len(password) < self.min_length:
            errors.append(f"Password must be at least {self.min_length} characters long")

        # Check for at least one uppercase letter
        if not re.search(r'[A-Z]', password):
            errors.append("Password must contain at least one uppercase letter")

        # Check for at least one lowercase letter
        if not re.search(r'[a-z]', password):
            errors.append("Password must contain at least one lowercase letter")

        # Check for at least one digit
        if not re.search(r'\d', password):
            errors.append("Password must contain at least one number")

        # Check for at least one special character
        # Expanded set includes: ! @ # $ % ^ & * ( ) - _ = + [ ] { } | ; : ' " , . < > / ? ~ `
        if not re.search(r'[!@#$%^&*()\-_=+\[\]{}|;:\'",.<>/?~`\\]', password):
            errors.append("Password must contain at least one special character")

        # Check against common passwords
        if password.lower() in self.common_passwords:
            errors.append("Password is too common, please choose a more unique password")

        # Check password doesn't contain username
        if username and username.lower() in password.lower():
            errors.append("Password must not contain your username")

        # Check for sequential or repeated characters
        if self._has_sequential_chars(password) or self._has_repeated_chars(password):
            errors.append("Password must not contain sequential or repeated characters")

        # If there are any errors, raise exception
        if errors:
            raise WeakPasswordError("; ".join(errors), public_requirements=tuple(errors))

    def _has_sequential_chars(self, password: str, max_sequence: int = 3) -> bool:
        """Check if password has sequential characters (e.g., 'abc', '123')"""

        for i in range(len(password) - max_sequence + 1):
            substring = password[i:i + max_sequence]

            # Check if all characters are digits or all are letters
            all_digits = all(c.isdigit() for c in substring)
            all_letters = all(c.isalpha() for c in substring)

            if all_digits or all_letters:
                # Check ascending sequence (e.g., "abc", "123")
                if all(ord(substring[j+1]) - ord(substring[j]) == 1 for j in range(len(substring) - 1)):
                    return True

                # Check descending sequence (e.g., "cba", "321")
                if all(ord(substring[j]) - ord(substring[j+1]) == 1 for j in range(len(substring) - 1)):
                    return True

        return False

    def _has_repeated_chars(self, password: str, max_repeat: int = 3) -> bool:
        """Check if password has repeated characters (e.g., 'aaa', '111')"""
        return any(len(set(password[i:i + max_repeat])) == 1 for i in range(len(password) - max_repeat + 1))

    def generate_secure_password(
        self,
        length: int = 16,
        username: Optional[str] = None,
    ) -> str:
        """
        Generate a cryptographically secure password accepted by the active policy.

        Args:
            length: Requested password length.
            username: Optional username to exclude from the generated password.

        Returns:
            A secure random password accepted by ``validate_password_strength``.

        Raises:
            RuntimeError: If no valid password can be generated within the retry bound.
        """
        length = max(length, 12, self.min_length)

        # Character sets to use
        lowercase = string.ascii_lowercase
        uppercase = string.ascii_uppercase
        digits = string.digits
        special = "!@#$%^&*()_+-=[]{}|;:,.<>?"

        all_chars = lowercase + uppercase + digits + special
        for _ in range(32):
            # Ensure at least one character from each set.
            password = [
                secrets.choice(lowercase),
                secrets.choice(uppercase),
                secrets.choice(digits),
                secrets.choice(special),
            ]
            password.extend(secrets.choice(all_chars) for _ in range(length - 4))
            secrets.SystemRandom().shuffle(password)
            candidate = "".join(password)

            try:
                self.validate_password_strength(candidate, username)
            except WeakPasswordError:
                continue
            return candidate

        raise RuntimeError(
            "Unable to generate a password that satisfies the configured policy"
        )

    def generate_registration_code(self, length: int = 24) -> str:
        """
        Generate a secure registration code

        Args:
            length: Length of code to generate

        Returns:
            Secure random code string (alphanumeric)
        """
        alphabet = string.ascii_letters + string.digits
        return ''.join(secrets.choice(alphabet) for _ in range(length))

    @staticmethod
    def _resolve_postgres_backend(
        db_connection: Any,
        *,
        is_postgres: Optional[bool] = None,
    ) -> bool:
        """Resolve backend mode from explicit caller input or known connection hints."""
        if is_postgres is not None:
            return bool(is_postgres)

        sqlite_hint = getattr(db_connection, "_is_sqlite", None)
        if isinstance(sqlite_hint, bool):
            return not sqlite_hint

        # SQLite shims in AuthNZ DatabasePool expose underlying connection as `_c`.
        if getattr(db_connection, "_c", None) is not None:
            return False

        module_name = getattr(type(db_connection), "__module__", "")
        if isinstance(module_name, str) and module_name.startswith("asyncpg"):
            return True

        # Last-resort interface hint for legacy tests/callers.
        return callable(getattr(db_connection, "fetch", None))

    async def check_password_history(
        self,
        user_id: int,
        new_password: str,
        db_connection,
        *,
        is_postgres: Optional[bool] = None,
    ) -> bool:
        """
        Check if password was recently used by the user

        Args:
            user_id: User ID to check history for
            new_password: New password to check
            db_connection: Database connection

        Returns:
            True if password is acceptable (not in history), False otherwise
        """
        try:
            # Get recent password hashes
            history_count = self.settings.PASSWORD_HISTORY_RETENTION_COUNT
            postgres_backend = self._resolve_postgres_backend(
                db_connection,
                is_postgres=is_postgres,
            )
            if postgres_backend:
                # PostgreSQL
                rows = await db_connection.fetch(
                    """
                    SELECT password_hash FROM password_history
                    WHERE user_id = $1
                    ORDER BY created_at DESC, id DESC
                    LIMIT $2
                    """,
                    user_id, history_count
                )
                password_hashes = [row['password_hash'] for row in rows]
            else:
                # SQLite
                cursor = await db_connection.execute(
                    """
                    SELECT password_hash FROM password_history
                    WHERE user_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (user_id, history_count)
                )
                rows = await cursor.fetchall()
                password_hashes = [row["password_hash"] if hasattr(row, "keys") else row[0] for row in rows]

            # Check if new password matches any in history
            # SECURITY: Use constant-time loop to prevent timing attacks
            # Always check ALL hashes before returning to avoid leaking information
            # about which position in history matched
            match_found = False
            for old_hash in password_hashes:
                is_match, _ = await run_password_work(self.verify_password, new_password, old_hash)
                if is_match:
                    match_found = True
                    # Don't break early - continue checking all hashes for constant time

            if match_found:
                if self.settings.PII_REDACT_LOGS:
                    logger.warning("Authenticated user attempted to reuse a recent password")
                else:
                    logger.warning(f"User {user_id} attempted to reuse a recent password")
                return False

            return True

        except Exception:
            logger.error("Error checking password history")
            # SECURITY: Fail closed - don't allow potentially reused password when history check fails.
            # This prevents password reuse attacks if the history database becomes unavailable.
            # Users may need to retry if there's a transient DB error.
            return False

    async def add_to_password_history(
        self,
        user_id: int,
        password_hash: str,
        db_connection,
        *,
        is_postgres: Optional[bool] = None,
    ) -> None:
        """
        Add a password hash to user's password history

        Args:
            user_id: User ID
            password_hash: Password hash to add to history
            db_connection: Database connection
            is_postgres: Optional explicit backend mode override
        """
        try:
            postgres_backend = self._resolve_postgres_backend(
                db_connection,
                is_postgres=is_postgres,
            )
            if postgres_backend:
                # PostgreSQL
                await db_connection.execute(
                    """
                    INSERT INTO password_history (user_id, password_hash)
                    VALUES ($1, $2)
                    """,
                    user_id, password_hash
                )

                # Clean up old entries
                await db_connection.execute(
                    """
                    DELETE FROM password_history
                    WHERE user_id = $1 AND id NOT IN (
                        SELECT id FROM password_history
                        WHERE user_id = $1
                        ORDER BY created_at DESC, id DESC
                        LIMIT $2
                    )
                    """,
                    user_id, self.settings.PASSWORD_HISTORY_RETENTION_COUNT
                )
            else:
                # SQLite
                await db_connection.execute(
                    """
                    INSERT INTO password_history (user_id, password_hash)
                    VALUES (?, ?)
                    """,
                    (user_id, password_hash)
                )

                # Clean up old entries
                await db_connection.execute(
                    """
                    DELETE FROM password_history
                    WHERE user_id = ? AND id NOT IN (
                        SELECT id FROM password_history
                        WHERE user_id = ?
                        ORDER BY created_at DESC, id DESC
                        LIMIT ?
                    )
                    """,
                    (user_id, user_id, self.settings.PASSWORD_HISTORY_RETENTION_COUNT)
                )

            if self.settings.PII_REDACT_LOGS:
                logger.debug("Added password to history for authenticated user (details redacted)")
            else:
                logger.debug(f"Added password to history for user {user_id}")

        except Exception:
            logger.error("Error adding to password history")
            raise

    async def set_password(
        self,
        user_id: int,
        new_hash: str,
        db_connection: Any,
        *,
        is_postgres: Optional[bool] = None,
    ) -> None:
        """Store a new password hash and record it in the retained history.

        Runs on the caller's connection, so a transaction around it covers both writes.
        """
        postgres_backend = self._resolve_postgres_backend(db_connection, is_postgres=is_postgres)
        placeholder = ("$1", "$2") if postgres_backend else ("?", "?")
        sql = (
            f"UPDATE users SET password_hash = {placeholder[0]}, password_changed_at = CURRENT_TIMESTAMP,"  # nosec B608
            f" updated_at = CURRENT_TIMESTAMP WHERE id = {placeholder[1]}"
        )
        if postgres_backend:
            await db_connection.execute(sql, new_hash, user_id)
        else:
            await db_connection.execute(sql, (new_hash, user_id))
        await self.add_to_password_history(user_id, new_hash, db_connection, is_postgres=postgres_backend)


#######################################################################################################################
#
# Module Functions for convenience


async def fetch_password_hash(db_connection: Any, user_id: int, *, is_postgres: bool) -> Optional[str]:
    """A user's stored password hash, or None."""
    if is_postgres:
        value = await db_connection.fetchval("SELECT password_hash FROM users WHERE id = $1", user_id)
        return str(value) if value else None
    cursor = await db_connection.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,))
    row = await cursor.fetchone()
    if not row:
        return None
    if isinstance(row, dict):
        value = row.get("password_hash")
    else:
        try:
            value = row[0]
        except (IndexError, KeyError, TypeError):
            value = None
    return str(value) if value else None


async def fetch_email_and_password_hash(
    db_connection: Any, user_id: int, *, is_postgres: bool
) -> tuple[Optional[str], Optional[str]]:
    """A user's ``(email, password_hash)``, or ``(None, None)`` when the row is missing.

    Reads on the caller's connection only.
    """
    if is_postgres:
        row = await db_connection.fetchrow("SELECT email, password_hash FROM users WHERE id = $1", user_id)
    else:
        cursor = await db_connection.execute("SELECT email, password_hash FROM users WHERE id = ?", (user_id,))
        row = await cursor.fetchone()
    if not row:
        return None, None
    if isinstance(row, dict):
        email, password_hash = row.get("email"), row.get("password_hash")
    else:
        try:
            email, password_hash = row[0], row[1]
        except (IndexError, KeyError, TypeError):
            return None, None
    return (str(email) if email else None), (str(password_hash) if password_hash else None)


async def current_password_refusal(
    db_connection: Any, user_id: int, current_password: str | None, *, is_postgres: bool
) -> str | None:
    """Why ``current_password`` does not prove the user is at the keyboard, or None when it does.

    ``"current_password_required"`` for a missing or blank password; ``"current_password_invalid"`` for a wrong
    one and for an account that has no password. Reads on the caller's connection only, so a caller that holds the
    user's row sees the hash a take-back committed before it and blocks one that starts after (TASK-15680).
    """
    if not current_password or not current_password.strip():
        return "current_password_required"
    stored = await fetch_password_hash(db_connection, user_id, is_postgres=is_postgres)
    if not stored or not (await run_password_work(verify_password, current_password, stored))[0]:
        return "current_password_invalid"
    return None


# Global instance with thread-safe initialization
_password_service: Optional[PasswordService] = None
_password_service_lock = threading.Lock()


def get_password_service() -> PasswordService:
    """Get password service singleton instance (thread-safe)"""
    global _password_service
    if _password_service is None:
        with _password_service_lock:
            # Double-check locking pattern to avoid unnecessary lock acquisition
            if _password_service is None:
                _password_service = PasswordService()
    return _password_service


async def replace_password_and_revoke_sessions(
    connection: Any, *, user_id: int, new_password_hash: str, now_utc: datetime,
) -> None:
    """Apply an authorized password reset and sign out all sessions in one caller-owned transaction."""
    from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist
    from tldw_Server_API.app.core.DB_Management.user_profile_writes import replace_password_hash

    await replace_password_hash(
        connection, user_id=user_id, new_password_hash=new_password_hash, now_utc=now_utc,
    )
    await get_token_blacklist().revoke_all_user_tokens(user_id, "Password reset", conn=connection)


def hash_password(password: str) -> str:
    """Convenience function to hash a password"""
    return get_password_service().hash_password(password)


def verify_password(password: str, password_hash: str) -> tuple[bool, bool]:
    """Convenience function to verify a password"""
    return get_password_service().verify_password(password, password_hash)


def generate_secure_password(length: int = 16) -> str:
    """Convenience function to generate a secure password"""
    return get_password_service().generate_secure_password(length)


def generate_registration_code(length: int = 24) -> str:
    """Convenience function to generate a registration code"""
    return get_password_service().generate_registration_code(length)


#
# End of password_service.py
#######################################################################################################################
