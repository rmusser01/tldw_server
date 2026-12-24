"""Public Sync contract. Persistence uses the same wire implementation."""

from ..Utils.sync_wire.errors import (
    PersonalContextStorageEncryptionUnavailableError,
    SyncConflictNotFoundError,
    SyncDatasetNotFoundError,
    SyncHeadConflictError,
    SyncIdempotencyConflictError,
    SyncInvalidDomainError,
    SyncMaterializationBusyError,
    SyncMaterializationContractError,
    SyncMaterializationPredecessorError,
    SyncNoteAlreadyExistsError,
    SyncNotePurgedError,
    SyncStoreConfigurationError,
    SyncStoreError,
    SyncV2Error,
)

__all__ = [
    "PersonalContextStorageEncryptionUnavailableError",
    "SyncConflictNotFoundError",
    "SyncDatasetNotFoundError",
    "SyncHeadConflictError",
    "SyncIdempotencyConflictError",
    "SyncNotePurgedError",
    "SyncInvalidDomainError",
    "SyncMaterializationBusyError",
    "SyncMaterializationContractError",
    "SyncMaterializationPredecessorError",
    "SyncNoteAlreadyExistsError",
    "SyncStoreConfigurationError",
    "SyncStoreError",
    "SyncV2Error",
]
