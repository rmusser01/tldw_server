"""Pinned Smart Folder inference, separate from ingestion, generic Jobs and fallback chains."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

import httpx

from ...api.v1.schemas.smart_folders import (
    EmbeddingField,
    FolderDraft,
    FolderProvider,
    Grant,
    GrantRequest,
    ScanRequest,
)
from ..config import settings
from ..DB_Management.folder_grants import GrantStore
from ..DB_Management.smart_folders import CandidateChanged, FolderConflict, ScanStore, get_folder, resolve_scope
from ..DB_Management.watchlist_reader_schema import folder_reader_ready
from ..DB_Management.watchlist_reader_state import ReaderState
from ..Embeddings import simplified_config
from ..Embeddings.embedding_policy import enforce_embedding_policy
from ..Embeddings.orchestrator import EmbeddingExecutor, EmbeddingExecutorOutput
from ..Embeddings.provider_resolution import resolve_provider_model
from ..Embeddings.request_types import EmbeddingPolicyError, EmbeddingRequestContext
from ..exceptions import EgressPolicyError
from ..http_client import _avalidate_egress_or_raise, create_async_client
from . import folder_access
from .filters import _parse_iso
from .folder_access import rollout_enabled
from .folder_scan import scan_definition

if TYPE_CHECKING:
    from ..DB_Management.Watchlists_DB import WatchlistsDatabase
    from .folder_jobs import ScanClaim

MAX_BATCH = 32
HTTP_DEADLINE_SECONDS = 30
_UNAVAILABLE = "folder_provider_unavailable"
_REQUIRED = "folder_permission_required"


@dataclass(frozen=True)
class EmbedEntry:
    """A candidate as it appeared in a particular period of eligibility."""

    uid: UUID
    period: int
    content_version: int
    exception_seq: int = 0


@dataclass(frozen=True)
class EmbedRequest:
    """Reference only. Topic indexes follow Rule.predicates() filtered to semantic leaves."""

    scan_uid: UUID
    revision: int | None
    scope_version: int | None
    grant_uid: UUID | None
    entries: tuple[EmbedEntry, ...]
    operation: Literal["match", "similarity"]
    topics: tuple[int, ...]
    reused: tuple[EmbedEntry, ...] = ()

    @classmethod
    def for_scan(
        cls,
        scan: ScanRequest,
        entries: Sequence[EmbedEntry],
        *,
        operation: Literal["match", "similarity"] = "match",
        topics: Sequence[int] = (),
        reused: Sequence[EmbedEntry] = (),
    ) -> EmbedRequest:
        """Keep the private draft and text out of the request and the Jobs envelope."""
        return cls(
            scan.scan_uid,
            scan.revision,
            scan.scope_version,
            scan.grant_uid,
            tuple(entries),
            operation,
            tuple(topics),
            tuple(reused),
        )


@dataclass(frozen=True)
class _Target:
    """The public identity and its private, server-only connection parameters."""

    choice: FolderProvider
    key: str | None = field(repr=False)
    directory: Path | None = field(repr=False)
    owner: str


@dataclass(frozen=True)
class _Approval:
    """Historical consent is measured when the user opts in, independently of folder membership."""

    grant: GrantRequest
    issued_seq: int

    def permits(self, arrival: int, created: datetime | None) -> bool:
        """An arrival after the original save may already predate this grant."""
        if arrival > self.issued_seq:
            return self.grant.allow_future is True
        history = self.grant.draft.history
        return history.includes(arrival, created, self.issued_seq) if created else history.mode == "all"


def _target(owner: str, item: simplified_config.ProviderConfig, model: str) -> _Target | None:
    """Classify by actual transport. Only a locally installed Transformers model is exempt."""
    name = item.name.lower()
    provider = "local_api" if name == "local" else name
    if provider not in {"local_api", "openai", "huggingface"} or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", model):
        return None
    intent = resolve_provider_model(model, provider, settings_config=None, require_model=True)
    enforce_embedding_policy(
        intent,
        EmbeddingRequestContext(owner, model, provider, None, None),
        allowed_providers=settings.get("ALLOWED_EMBEDDING_PROVIDERS") or None,
        allowed_models=settings.get("ALLOWED_EMBEDDING_MODELS") or None,
        implemented_providers=[provider],
        enforce_policy=True,
        allow_fallback_with_header=False,
        settings_fallback_chain=None,
        settings_fallback_model_map=None,
    )
    directory = None
    endpoint = item.api_url
    if provider == "huggingface" and not endpoint:
        root = (settings.get("EMBEDDING_CONFIG") or {}).get("model_dir")
        if not root:
            return None
        directory = (Path(root) / model).resolve()
        if (
            not directory.is_relative_to(Path(root).resolve())
            or not (directory / "model.safetensors").is_file()
            or not (directory / "config.json").is_file()
            or not (directory / "tokenizer.json").is_file()
        ):
            return None
        identity = (
            str(directory)
            + ":"
            + ":".join(
                str((directory / file).stat().st_mtime_ns)
                for file in ("config.json", "tokenizer.json", "model.safetensors")
            )
        )
    else:
        if provider == "openai" and not endpoint and item.api_key:
            from ..LLM_Calls.adapter_utils import _resolve_openai_api_base

            endpoint = _resolve_openai_api_base({}).rstrip("/") + "/embeddings"
        if not endpoint or provider == "huggingface":
            return None
        url = httpx.URL(endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
            # Undisclosed custom path components can contain provider credentials.
            or not re.fullmatch(r"/(?:v[0-9]+/)?embeddings/?", url.path)
        ):
            return None
        endpoint = identity = str(url)
    fingerprint = hashlib.sha256(f"{name}:{model}:{identity}".encode()).hexdigest()
    choice = FolderProvider(id=fingerprint, provider=name, model=model, endpoint=endpoint, local=directory is not None)
    return _Target(choice, item.api_key, directory, owner)


def _providers(owner: str) -> list[_Target]:
    """Apply current server allowlists to enabled registry entries. Never guess defaults."""
    if not rollout_enabled(owner):
        raise FolderConflict(_REQUIRED)
    config = simplified_config.get_config()
    targets = []
    for item in config.get_enabled_providers():
        models = item.models or ([config.default_model] if item.name == config.default_provider else [])
        for model in models:
            try:
                target = _target(owner, item, model)
            except (EmbeddingPolicyError, OSError, httpx.InvalidURL, ValueError):
                continue
            if target:
                targets.append(target)
    return sorted(targets, key=lambda target: not target.choice.local)


def _resolve(owner: str, provider_id: str | None) -> _Target:
    """Without explicit consent, the only possible transport is the offline encoder."""
    for target in _providers(owner):
        if (provider_id is None and target.choice.local) or target.choice.id == provider_id:
            return target
    raise FolderConflict(_REQUIRED if provider_id else _UNAVAILABLE)


class FolderPermissions:
    """Discovery and explicit approval never run an embedding."""

    def __init__(self, db: WatchlistsDatabase) -> None:
        self.db = db

    def providers(self) -> list[FolderProvider]:
        """Return safe disclosures in local-first order."""
        return [target.choice for target in _providers(self.db.user_id)]

    def require(self, conn: Any, uid: UUID) -> GrantStore:
        """Check the destination again before accepting a preview or a save."""
        grants = GrantStore(self.db, conn)
        _, grant, provider = grants.read(uid)
        if _resolve(self.db.user_id, grant.provider_id).choice != provider:
            raise FolderConflict(_REQUIRED)
        return grants

    def issue(self, request: GrantRequest) -> Grant:
        """Accept only a choice that is still available exactly as shown."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            if not folder_reader_ready(self.db, connection=conn):
                raise FolderConflict("reader_not_ready")
            choice = _resolve(self.db.user_id, request.provider_id).choice
            if choice.local:
                raise ValueError("local_provider_needs_no_grant")
            return GrantStore(self.db, conn).issue(request, choice)

    def revoke(self, uid: UUID) -> None:
        """Invalidate the current permission even if its destination disappeared."""
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            GrantStore(self.db, conn).revoke(uid)


@lru_cache(maxsize=1)
def _load_local(owner: str, directory: Path, revision: str) -> tuple[Any, Any]:
    """Reuse offline model weights and tokenizer only within the same owner's cache key."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, revision=revision, local_files_only=True, trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        directory, revision=revision, local_files_only=True, trust_remote_code=False, use_safetensors=True
    )
    return tokenizer, model.eval()


def _encode(owner: str, directory: Path, revision: str, texts: list[str]) -> list[list[float]]:
    """Compute a masked mean of token embeddings using installed CPU assets."""
    import torch

    tokenizer, encoder = _load_local(owner, directory, revision)
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=min(512, encoder.config.max_position_embeddings),
        return_tensors="pt",
    )
    with torch.inference_mode():
        states = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        vectors: list[list[float]] = ((states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).tolist()
        return vectors


class _PinnedExecutor:
    """One EmbeddingExecutor call has exactly one transport, one model and no retries."""

    def __init__(self, target: _Target, before_send: Callable[[], Awaitable[None]]) -> None:
        self.target = target
        self.before_send = before_send

    async def create(self, texts: list[str], *, provider: str, model: str, dimensions: int | None) -> list[list[float]]:
        """Reject redirects, substitutions and inconsistent response indexing."""
        choice = self.target.choice
        if (provider, model) != (choice.provider, choice.model) or dimensions is not None:
            raise FolderConflict(_UNAVAILABLE)
        if self.target.directory:
            return await asyncio.to_thread(_encode, self.target.owner, self.target.directory, choice.id, texts)

        async def guard(request: httpx.Request) -> None:
            """Run after request construction, immediately before the transport receives text."""
            if str(request.url) != choice.endpoint:
                raise FolderConflict(_REQUIRED)
            await _avalidate_egress_or_raise(choice.endpoint)
            await self.before_send()

        headers = {"Authorization": f"Bearer {self.target.key}"} if self.target.key else {}
        async with create_async_client(trust_env=False, timeout=30) as client:
            client.event_hooks["request"].append(guard)
            response = await client.post(
                choice.endpoint, headers=headers, json={"model": model, "input": texts}, follow_redirects=False
            )
            response.raise_for_status()
            body = response.json()
        if body.get("model", model) != model:
            raise FolderConflict(_UNAVAILABLE)
        data = sorted(body["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise FolderConflict(_UNAVAILABLE)
        return [item["embedding"] for item in data]


class FolderEmbeddings:
    """Apply one owner, scope and grant fence at both ends of every inference attempt."""

    def __init__(
        self,
        db: WatchlistsDatabase,
        scan: ScanRequest,
        claim: ScanClaim | None = None,
        *,
        active_owner: folder_access.OwnerCheck | None = None,
    ) -> None:
        self.db = db
        self.scan = scan
        self.claim = claim
        self.active_owner = claim.active_owner if claim else active_owner
        self.model_key: str | None = None
        self.fields: tuple[EmbeddingField, ...] = ("title", "summary", "content")
        self.max_characters = FolderProvider.model_fields["max_characters"].default

    def article_text(self, row: dict[str, Any]) -> str:
        """Apply the same approved field order and character limit to eligibility and dispatch."""
        return "\n".join(row[key] for key in self.fields if row[key])[: self.max_characters]

    def _authorize(self, conn: Any, definition: FolderDraft) -> tuple[_Target, _Approval | None, int]:
        """Never let a preview permission process arrivals or migrate to saved work."""
        scan = self.scan
        if not scan.grant_uid:
            if not scan.draft and scan.mode != "preview":
                if scan.folder_uid is None or scan.revision is None:
                    raise FolderConflict(_REQUIRED)
                if GrantStore(self.db, conn).current(scan.folder_uid, scan.revision):
                    raise FolderConflict(_REQUIRED)
            return _resolve(self.db.user_id, None), None, 0
        row, grant, provider = GrantStore(self.db, conn).read(scan.grant_uid)
        if scan.mode in {"sample", "preview"}:
            if grant.purpose != "preview" or row[scan.mode + "_uid"] != str(scan.scan_uid):
                raise FolderConflict(_REQUIRED)
        elif (
            grant.purpose != "ongoing" or row["folder_uid"] != str(scan.folder_uid) or row["revision"] != scan.revision
        ):
            raise FolderConflict(_REQUIRED)
        if (
            grant.draft.uid not in (None, definition.uid)
            or grant.draft.scope != definition.scope
            or grant.draft.history != definition.history
            or grant.draft.rule != definition.rule
            or grant.draft.grouping != definition.grouping
            or grant.draft.similarity_threshold != definition.similarity_threshold
        ):
            raise FolderConflict(_REQUIRED)
        target = _resolve(self.db.user_id, grant.provider_id)
        if provider != target.choice or provider.local:
            raise FolderConflict(_REQUIRED)
        return target, _Approval(grant, row["issued_seq"]), row["generation"]

    def check_access(self, conn: Any) -> None:
        """Require a live lease for every background attempt and a ready, enabled owner."""
        if not rollout_enabled(self.db.user_id) or not folder_reader_ready(self.db, connection=conn):
            raise FolderConflict(_REQUIRED)
        if self.claim:
            if self.claim.jobs.db is not self.db or self.claim.request != self.scan:
                raise FolderConflict(_REQUIRED)
            self.claim.check(conn)
        elif self.scan.mode != "sample" or not self.scan.draft:
            raise FolderConflict(_REQUIRED)

    def _model_prefix(self, target: _Target) -> str:
        """Lock the transport, model revision and exact text preprocessing before inference."""
        # The remote API authenticates an alias, not an immutable weights
        # revision. Its vectors may only be compared within this scan.
        scope = "local" if target.choice.local else f"scan:{self.scan.scan_uid}"
        self.max_characters = target.choice.max_characters
        prefix = f"v1:{scope}:{target.choice.id}:{target.choice.max_characters}:{','.join(self.fields)}:"
        if self.model_key and not self.model_key.startswith(prefix):
            raise FolderConflict("stale_embedding_inputs")
        return prefix

    def verify(self, conn: Any) -> None:
        """Fence staged work under the reader lock before a page or publication commits."""
        self.check_access(conn)
        definition = scan_definition(self.db, self.scan, connection=conn)
        target, approval, _ = self._authorize(conn, definition)
        self.fields = approval.grant.fields if approval else ("title", "summary", "content")
        self._model_prefix(target)

    def _prepare(
        self, request: EmbedRequest, *, resolve_text: bool, transport: UUID | None = None
    ) -> tuple[_Target, int, list[str]]:
        """Resolve only live entry versions, after permission and history checks under the owner lock."""
        scan = self.scan
        with self.db.transaction() as conn:
            ReaderState(self.db, conn).lock()
            grants = GrantStore(self.db, conn)
            # A stalled slot check must precede the last permission and lease
            # checks. Never await another database call after this preparation.
            if transport and not grants.owns_transport(transport, HTTP_DEADLINE_SECONDS):
                raise FolderConflict(_UNAVAILABLE)
            self.check_access(conn)
            uid = scan.draft.uid if scan.draft else scan.folder_uid
            folder = get_folder(self.db, uid, connection=conn) if uid else None
            definition = scan.draft or folder
            if definition is None:
                raise FolderConflict("stale_folder_scan")
            topics = definition.rule.topics
            if (
                (request.operation == "match" and not topics)
                or (request.operation == "similarity" and definition.grouping != "similar")
                or any(index < 0 or index >= len(topics) for index in request.topics)
            ):
                raise FolderConflict("invalid_embedding_request")
            if folder and (scan.revision, scan.scope_version) != (folder.rule_revision, folder.scope_version):
                raise FolderConflict("stale_folder_scan")
            if not self.claim and folder:
                from ..DB_Management.smart_folder_jobs import ScanOperations

                ScanOperations(self.db, conn).verify(scan)
            target, approval, generation = self._authorize(conn, definition)
            self.fields = approval.grant.fields if approval else ("title", "summary", "content")
            self._model_prefix(target)
            sources = None
            if scan.draft:
                sources = resolve_scope(self.db, definition.scope, connection=conn, require_owned=True)
                store = ScanStore(self.db, conn, scan.scan_uid)
                if store.load():
                    store.verify_draft_scope(definition.scope)
            # A later topic may reuse every article vector in its batch. Those
            # occurrences still need a fresh check before disclosing that topic.
            refs = request.entries + request.reused
            entries = grants.entries(tuple(ref.uid for ref in refs), uid)
            for ref in refs:
                entry = entries[ref.uid]
                source = UUID(entry["source_uid"])
                period = entry["period"] or 0
                in_scope = source in sources if sources is not None else bool(period)
                instant = _parse_iso(entry["created_at"])
                cutoff = folder.cutoff_seq if folder else (scan.cutoff_seq or entry["arrival_seq"])
                included = (
                    definition.history.includes(entry["arrival_seq"], instant, cutoff)
                    if instant
                    else definition.history.mode == "all"
                )
                if ref.exception_seq != entry["exception_seq"]:
                    raise CandidateChanged("stale_embedding_inputs")
                if (
                    not in_scope
                    or period != ref.period
                    or ref.content_version != entry["content_version"]
                    or not included
                    or (approval and not approval.permits(entry["arrival_seq"], instant))
                    or (scan.entry_uids and ref.uid not in scan.entry_uids)
                ):
                    raise FolderConflict("stale_embedding_inputs")
            texts: list[str] = []
            if resolve_text:
                texts.extend(topics[index].topic for index in request.topics)
                ids = tuple(ref.uid for ref in request.entries)
                originals = grants.entries(ids, uid, text=True)
                for entry_uid in ids:
                    texts.append(self.article_text(originals[entry_uid]))
                if any(not text.strip() for text in texts):
                    raise FolderConflict(_UNAVAILABLE)
            self.check_access(conn)
            return target, generation, texts

    async def embed(self, request: EmbedRequest) -> list[list[float]]:
        """Embed one bounded batch. Return topics first, then articles in reference order."""
        size = len(request.entries) + len(request.topics)
        if (
            not 0 < size <= MAX_BATCH
            or size + len(request.reused) > MAX_BATCH
            or not (request.entries or request.reused)
            or (request.reused and not request.topics)
            or request.operation not in {"match", "similarity"}
            or (request.operation == "similarity" and request.topics)
            or request
            != EmbedRequest.for_scan(
                self.scan, request.entries, operation=request.operation, topics=request.topics, reused=request.reused
            )
        ):
            raise FolderConflict("invalid_embedding_request")

        async def prepare(resolve_text: bool, transport: UUID | None = None) -> tuple[_Target, int, list[str]]:
            """Refresh account status separately from the short content database transaction."""
            check = self.active_owner or folder_access.owner_check(int(self.db.user_id))
            if not await check():
                raise FolderConflict(_REQUIRED)
            return await asyncio.to_thread(self._prepare, request, resolve_text=resolve_text, transport=transport)

        target, generation, texts = await prepare(True)

        async def recheck(transport: UUID | None = None) -> None:
            """Reject a changed destination, generation, lease or article version."""
            current, version, _ = await prepare(False, transport)
            if (current.choice, version) != (target.choice, generation):
                raise FolderConflict(_REQUIRED)

        slot = GrantStore(self.db, None)
        token = uuid4()

        async def before_send() -> None:
            """Reject stale reservations even after a stall between acquisition and the HTTP hook."""
            await recheck(token)

        executor: EmbeddingExecutor = _PinnedExecutor(target, before_send)

        async def execute() -> Any:
            """Keep both worker and interactive transports behind the same owner reservation."""
            return await executor.create(
                texts, provider=target.choice.provider, model=target.choice.model, dimensions=None
            )

        try:
            if target.choice.local:
                output = await execute()
            else:
                # No transaction or owner lock crosses the transport boundary.
                while not await asyncio.to_thread(slot.reserve_transport, token):
                    await asyncio.sleep(0.1)
                    await recheck()
                try:
                    # The executor revalidates the claim and consent again at
                    # the final HTTP send hook, including after any wait.
                    output = await asyncio.wait_for(execute(), timeout=HTTP_DEADLINE_SECONDS)
                finally:
                    await asyncio.to_thread(slot.release_transport, token)
            vectors = output.vectors if isinstance(output, EmbeddingExecutorOutput) else output
            if (
                len(vectors) != size
                or not vectors[0]
                or any(len(v) != len(vectors[0]) or not any(v) or not all(math.isfinite(x) for x in v) for v in vectors)
            ):
                raise FolderConflict(_UNAVAILABLE)
        except FolderConflict:
            raise
        except (
            httpx.HTTPError,
            EgressPolicyError,
            ArithmeticError,
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            AttributeError,
            KeyError,
            IndexError,
            TypeError,
        ):
            raise FolderConflict(_UNAVAILABLE) from None
        await recheck()
        key = self._model_prefix(target) + str(len(vectors[0]))
        if self.model_key and self.model_key != key:
            raise FolderConflict("stale_embedding_inputs")
        self.model_key = key
        return vectors
