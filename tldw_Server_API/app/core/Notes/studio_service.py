"""Service helpers for Notes Studio derive/fetch/regenerate/diagram flows."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendConnectionWrapper,
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.Notes.organization_capture import (
    active_coordinator,
    capture_note_upsert,
    capture_plan,
    stable_note_id,
)
from tldw_Server_API.app.core.Notes.studio_markdown import (
    NOTE_STUDIO_RENDER_VERSION,
    build_derived_studio_payload,
    render_studio_markdown,
    stable_content_hash,
    studio_payload_from_markdown,
)

NoteStudioAdapter = Callable[[dict[str, Any], dict[str, Any]], Awaitable[dict[str, Any]]]

_LOCAL_STUDIO_PROVIDER = "tldw"
_LOCAL_DERIVE_MODEL = "notes-studio-deterministic-v1"
_LOCAL_DIAGRAM_MODEL = "diagram-deterministic-v1"


async def _run_notes_studio_generate_adapter(request: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    from tldw_Server_API.app.core.Workflows.adapters.content import run_notes_studio_generate_adapter

    return await run_notes_studio_generate_adapter(request, context)


async def _run_diagram_generate_adapter(request: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    from tldw_Server_API.app.core.Workflows.adapters.content import run_diagram_generate_adapter

    return await run_diagram_generate_adapter(request, context)


@dataclass(slots=True)
class NotesStudioService:
    """Focused orchestration for Notes Studio state and sidecar persistence."""

    db: CharactersRAGDB
    user_id: int | str
    generation_adapter: NoteStudioAdapter = _run_notes_studio_generate_adapter
    diagram_adapter: NoteStudioAdapter = _run_diagram_generate_adapter

    @staticmethod
    def _derive_execution_identity(
        generated: dict[str, Any],
        *,
        provider: str | None,
        model: str | None,
    ) -> tuple[str, str]:
        """Resolve the provider and model that executed Studio derivation.

        Args:
            generated: Adapter response containing its execution source.
            provider: Requested LLM provider, when an LLM executed the request.
            model: Requested LLM model, when an LLM executed the request.

        Returns:
            The executed ``(provider, model)`` identity, using deterministic
            local identifiers for non-LLM derivation.

        Raises:
            InputError: If an LLM result lacks provider or model identity.
        """
        if generated.get("source") == "llm":
            if not provider or not model:
                raise InputError("Notes Studio LLM execution identity is incomplete.")  # noqa: TRY003
            return str(provider), str(model)
        return _LOCAL_STUDIO_PROVIDER, _LOCAL_DERIVE_MODEL

    @staticmethod
    def _diagram_execution_identity(
        generated: dict[str, Any],
    ) -> tuple[str, str]:
        """Resolve and validate the provider and model for diagram generation.

        Args:
            generated: Diagram adapter response containing execution metadata.

        Returns:
            The executed ``(provider, model)`` identity, using deterministic
            local identifiers only when the adapter omits an execution source.

        Raises:
            InputError: If the execution source is invalid or a reported
                execution lacks provider or model identity.
        """
        source = generated.get("source")
        if source is None:
            return _LOCAL_STUDIO_PROVIDER, _LOCAL_DIAGRAM_MODEL
        if source not in {"llm", "deterministic_fallback"}:
            raise InputError("Notes Studio diagram execution source is invalid.")  # noqa: TRY003
        executed_provider = generated.get("provider")
        executed_model = generated.get("model")
        if not executed_provider or not executed_model:
            raise InputError("Notes Studio diagram execution identity is incomplete.")  # noqa: TRY003
        return str(executed_provider), str(executed_model)

    async def derive_from_excerpt(
        self,
        *,
        source_note_id: str,
        excerpt_text: str,
        template_type: str,
        handwriting_mode: str,
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        coordinator = active_coordinator(self.db, user_id=self.user_id)
        request_fields = {
            "source_note_id": source_note_id,
            "excerpt_text": str(excerpt_text or "").strip(),
            "template_type": template_type,
            "handwriting_mode": handwriting_mode,
            "provider": provider,
            "model": model,
        }
        request_fingerprint = (
            coordinator.request_fingerprint("notes-studio.derive", request_fields)
            if coordinator is not None
            else None
        )
        capture_key = request_fingerprint
        if coordinator is not None and capture_key is not None:
            replay = coordinator.replay_request_plan(
                source="notes-studio",
                idempotency_key=capture_key,
                request_fingerprint=capture_key,
                result_domain="notes.note",
            )
            if replay is not None:
                replayed_note = capture_plan(
                    coordinator,
                    replay,
                    source="notes-studio",
                    key=capture_key,
                )
                if not isinstance(replayed_note, dict):
                    raise ConflictError("Replayed Notes Studio mutation did not return a note")
                replayed_note_id = str(replayed_note["id"])
                studio_document = self.db.get_note_studio_document(replayed_note_id)
                if studio_document is not None:
                    return self._build_state(
                        note_id=replayed_note_id,
                        studio_document=studio_document,
                    )
                replayed_markdown = str(replayed_note.get("content") or "")
                replayed_payload = studio_payload_from_markdown(
                    replayed_markdown,
                    template_type=template_type,
                    handwriting_mode=handwriting_mode,
                    render_version=NOTE_STUDIO_RENDER_VERSION,
                    fallback_title=str(replayed_note.get("title") or "Untitled Study Notes"),
                    source_note_id=source_note_id,
                    preserve_existing_sections_when_empty=False,
                )
                repaired_studio_document = self._ensure_studio_document(
                    note_id=replayed_note_id,
                    payload_json=replayed_payload,
                    template_type=template_type,
                    handwriting_mode=handwriting_mode,
                    source_note_id=source_note_id,
                    excerpt_snapshot=request_fields["excerpt_text"],
                    excerpt_hash=stable_content_hash(str(request_fields["excerpt_text"])),
                    diagram_manifest_json=None,
                    companion_content_hash=stable_content_hash(replayed_markdown),
                    render_version=NOTE_STUDIO_RENDER_VERSION,
                    provenance_kind="derive",
                    provenance_provider=_LOCAL_STUDIO_PROVIDER,
                    provenance_model=_LOCAL_DERIVE_MODEL,
                )
                return self._build_state(
                    note_id=replayed_note_id,
                    studio_document=repaired_studio_document,
                )

        source_note = self._require_note(source_note_id)
        excerpt_snapshot = self._validate_excerpt(source_note=source_note, excerpt_text=excerpt_text)
        derived_title = self._build_derived_title(source_note.get("title"))

        generated = await self.generation_adapter(
            {
                "source_note_id": str(source_note["id"]),
                "source_title": source_note.get("title"),
                "derived_title": derived_title,
                "excerpt_text": excerpt_snapshot,
                "template_type": template_type,
                "handwriting_mode": handwriting_mode,
                "provider": provider,
                "model": model,
            },
            {"source_note": source_note},
        )
        payload = generated.get("payload")
        if not isinstance(payload, dict) or not payload:
            raise InputError("Notes Studio generation failed to return a canonical payload.")  # noqa: TRY003
        try:
            payload = build_derived_studio_payload(
                payload,
                template_type=template_type,
                handwriting_mode=handwriting_mode,
                render_version=NOTE_STUDIO_RENDER_VERSION,
                fallback_title=derived_title,
                source_note_id=str(source_note["id"]),
            )
        except (TypeError, ValueError) as exc:
            raise InputError(
                "Notes Studio generation did not return canonical sections."
            ) from exc
        executed_provider, executed_model = self._derive_execution_identity(
            generated,
            provider=provider,
            model=model,
        )

        markdown = render_studio_markdown(payload)
        note_title = str(payload.get("meta", {}).get("title") or derived_title).strip() or derived_title
        note_id: str | None
        if coordinator is not None:
            if capture_key is None:
                raise ConflictError("Missing Notes Studio request fingerprint")
            note_id = stable_note_id("notes-studio", capture_key)
            capture_note_upsert(
                coordinator,
                note_id=note_id,
                title=note_title,
                content=markdown,
                source="notes-studio",
                key=capture_key,
                request_fingerprint=capture_key,
            )
            studio_document = self._ensure_studio_document(
                note_id=str(note_id),
                payload_json=payload,
                template_type=template_type,
                handwriting_mode=handwriting_mode,
                source_note_id=str(source_note["id"]),
                excerpt_snapshot=excerpt_snapshot,
                excerpt_hash=stable_content_hash(excerpt_snapshot),
                diagram_manifest_json=None,
                companion_content_hash=stable_content_hash(markdown),
                render_version=NOTE_STUDIO_RENDER_VERSION,
                provenance_kind="derive",
                provenance_provider=executed_provider,
                provenance_model=executed_model,
            )
        else:
            with self.db.transaction() as conn:
                note_id = self.db.add_note(title=note_title, content=markdown, conn=conn)
                if note_id is None:
                    raise InputError("Failed to create derived note.")  # noqa: TRY003

                studio_document = self.db.create_note_studio_document(
                    note_id=str(note_id),
                    payload_json=payload,
                    template_type=template_type,
                    handwriting_mode=handwriting_mode,
                    source_note_id=str(source_note["id"]),
                    excerpt_snapshot=excerpt_snapshot,
                    excerpt_hash=stable_content_hash(excerpt_snapshot),
                    diagram_manifest_json=None,
                    companion_content_hash=stable_content_hash(markdown),
                    render_version=NOTE_STUDIO_RENDER_VERSION,
                    provenance_kind="derive",
                    provenance_provider=executed_provider,
                    provenance_model=executed_model,
                    conn=conn,
                )
        return self._build_state(note_id=str(note_id), studio_document=studio_document)

    async def get_note_studio_state(self, *, note_id: str) -> dict[str, Any]:
        studio_document = self._require_studio_document(note_id)
        return self._build_state(note_id=note_id, studio_document=studio_document)

    async def regenerate_note_markdown(
        self,
        *,
        note_id: str,
        expected_version: int,
        current_markdown: str | None = None,
    ) -> dict[str, Any]:
        coordinator = active_coordinator(self.db, user_id=self.user_id)
        request_fields = {
            "note_id": note_id,
            "expected_version": expected_version,
            "current_markdown": current_markdown,
        }
        request_fingerprint = (
            coordinator.request_fingerprint("notes-studio.regenerate", request_fields)
            if coordinator is not None
            else None
        )
        capture_key = request_fingerprint
        if coordinator is not None and capture_key is not None:
            replay = coordinator.replay_request_plan(
                source="notes-studio",
                idempotency_key=capture_key,
                request_fingerprint=capture_key,
                result_domain="notes.note",
            )
            if replay is not None:
                replayed_note = capture_plan(
                    coordinator,
                    replay,
                    source="notes-studio",
                    key=capture_key,
                )
                if not isinstance(replayed_note, dict):
                    raise ConflictError("Replayed Notes Studio mutation did not return a note")
                replayed_note_id = str(replayed_note["id"])
                studio_document = self._require_studio_document(replayed_note_id, for_edit=True)
                if studio_document.get("companion_content_hash") == stable_content_hash(
                    str(replayed_note.get("content") or "")
                ):
                    return self._build_state(
                        note_id=replayed_note_id,
                        studio_document=studio_document,
                    )
                payload, markdown, _rebuilt_title = self._rebuild_studio_markdown(
                    note=replayed_note,
                    studio_document=studio_document,
                    current_markdown=current_markdown,
                )
                with self.db.transaction() as conn:
                    repaired_studio_document = self._persist_regenerated_sections(
                        conn=conn,
                        note_id=replayed_note_id,
                        note_version=int(replayed_note["version"]),
                        payload=payload,
                        markdown=markdown,
                    )
                return self._build_state(
                    note_id=replayed_note_id,
                    studio_document=repaired_studio_document,
                )

        # Rebuild without a write lock: a diagram may finish while Markdown is parsed.
        note = self._require_note(note_id, include_studio_summary=coordinator is not None)
        current_version = int(note.get("version") or 0)
        if current_version != expected_version:
            raise ConflictError(
                f"Note ID {note_id} regenerate failed: version mismatch "
                f"(db has {current_version}, client expected {expected_version}).",
                entity="notes",
                entity_id=note_id,
            )  # noqa: TRY003
        studio_document = self._require_studio_document(note_id, for_edit=True)
        payload, markdown, rebuilt_title = self._rebuild_studio_markdown(
            note=note,
            studio_document=studio_document,
            current_markdown=current_markdown,
        )

        publication = self.db._keyword_publication() if coordinator is None else nullcontext()
        result = None
        try:
            with publication as conn:
                if conn is not None:
                    # Match note lifecycle lock order; a diagram edit can change only the sidecar.
                    self.db._require_selected_owner_row(conn, "notes", note_id, self.db.client_id)
                    current = self._require_studio_document(note_id, conn=conn, for_edit=True)
                    # Diagram-only changes are reconciled by _persist_regenerated_sections.
                    if any(current.get(key) != studio_document.get(key) for key in (
                        "dataset_id", "payload_json", "template_type", "handwriting_mode",
                        "render_version", "source_note_id",
                    )):
                        raise ConflictError(
                            "Studio inputs changed during regeneration.", entity="note_studio", entity_id=note_id,
                        )
                if coordinator is None:
                    self.db.update_note(
                        note_id=note_id,
                        update_data={"title": rebuilt_title, "content": markdown},
                        expected_version=expected_version,
                        conn=conn,
                    )
                else:
                    captured = capture_note_upsert(
                        coordinator,
                        note_id=note_id,
                        title=rebuilt_title,
                        content=markdown,
                        conversation_id=note.get("conversation_id"),
                        message_id=note.get("message_id"),
                        expected_version=expected_version,
                        source="notes-studio",
                        key=capture_key,
                        request_fingerprint=capture_key,
                    )
                    captured_version = captured["version"]
                    if not isinstance(captured_version, (int, str)):
                        raise ConflictError("Notes Studio mutation returned an invalid note version")
                    note_version = int(captured_version)
                with self.db.transaction() if coordinator is not None else nullcontext(conn) as sidecar_conn:
                    if sidecar_conn is None:
                        raise RuntimeError("Studio regeneration requires a database connection")
                    updated_studio_document = self._persist_regenerated_sections(
                        conn=sidecar_conn,
                        note_id=note_id,
                        note_version=expected_version + 1 if coordinator is None else note_version,
                        payload=payload,
                        markdown=markdown,
                    )
                result = self._build_state(note_id=note_id, studio_document=updated_studio_document)
                return result
        except KeywordPublicationCommittedCleanupError:
            if coordinator is not None or result is None:
                raise
            logger.warning("Local Notes Studio regeneration committed but database checkout cleanup failed")
            return result
        except (sqlite3.Error, BackendDatabaseError):
            if coordinator is not None:
                raise
            raise CharactersRAGDBError("Failed to regenerate note Studio state.") from None

    def _persist_regenerated_sections(
        self,
        *,
        conn: sqlite3.Connection | BackendConnectionWrapper,
        note_id: str,
        note_version: int,
        payload: dict[str, Any],
        markdown: str,
    ) -> dict[str, Any]:
        """Keep a committed diagram only while its exact selected sources still match."""
        content_hash = stable_content_hash(markdown)
        current = self.db.note_store.lock_note_studio_document(
            note_id,
            conn=conn,
            expected_note_version=note_version,
            expected_content_hash=content_hash,
        )
        manifest = current.get("diagram_manifest_json")
        if manifest is not None:
            selected_ids = manifest.get("source_section_ids") or []
            selected = [section for section in payload["sections"] if section["id"] in selected_ids]
            if [section["id"] for section in selected] != selected_ids or self._build_diagram_context(selected)[
                "source_graph"
            ] != manifest.get("source_graph"):
                manifest = None
        return self.db.upsert_note_studio_document(
            note_id=note_id,
            payload_json=payload,
            template_type=current["template_type"],
            handwriting_mode=current["handwriting_mode"],
            source_note_id=current.get("source_note_id"),
            excerpt_snapshot=current.get("excerpt_snapshot"),
            excerpt_hash=current.get("excerpt_hash"),
            diagram_manifest_json=manifest,
            companion_content_hash=content_hash,
            render_version=int(current.get("render_version") or NOTE_STUDIO_RENDER_VERSION),
            provenance_kind="regenerate",
            conn=conn,
        )

    @staticmethod
    def _rebuild_studio_markdown(
        *,
        note: dict[str, Any],
        studio_document: dict[str, Any],
        current_markdown: str | None,
    ) -> tuple[dict[str, Any], str, str]:
        has_current_markdown_override = isinstance(current_markdown, str)
        markdown_source = current_markdown if has_current_markdown_override else str(note.get("content") or "")
        existing_payload = studio_document.get("payload_json")
        if not isinstance(existing_payload, dict):
            raise InputError("Studio document payload is invalid.")  # noqa: TRY003

        payload = studio_payload_from_markdown(
            markdown_source,
            template_type=str(studio_document["template_type"]),
            handwriting_mode=str(studio_document["handwriting_mode"]),
            render_version=int(studio_document.get("render_version") or NOTE_STUDIO_RENDER_VERSION),
            fallback_title=str(note.get("title") or "Untitled Study Notes"),
            source_note_id=str(studio_document.get("source_note_id") or "").strip() or None,
            existing_payload=existing_payload,
            preserve_existing_sections_when_empty=not has_current_markdown_override,
        )
        markdown = render_studio_markdown(payload)
        rebuilt_title = str(
            payload.get("meta", {}).get("title") or note.get("title") or "Untitled Study Notes"
        ).strip() or "Untitled Study Notes"
        return payload, markdown, rebuilt_title

    def _ensure_studio_document(self, **fields: Any) -> dict[str, Any]:
        """Create one sidecar, or accept an identical prior write on retry."""
        return self.db.ensure_note_studio_document(**fields)

    async def update_diagram_manifest(
        self,
        *,
        note_id: str,
        diagram_type: str,
        source_section_ids: list[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        studio_document = self._require_studio_document(note_id, for_edit=True)
        payload = studio_document.get("payload_json")
        if not isinstance(payload, dict):
            raise InputError("Studio document payload is invalid.")  # noqa: TRY003

        requested_section_ids = [section_id for section_id in (source_section_ids or []) if section_id.strip()]
        selected_sections = self._select_sections(payload=payload, requested_section_ids=requested_section_ids)
        diagram_context = self._build_diagram_context(selected_sections)
        expected_companion_content_hash = studio_document.get("companion_content_hash")
        expected_render_version = int(studio_document.get("render_version") or NOTE_STUDIO_RENDER_VERSION)
        expected_last_modified = studio_document.get("last_modified")

        source_note_version = studio_document.get("note_revision")
        if source_note_version is None:
            source_note_version = int(self._require_note(note_id)["version"])
        diagram_result = await self.diagram_adapter(
            {
                "content": diagram_context["text"],
                "diagram_type": diagram_type,
                "format": "mermaid",
                "provider": provider,
                "model": model,
            },
            {"note_id": note_id, "sections": selected_sections},
        )

        diagram_code = str(diagram_result.get("diagram") or "").strip()
        if not diagram_code or diagram_result.get("error"):
            raise InputError("Notes Studio diagram generation returned no accepted diagram.")  # noqa: TRY003
        executed_provider, executed_model = self._diagram_execution_identity(
            diagram_result,
        )
        render_hash = stable_content_hash(f"{diagram_type}\n{diagram_context['text']}\n{diagram_code}")
        manifest = {
            "diagram_type": diagram_type,
            "source_section_ids": [section["id"] for section in selected_sections],
            "source_graph": diagram_context["source_graph"],
            "canonical_source": diagram_context["source_graph"],
            "diagram": diagram_code,
            "cached_svg": self._build_svg_preview(diagram_type=diagram_type, text=diagram_context["text"]),
            "render_hash": render_hash,
            "generation_status": "ready",
            "status": "ready",
            "format": str(diagram_result.get("format") or "mermaid"),
        }

        updated_studio_document = self.db.update_note_studio_diagram_manifest(
            note_id=note_id,
            diagram_manifest_json=manifest,
            expected_companion_content_hash=expected_companion_content_hash,
            expected_render_version=expected_render_version,
            expected_last_modified=expected_last_modified,
            expected_note_version=source_note_version,
            expected_sidecar=studio_document,
            provenance_kind="diagram",
            provenance_provider=executed_provider,
            provenance_model=executed_model,
        )
        return self._build_state(note_id=note_id, studio_document=updated_studio_document)

    def _require_note(self, note_id: str, *, include_studio_summary: bool = True) -> dict[str, Any]:
        note = self.db.get_note_by_id(note_id=note_id, include_studio_summary=include_studio_summary)
        if not note:
            raise ConflictError(f"Note ID '{note_id}' not found.", entity="notes", entity_id=note_id)  # noqa: TRY003
        return note

    def _require_studio_document(
        self, note_id: str, *, for_edit: bool = False, conn: sqlite3.Connection | BackendConnectionWrapper | None = None,
    ) -> dict[str, Any]:
        studio_document = (
            self.db.get_note_studio_document(note_id)
            if conn is None
            else self.db.get_note_studio_document(note_id, conn=conn, for_update=True)
        )
        if not studio_document:
            raise ConflictError(
                f"Note Studio document for note ID '{note_id}' not found.",
                entity="note_studio",
                entity_id=note_id,
            )  # noqa: TRY003
        if for_edit and studio_document.get("source_diagnostic_code") is not None:
            raise ConflictError(
                "Studio legacy data needs repair before generation.",
                entity="note_studio_documents",
                entity_id=note_id,
            )
        return studio_document

    def _validate_excerpt(self, *, source_note: dict[str, Any], excerpt_text: str) -> str:
        excerpt_snapshot = str(excerpt_text or "").strip()
        if not excerpt_snapshot:
            raise InputError("excerpt_text cannot be empty.")  # noqa: TRY003

        source_content = str(source_note.get("content") or "")
        if excerpt_snapshot not in source_content:
            raise InputError("excerpt_text must match content from the source note.")  # noqa: TRY003
        return excerpt_snapshot

    @staticmethod
    def _build_derived_title(source_title: Any) -> str:
        title = str(source_title or "").strip() or "Untitled"
        return f"{title} Study Notes"

    def _build_state(self, *, note_id: str, studio_document: dict[str, Any]) -> dict[str, Any]:
        note = self._require_note(note_id)
        stale_reason = self._get_stale_reason(note=note, studio_document=studio_document)
        compatibility_document = dict(studio_document)
        payload = studio_document.get("payload_json")
        if isinstance(payload, dict):
            compatibility_payload = dict(payload)
            compatibility_payload["meta"] = {
                "title": str(note.get("title") or ""),
                "source_note_id": studio_document.get("source_note_id"),
            }
            compatibility_payload["layout"] = {
                "template_type": studio_document["template_type"],
                "handwriting_mode": studio_document["handwriting_mode"],
                "render_version": int(studio_document["render_version"]),
            }
            compatibility_document["payload_json"] = compatibility_payload
        manifest = studio_document.get("diagram_manifest_json")
        if isinstance(manifest, dict):
            compatibility_manifest = dict(manifest)
            compatibility_manifest["canonical_source"] = manifest.get("source_graph")
            compatibility_manifest["generation_status"] = manifest.get("status")
            source_text = "\n".join(
                str(item.get("content") or "")
                for item in (manifest.get("source_graph") or [])
                if isinstance(item, dict)
            )
            compatibility_manifest["cached_svg"] = self._build_svg_preview(
                diagram_type=str(manifest.get("diagram_type") or "flowchart"),
                text=source_text,
            )
            compatibility_document["diagram_manifest_json"] = compatibility_manifest
        return {
            "note": note,
            "studio_document": compatibility_document,
            "is_stale": stale_reason is not None,
            "stale_reason": stale_reason,
        }

    @staticmethod
    def _get_stale_reason(*, note: dict[str, Any], studio_document: dict[str, Any]) -> str | None:
        current_hash = stable_content_hash(str(note.get("content") or ""))
        stored_hash = str(studio_document.get("companion_content_hash") or "").strip()
        if not stored_hash:
            return "missing_companion_content_hash"
        if current_hash != stored_hash:
            return "companion_content_hash_mismatch"
        return None

    @staticmethod
    def _select_sections(*, payload: dict[str, Any], requested_section_ids: list[str]) -> list[dict[str, Any]]:
        sections = payload.get("sections")
        if not isinstance(sections, list):
            return []

        normalized_sections = [dict(section) for section in sections if isinstance(section, dict)]
        if not requested_section_ids:
            return normalized_sections

        available = {str(section.get("id") or "") for section in normalized_sections}
        # Generated identities are exact strings. Retain trimmed input for ordinary IDs.
        ids = [section_id if section_id in available else section_id.strip() for section_id in requested_section_ids]
        missing = [section_id for section_id in ids if section_id not in available]
        if missing:
            raise InputError(f"Unknown Studio section ID(s): {', '.join(missing)}")  # noqa: TRY003
        requested = set(ids)
        selected = [section for section in normalized_sections if str(section.get("id") or "") in requested]
        return selected

    @staticmethod
    def _build_diagram_context(selected_sections: list[dict[str, Any]]) -> dict[str, Any]:
        canonical_sections: list[dict[str, Any]] = []
        text_parts: list[str] = []

        for section in selected_sections:
            section_id = str(section.get("id") or "")
            title = str(section.get("title") or "")
            kind = str(section.get("kind") or "").strip()
            if kind == "cue":
                content = "\n".join(section.get("items") or [])
            else:
                content = str(section.get("content") or "")
            canonical_sections.append(
                {
                    "id": section_id,
                    "title": title,
                    "kind": kind,
                    "content": content,
                }
            )
            if title.strip():
                text_parts.append(title.strip())
            if content.strip():
                text_parts.append(content.strip())

        combined_text = "\n".join(part for part in text_parts if part).strip()
        return {
            "source_graph": canonical_sections,
            "text": combined_text or "Notes Studio diagram",
        }

    @staticmethod
    def _build_svg_preview(*, diagram_type: str, text: str) -> str:
        preview_text = (text or diagram_type).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        preview_text = preview_text[:180]
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="160" viewBox="0 0 640 160">'
            '<rect width="640" height="160" fill="#f8fafc" stroke="#cbd5e1" rx="12" ry="12"/>'
            f'<text x="24" y="44" font-size="18" font-family="Arial, sans-serif" fill="#0f172a">{diagram_type.title()} Diagram</text>'
            f'<text x="24" y="84" font-size="14" font-family="Arial, sans-serif" fill="#334155">{preview_text}</text>'
            "</svg>"
        )
