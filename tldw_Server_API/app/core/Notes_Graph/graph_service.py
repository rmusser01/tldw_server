"""Core graph service: BFS expansion, derived edges, pruning, pagination."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.note_graph_projection_store import (
    NoteGraphProjectionStore,
    ProjectionStatus,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    InputError,
)
from tldw_Server_API.app.core.Notes_Graph.graph_cache import GraphCache
from tldw_Server_API.app.core.Notes_Graph.graph_models import (
    EdgeType,
    GraphEdge,
    GraphLimits,
    GraphNode,
    GraphTimeFilter,
    NoteGraphRequest,
    NoteGraphResponse,
    as_utc,
)
from tldw_Server_API.app.core.Notes_Graph.semantic_settings import (
    DEFAULT_SEMANTIC_INDEX_SETTINGS,
)

# ---------------------------------------------------------------------------
# Config constants (env-overridable, matching PRD §11)
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, ""))
    except (ValueError, TypeError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, ""))
    except (ValueError, TypeError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").lower()
    if raw in ("0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    return default


NOTES_GRAPH_ENABLED = lambda: _env_bool("NOTES_GRAPH_ENABLED", True)  # noqa: E731
# An operator's own limits; 0 when unset, so a library graph can tell a lowered
# limit from the default (NL-11 review).
_CONFIGURED_MAX_NODES = lambda: max(0, _env_int("NOTES_GRAPH_MAX_NODES", 0))  # noqa: E731
_CONFIGURED_MAX_EDGES = lambda: max(0, _env_int("NOTES_GRAPH_MAX_EDGES", 0))  # noqa: E731
MAX_NODES = lambda: _CONFIGURED_MAX_NODES() or 300  # noqa: E731
MAX_EDGES = lambda: _CONFIGURED_MAX_EDGES() or 1200  # noqa: E731
MAX_DEGREE = lambda: _env_int("NOTES_GRAPH_MAX_DEGREE", 40)  # noqa: E731
# The largest library, in active notes, that the All-notes graph shows (NL-11).
# It sets the All-notes eligibility, the guard on graphs with no focus note and
# the node budget of those graphs; see _all_notes_note_cap.
ALL_NOTES_NOTE_CAP = lambda: _env_int("NOTES_GRAPH_ALL_NOTES_NOTE_CAP", 500)  # noqa: E731
POPULAR_TAG_CUTOFF = lambda: _env_float("NOTES_GRAPH_POPULAR_TAG_CUTOFF", 0.15)  # noqa: E731
POPULAR_TAG_ABSOLUTE_MIN = lambda: _env_int("NOTES_GRAPH_POPULAR_TAG_ABSOLUTE_MIN", 25)  # noqa: E731

# Radius=2 stricter caps
_R2_MAX_NODES = 200
_R2_MAX_EDGES = 800
_R2_MAX_DEGREE = 20
_PROJECTION_QUERY_MAX_NOTES = 1_000

# Per-type soft caps
_NOTE_CAP = 250
_TAG_CAP = 75
_SOURCE_CAP = 50
_CURSOR_MAX_ENCODED_BYTES = 8 * 1024
_CURSOR_MAX_DECODED_BYTES = 4 * 1024
_LINK_CURSOR_MAX_BYTES = 4 * 1024
_SEMANTIC_ADMISSION_ALLOWANCE = DEFAULT_SEMANTIC_INDEX_SETTINGS.max_query_neighbors


def _bounded_by_operator(budget: int, configured: int) -> int:
    """An operator who set a lower limit keeps it; the default limit does not apply here."""
    return min(budget, configured) if configured else budget


def _all_notes_note_cap() -> int:
    """The All-notes cap: room left for tag and source nodes, under a lowered NOTES_GRAPH_MAX_NODES."""
    cap = min(max(1, ALL_NOTES_NOTE_CAP()), _PROJECTION_QUERY_MAX_NOTES - _TAG_CAP - _SOURCE_CAP)
    return _bounded_by_operator(cap, _CONFIGURED_MAX_NODES())


def _library_node_budget() -> int:
    """Nodes a graph with no focus note may hold: every note under the cap, its tags and sources."""
    return _bounded_by_operator(_all_notes_note_cap() + _TAG_CAP + _SOURCE_CAP, _CONFIGURED_MAX_NODES())


def _library_edge_budget() -> int:
    """Links a graph with no focus note may hold: four per node, as a focused graph asks for."""
    return _bounded_by_operator(4 * _library_node_budget(), _CONFIGURED_MAX_EDGES())


def graph_query_ceilings(*, focused: bool, heavy: bool) -> dict[str, int]:
    """Return the traversal caps for an authorized request."""
    multiplier = 2 if heavy else 1
    nodes, edges = multiplier * MAX_NODES(), multiplier * MAX_EDGES()
    if not focused:
        # A library view can fit all eligible notes plus tags and sources (NL-11).
        nodes = max(nodes, _library_node_budget())
        edges = max(edges, _library_edge_budget())
    return {"max_nodes": nodes, "max_edges": edges, "max_degree": multiplier * MAX_DEGREE()}


def graph_admission_limits(*, focused: bool) -> dict[str, int]:
    """Accept the library client's projection request without expanding traversal."""
    limits = graph_query_ceilings(focused=focused, heavy=True)
    if not focused:
        nodes = _bounded_by_operator(_PROJECTION_QUERY_MAX_NOTES, _CONFIGURED_MAX_NODES())
        edges = _bounded_by_operator(4 * nodes, _CONFIGURED_MAX_EDGES())
        limits["max_nodes"] = max(limits["max_nodes"], nodes)
        limits["max_edges"] = max(limits["max_edges"], edges)
    return limits


class GraphProjectionNotReadyError(InputError):
    """Raised when a derived graph read would observe an incomplete projection."""


@dataclass(frozen=True, slots=True)
class SemanticGraphCandidateResult:
    """Internal first-page graph result for the asynchronous semantic projector."""

    public_graph: NoteGraphResponse
    candidate_nodes: tuple[GraphNode, ...]
    candidate_edges: tuple[GraphEdge, ...]
    candidate_limits: GraphLimits


# ---------------------------------------------------------------------------
# Metrics helpers (best-effort, no crash on import failure)
# ---------------------------------------------------------------------------

def _metrics_increment(name: str, labels: dict[str, str] | None = None, value: int = 1) -> None:
    try:
        from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter
        increment_counter(name, value, labels)
    except Exception as metrics_error:
        logger.debug("Notes graph counter metric emission failed", exc_info=metrics_error)


def _metrics_observe(name: str, value: float, labels: dict[str, str] | None = None) -> None:
    try:
        from tldw_Server_API.app.core.Metrics.metrics_manager import observe_histogram
        observe_histogram(name, value, labels)
    except Exception as metrics_error:
        logger.debug("Notes graph histogram metric emission failed", exc_info=metrics_error)


# ---------------------------------------------------------------------------
# Cursor helpers
# ---------------------------------------------------------------------------

def _encode_cursor(
    layer: int,
    pos: int,
    last_id: str,
    neighbor_pos: int = 0,
    *,
    dataset_hash: str | None = None,
    graph_revision: int | None = None,
    parser_version: int | None = None,
    request_hash: str | None = None,
    semantic_binding: str | None = None,
) -> str:
    payload_data: dict[str, object] = {
        "layer": layer,
        "pos": pos,
        "last_id": last_id,
        "neighbor_pos": neighbor_pos,
    }
    if dataset_hash is not None:
        payload_data.update(
            {
                "v": 1,
                "dataset": dataset_hash,
                "revision": graph_revision,
                "parser": parser_version,
                "request": request_hash,
            }
        )
        if semantic_binding is not None:
            payload_data["semantic"] = semantic_binding
    payload = json.dumps(payload_data, sort_keys=True, separators=(",", ":")).encode()
    if len(payload) > _CURSOR_MAX_DECODED_BYTES:
        raise InputError("Graph cursor payload is too large")
    encoded = base64.urlsafe_b64encode(payload).decode()
    if len(encoded.encode()) > _CURSOR_MAX_ENCODED_BYTES:
        raise InputError("Graph cursor is too large")
    return encoded


def _decode_cursor(
    raw: str | None,
    *,
    expected_dataset_hash: str | None = None,
    expected_graph_revision: int | None = None,
    expected_parser_version: int | None = None,
    expected_request_hash: str | None = None,
    expected_semantic_binding: str | None = None,
) -> dict | None:
    if not raw:
        return None
    if len(raw.encode()) > _CURSOR_MAX_ENCODED_BYTES:
        raise InputError("Graph cursor is too large")
    try:
        decoded = base64.b64decode(raw.encode(), altchars=b"-_", validate=True)
        if len(decoded) > _CURSOR_MAX_DECODED_BYTES:
            raise InputError("Graph cursor payload is too large")
        payload = json.loads(decoded.decode())
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Invalid graph cursor") from exc
    if not isinstance(payload, dict):
        raise InputError("Invalid graph cursor")
    for field in ("layer", "pos", "last_id"):
        if field not in payload:
            raise InputError("Invalid graph cursor")
    try:
        payload["layer"] = int(payload["layer"])
        payload["pos"] = int(payload["pos"])
        payload["neighbor_pos"] = int(payload.get("neighbor_pos", 0))
    except (TypeError, ValueError) as exc:
        raise InputError("Invalid graph cursor") from exc
    if payload["layer"] < 0 or payload["pos"] < 0 or payload["neighbor_pos"] < 0:
        raise InputError("Invalid graph cursor")
    if not isinstance(payload["last_id"], str):
        raise InputError("Invalid graph cursor")
    ordinary_expected = {
        "dataset": expected_dataset_hash,
        "revision": expected_graph_revision,
        "parser": expected_parser_version,
        "request": expected_request_hash,
    }
    if any(value is not None for value in ordinary_expected.values()):
        if payload.get("v") != 1 or any(
            payload.get(field) != value
            for field, value in ordinary_expected.items()
        ):
            raise InputError("Graph cursor is stale or mismatched")
    if expected_semantic_binding is not None and (
        payload.get("v") != 1
        or payload.get("semantic") != expected_semantic_binding
    ):
        raise InputError("Graph cursor is stale or mismatched")
    return payload


def bind_semantic_cursor(
    raw: str | None,
    *,
    semantic_binding: str,
) -> str | None:
    """Attach an immutable semantic binding to an ordinary graph cursor."""

    if raw is None:
        return None
    if not semantic_binding:
        raise InputError("Graph semantic cursor binding is invalid")
    payload = _decode_cursor(raw)
    if payload is None or payload.get("v") != 1:
        raise InputError("Graph cursor is stale or mismatched")
    if "semantic" in payload:
        raise InputError("Graph cursor already carries a semantic binding")
    for field in ("dataset", "revision", "parser", "request"):
        if payload.get(field) is None:
            raise InputError("Graph cursor is stale or mismatched")
    return _encode_cursor(
        payload["layer"],
        payload["pos"],
        payload["last_id"],
        payload["neighbor_pos"],
        dataset_hash=payload["dataset"],
        graph_revision=payload["revision"],
        parser_version=payload["parser"],
        request_hash=payload["request"],
        semantic_binding=semantic_binding,
    )


def _ordinary_cursor_cache_identity(raw: str | None) -> dict[str, object] | None:
    """Return the canonical cursor payload without outer semantic state."""

    payload = _decode_cursor(raw)
    if payload is None:
        return None
    ordinary_payload = dict(payload)
    ordinary_payload.pop("semantic", None)
    return ordinary_payload


def encode_notes_link_cursor(*, payload: dict[str, object]) -> str:
    """Encode one bounded, revision-bound explicit-link page cursor."""

    encoded = base64.urlsafe_b64encode(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).decode()
    if len(encoded.encode()) > _LINK_CURSOR_MAX_BYTES:
        raise InputError("Notes graph cursor is too large")
    return encoded


def decode_notes_link_cursor(
    raw: str | None,
    *,
    expected: dict[str, object],
) -> str | None:
    """Decode a link cursor and require its immutable query binding."""

    if raw is None:
        return None
    if len(raw.encode()) > _LINK_CURSOR_MAX_BYTES:
        raise InputError("Notes graph cursor is too large")
    try:
        decoded = base64.b64decode(raw.encode(), altchars=b"-_", validate=True)
        if len(decoded) > _LINK_CURSOR_MAX_BYTES:
            raise InputError("Notes graph cursor is too large")
        payload = json.loads(decoded.decode())
    except InputError:
        raise
    except Exception as exc:
        raise InputError("Invalid Notes graph cursor") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("last_id"), str):
        raise InputError("Invalid Notes graph cursor")
    if any(payload.get(key) != value for key, value in expected.items()):
        raise InputError("Notes graph cursor is stale or mismatched")
    return str(payload["last_id"])


def notes_link_cursor_binding(
    *,
    db: CharactersRAGDB,
    dataset_key: str,
    include_deleted: bool,
    limit: int,
) -> dict[str, object]:
    """Bind link pagination to one dataset, projection revision, and query."""

    projection = db.note_graph_projection_store
    projection_status = projection.get_projection_status()
    return {
        "v": 1,
        "kind": "notes.link.list",
        "dataset": hashlib.sha256(dataset_key.encode()).hexdigest(),
        "revision": projection.get_revision(),
        "parser": projection_status.parser_version,
        "include_deleted": include_deleted,
        "limit": limit,
    }


# ---------------------------------------------------------------------------
# Derived edge ID helpers (deterministic)
# ---------------------------------------------------------------------------

def _wl_edge_id(from_id: str, to_id: str) -> str:
    return f"wl:{from_id[:8]}:{to_id[:8]}"


def _bl_edge_id(from_id: str, to_id: str) -> str:
    return f"bl:{from_id[:8]}:{to_id[:8]}"


def _tm_edge_id(note_id: str, keyword_id: int) -> str:
    return f"tm:{note_id[:8]}:{keyword_id}"


def _sm_edge_id(note_id: str, source_key: str) -> str:
    h = hashlib.sha256(source_key.encode()).hexdigest()[:8]
    return f"sm:{note_id[:8]}:{h}"


def _source_node_id(source: str, external_ref: str | None) -> str:
    if external_ref:
        return f"source:{source}:{external_ref}"
    return f"source:{source}"


# ---------------------------------------------------------------------------
# NoteGraphService
# ---------------------------------------------------------------------------

def set_retained_edge_metadata(nodes: list[GraphNode], edges: list[GraphEdge]) -> None:
    """Set display metadata from the final edge set on response-owned nodes."""
    degrees: Counter[str] = Counter()
    tags: Counter[str] = Counter()
    sources: dict[str, str] = {}
    for edge in edges:
        degrees[edge.source] += 1
        degrees[edge.target] += 1
        if edge.type == EdgeType.tag_membership:
            tags[edge.source] += 1
        elif edge.type == EdgeType.source_membership:
            sources.setdefault(edge.source, edge.target)

    for node in nodes:
        node.degree = degrees[node.id]
        node.tag_count = tags.get(node.id)
        node.primary_source_id = sources.get(node.id)


class NoteGraphService:
    """Stateless-per-request graph service.

    Orchestrates seed resolution → BFS expansion → derived edges → pruning.
    """

    def __init__(
        self,
        *,
        user_id: str,
        dataset_id: str | None = None,
        db: CharactersRAGDB,
        cache: GraphCache | None = None,
        allow_heavy_limits: bool = False,
    ) -> None:
        self._user_id = user_id
        self._dataset_id = dataset_id or f"legacy:{user_id}"
        self._db = db
        self._cache = cache
        self._allow_heavy_limits = allow_heavy_limits

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def generate_graph(
        self,
        req: NoteGraphRequest,
    ) -> NoteGraphResponse:
        """Build and return a bounded note graph."""

        return self._generate_graph(req)

    def generate_semantic_candidates(
        self,
        req: NoteGraphRequest,
        *,
        additional_nodes: int,
        additional_edges: int,
    ) -> SemanticGraphCandidateResult:
        """Return an ordinary public page plus a bounded first-page candidate pool."""

        if not req.semantic_requested:
            raise InputError("Semantic candidates require semantic in edge_types")
        if not req.center_note_id:
            raise InputError("Semantic candidates require a current center note")
        if req.cursor is not None:
            raise InputError("Semantic candidates are available only on the first page")
        node_allowance = self._bounded_semantic_allowance(
            additional_nodes,
            "node",
        )
        edge_allowance = self._bounded_semantic_allowance(
            additional_edges,
            "edge",
        )

        initial_identity = self._semantic_candidate_projection_identity()
        public_graph = self.generate_graph(req)
        candidate_max_nodes = min(
            public_graph.limits.max_nodes + node_allowance,
            _PROJECTION_QUERY_MAX_NOTES,
        )
        candidate_max_edges = public_graph.limits.max_edges + edge_allowance
        candidate_graph = self._generate_graph(
            req,
            max_nodes_override=candidate_max_nodes,
            max_edges_override=candidate_max_edges,
        )
        if self._semantic_candidate_projection_identity() != initial_identity:
            raise GraphProjectionNotReadyError(
                "Notes graph projection changed during semantic candidate generation"
            )
        return SemanticGraphCandidateResult(
            public_graph=public_graph,
            candidate_nodes=tuple(candidate_graph.nodes),
            candidate_edges=tuple(candidate_graph.edges),
            candidate_limits=candidate_graph.limits,
        )

    def _semantic_candidate_projection_identity(self) -> tuple[int, int, str, int]:
        projection_store = self._projection_store()
        if projection_store is None:
            return (0, 1, "ready", 0)
        status = projection_store.get_projection_status()
        return (
            projection_store.get_revision(),
            status.parser_version,
            status.rebuild_state,
            projection_store.count_dirty(),
        )

    @staticmethod
    def _bounded_semantic_allowance(value: int, kind: str) -> int:
        if type(value) is not int or value < 0:
            raise InputError(
                f"Semantic candidate {kind} allowance must be a non-negative integer"
            )
        return min(value, _SEMANTIC_ADMISSION_ALLOWANCE)

    def _generate_graph(
        self,
        req: NoteGraphRequest,
        *,
        max_nodes_override: int | None = None,
        max_edges_override: int | None = None,
    ) -> NoteGraphResponse:
        """Build one ordinary graph traversal under explicit internal caps."""

        t0 = time.monotonic()
        # 1. Resolve effective limits before any graph expansion work.
        resolved_max_nodes, resolved_max_edges, eff_max_degree, radius_cap_applied = (
            self._resolve_effective_limits(req)
        )
        eff_max_nodes = (
            resolved_max_nodes
            if max_nodes_override is None
            else min(max_nodes_override, _PROJECTION_QUERY_MAX_NOTES)
        )
        eff_max_edges = (
            resolved_max_edges
            if max_edges_override is None
            else max_edges_override
        )
        resolved_edge_types = req.resolved_edge_types
        wanted = set(resolved_edge_types) - {EdgeType.semantic}
        projection_store = self._projection_store()
        if projection_store is None:
            graph_revision = 0
            parser_version = 1
        else:
            projection_status = projection_store.get_projection_status()
            graph_revision = projection_store.get_revision()
            parser_version = projection_status.parser_version
            if wanted - {EdgeType.manual} and (
                projection_status.rebuild_state != "ready"
                or projection_store.count_dirty() != 0
            ):
                raise GraphProjectionNotReadyError(
                    "Derived Notes graph projection is rebuilding"
                )

        active_note_count = self._db.count_user_notes(include_deleted=False)
        all_notes_note_cap = _all_notes_note_cap()
        ordinary_edge_types = [
            edge_type.value
            for edge_type in resolved_edge_types
            if edge_type != EdgeType.semantic
        ]
        normalized_query = {
            "center": req.center_note_id,
            "radius": req.radius,
            "edge_types": ordinary_edge_types if req.edge_types else None,
            "tag": req.tag,
            "source": req.source,
            "time_range": req.time_range.model_dump(mode="json") if req.time_range else None,
            "time_range_field": req.time_range_field,
            "max_nodes": eff_max_nodes,
            "max_edges": eff_max_edges,
            "max_degree": eff_max_degree,
            "allow_heavy": req.allow_heavy and self._allow_heavy_limits,
        }
        if req.include_link_status:  # only when asked, so older request hashes and cursors hold
            normalized_query["include_link_status"] = True
        dataset_hash = hashlib.sha256(self._dataset_id.encode()).hexdigest()
        request_hash = hashlib.sha256(
            json.dumps(normalized_query, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        cursor_binding = {
            "dataset_hash": dataset_hash,
            "graph_revision": graph_revision,
            "parser_version": parser_version,
            "request_hash": request_hash,
        }

        # 2. Check cache
        if self._cache is not None:
            cache_key = GraphCache.make_revision_key(
                user_id=self._user_id,
                dataset_id=self._dataset_id,
                graph_revision=graph_revision,
                parser_version=parser_version,
                query_params={
                    **normalized_query,
                    "cursor": _ordinary_cursor_cache_identity(req.cursor),
                },
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                _metrics_increment("notes_graph_cache_hits_total")
                return cached
            _metrics_increment("notes_graph_cache_misses_total")
        else:
            cache_key = None

        # 3. Determine seed set. With no focus note, tag or source, a time
        # window selects its newest notes in the database (#3558).
        window_note_limit = self._time_window_note_limit(req, eff_max_nodes, all_notes_note_cap)
        if window_note_limit is None:
            seed_ids = self._determine_seed_set(req, eff_max_nodes)
        else:
            seed_ids = self._time_window_seed_ids(req, window_note_limit)

        # 4. BFS expand — collects note IDs and manual edges. A tag, source or
        # time-window filter with no focus note shows exactly its notes (NL-11 review).
        note_cap = _NOTE_CAP if req.center_note_id else max(_NOTE_CAP, all_notes_note_cap)
        bfs_max_nodes = min(eff_max_nodes, note_cap)
        if window_note_limit is not None:
            bfs_max_nodes = min(bfs_max_nodes, window_note_limit)
        filtered_library = req.center_note_id is None and (
            req.tag or req.source or window_note_limit is not None
        )
        note_ids, manual_edges, truncated, truncated_by, cursor_info = self._bfs_expand(
            seed_ids,
            req.radius,
            bfs_max_nodes,
            eff_max_degree,
            req,
            wanted,
            cursor_binding,
            admit=set(seed_ids) if filtered_library else None,
        )

        # 5. Fetch note data
        note_rows = self._db.get_notes_batch(note_ids, include_deleted=False)
        note_map: dict[str, dict] = {r["id"]: r for r in note_rows}
        # Prune IDs that don't actually exist
        note_ids = [nid for nid in note_ids if nid in note_map]

        # 5b. Validate center note exists
        if req.center_note_id and req.center_note_id not in note_map:
            raise InputError(f"Note {req.center_note_id} not found")

        # 6. Apply time-range filter
        if req.time_range:
            note_ids = self._apply_time_range(note_ids, note_map, req)
        note_ids = self._order_note_ids(note_ids, note_map)
        note_id_set = set(note_ids)

        # 8. Compute derived edges
        edges: list[GraphEdge] = []
        tag_nodes: dict[str, GraphNode] = {}
        source_nodes: dict[str, GraphNode] = {}

        # Manual edges
        if EdgeType.manual in wanted:
            for e in manual_edges:
                if e["from_note_id"] in note_id_set and e["to_note_id"] in note_id_set:
                    edges.append(GraphEdge(
                        id=f"e:{e['edge_id']}",
                        source=e["from_note_id"],
                        target=e["to_note_id"],
                        type=EdgeType.manual,
                        directed=bool(e["directed"]),
                        weight=e.get("weight", 1.0),
                    ))

        # Wikilinks + backlinks
        if EdgeType.wikilink in wanted or EdgeType.backlink in wanted:
            wl_edges, bl_edges = self._compute_wikilink_edges(
                note_ids,
                note_id_set,
                wanted,
            )
            edges.extend(wl_edges)
            edges.extend(bl_edges)

        # Tag membership
        if EdgeType.tag_membership in wanted:
            tm_edges, tag_nodes = self._compute_tag_edges(note_ids)
            edges.extend(tm_edges)

        # Source membership
        if EdgeType.source_membership in wanted:
            sm_edges, source_nodes = self._compute_source_edges(note_ids)
            edges.extend(sm_edges)

        # 9. Build note nodes
        note_node_map: dict[str, GraphNode] = {}
        for nid in note_ids:
            row = note_map.get(nid)
            if not row:
                continue
            note_node_map[nid] = GraphNode(
                id=nid,
                type="note",
                label=row["title"],
                created_at=row.get("created_at"),
                deleted=bool(row.get("deleted", 0)),
                degree=0,
                tag_count=None,
                primary_source_id=None,
            )

        if req.include_link_status:
            self._mark_note_link_status(note_node_map)

        # Apply limits before computing metadata about the returned graph.
        edges = self._order_edges(edges)
        all_nodes: list[GraphNode] = list(note_node_map.values()) + list(tag_nodes.values()) + list(source_nodes.values())
        all_nodes, edges, truncated, truncated_by = self._apply_pruning(
            all_nodes, edges, eff_max_nodes, eff_max_edges, eff_max_degree,
            truncated, truncated_by,
        )

        set_retained_edge_metadata(all_nodes, edges)

        # 12. Build cursor
        cursor_str = None
        has_more = False
        if cursor_info and cursor_info.get("has_more"):
            cursor_str = _encode_cursor(
                cursor_info["layer"],
                cursor_info["pos"],
                cursor_info["last_id"],
                cursor_info.get("neighbor_pos", 0),
                **cursor_binding,
            )
            has_more = True

        limits = GraphLimits(
            max_nodes=eff_max_nodes,
            max_edges=eff_max_edges,
            max_degree=eff_max_degree,
        )

        response = NoteGraphResponse(
            nodes=all_nodes,
            edges=edges,
            truncated=truncated,
            truncated_by=truncated_by,
            has_more=has_more,
            cursor=cursor_str,
            limits=limits,
            radius_cap_applied=radius_cap_applied,
            active_note_count=active_note_count,
            all_notes_note_cap=all_notes_note_cap,
            all_notes_eligible=active_note_count <= all_notes_note_cap,
            time_filter=self._time_filter(req),
        )

        # 13. Cache & metrics
        elapsed = time.monotonic() - t0
        _metrics_observe("notes_graph_generation_duration_seconds", elapsed)
        note_count = sum(1 for n in all_nodes if n.type == "note")
        tag_count = sum(1 for n in all_nodes if n.type == "tag")
        source_count = sum(1 for n in all_nodes if n.type == "source")
        if note_count:
            _metrics_increment("notes_graph_nodes_total", {"type": "note"}, value=note_count)
        if tag_count:
            _metrics_increment("notes_graph_nodes_total", {"type": "tag"}, value=tag_count)
        if source_count:
            _metrics_increment("notes_graph_nodes_total", {"type": "source"}, value=source_count)
        for reason in truncated_by:
            _metrics_increment("notes_graph_truncation_total", {"reason": reason})

        if self._cache is not None and cache_key:
            self._cache.put(cache_key, response)

        logger.debug(
            "Graph generated: {} notes, {} tags, {} sources, {} edges in {:.3f}s",
            note_count, tag_count, source_count, len(edges), elapsed,
        )
        return response

    def list_orphans(
        self,
        *,
        limit: int,
        cursor: str | None,
    ) -> tuple[list[GraphNode], bool, str | None]:
        """Return one revision-bound page of live relationship-free notes."""

        if not 1 <= limit <= 200:
            raise InputError("Orphan page limit must be between 1 and 200")
        projection_store = self._projection_store()
        if projection_store is None:
            raise GraphProjectionNotReadyError(
                "Derived Notes graph projection is unavailable"
            )
        projection_status = projection_store.get_projection_status()
        graph_revision = projection_store.get_revision()
        if (
            projection_status.rebuild_state != "ready"
            or projection_store.count_dirty() != 0
        ):
            raise GraphProjectionNotReadyError(
                "Derived Notes graph projection is rebuilding"
            )
        dataset_hash = hashlib.sha256(self._dataset_id.encode()).hexdigest()
        request_hash = hashlib.sha256(
            json.dumps(
                {"kind": "orphans", "limit": limit},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        decoded = _decode_cursor(
            cursor,
            expected_dataset_hash=dataset_hash,
            expected_graph_revision=graph_revision,
            expected_parser_version=projection_status.parser_version,
            expected_request_hash=request_hash,
        )
        after_note_id = str(decoded["last_id"]) if decoded is not None else None
        note_ids = projection_store.list_orphan_note_ids(
            after_note_id=after_note_id,
            limit=limit + 1,
        )
        has_more = len(note_ids) > limit
        page_ids = list(note_ids[:limit])
        rows = self._db.get_notes_batch(page_ids, include_deleted=False)
        by_id = {str(row["id"]): row for row in rows}
        notes = [
            GraphNode(
                id=note_id,
                type="note",
                label=str(by_id[note_id]["title"]),
                created_at=by_id[note_id].get("created_at"),
                deleted=False,
                degree=0,
                tag_count=None,
                primary_source_id=None,
            )
            for note_id in page_ids
            if note_id in by_id
        ]
        next_cursor = None
        if has_more and page_ids:
            next_cursor = _encode_cursor(
                0,
                0,
                page_ids[-1],
                dataset_hash=dataset_hash,
                graph_revision=graph_revision,
                parser_version=projection_status.parser_version,
                request_hash=request_hash,
            )
        return notes, has_more, next_cursor

    def most_linked_note_id(self) -> str | None:
        """The live note with the most note relationships, or None while the projection rebuilds.

        Seeds the graph when no note is open (R2-LNK-04). A stale count only
        changes which neighbourhood opens first, so dirty notes are tolerated.
        """
        projection_store = self._projection_store()
        if not isinstance(projection_store, NoteGraphProjectionStore):
            return None
        if projection_store.get_projection_status().rebuild_state != "ready":
            return None
        return projection_store.most_linked_note_id()

    def _mark_note_link_status(self, note_node_map: dict[str, GraphNode]) -> None:
        """Set ``has_note_links`` from the whole library, before degree pruning (NL-11 review)."""
        projection_store = self._projection_store()
        if projection_store is None or not note_node_map:
            return
        linked = projection_store.note_ids_with_note_links(list(note_node_map))
        for note_id, node in note_node_map.items():
            node.has_note_links = note_id in linked

    # ------------------------------------------------------------------
    # Limit resolution
    # ------------------------------------------------------------------

    def _resolve_effective_limits(self, req: NoteGraphRequest) -> tuple[int, int, int, bool]:
        """Clamp caller-requested limits before DB traversal begins."""
        default_max_nodes = MAX_NODES()
        default_max_edges = MAX_EDGES()
        default_max_degree = MAX_DEGREE()

        heavy_allowed = bool(req.allow_heavy and self._allow_heavy_limits)
        ceilings = graph_query_ceilings(focused=req.center_note_id is not None, heavy=heavy_allowed)

        requested_max_nodes = req.max_nodes if req.max_nodes is not None else default_max_nodes
        requested_max_edges = req.max_edges if req.max_edges is not None else default_max_edges
        requested_max_degree = req.max_degree if req.max_degree is not None else default_max_degree

        eff_max_nodes = min(requested_max_nodes, ceilings["max_nodes"], _PROJECTION_QUERY_MAX_NOTES)
        eff_max_edges = min(requested_max_edges, ceilings["max_edges"])
        eff_max_degree = min(requested_max_degree, ceilings["max_degree"])

        radius_cap_applied = False
        if req.radius == 2 and not heavy_allowed:
            if eff_max_nodes > _R2_MAX_NODES:
                eff_max_nodes = _R2_MAX_NODES
                radius_cap_applied = True
            if eff_max_edges > _R2_MAX_EDGES:
                eff_max_edges = _R2_MAX_EDGES
                radius_cap_applied = True
            if eff_max_degree > _R2_MAX_DEGREE:
                eff_max_degree = _R2_MAX_DEGREE
                radius_cap_applied = True

        return eff_max_nodes, eff_max_edges, eff_max_degree, radius_cap_applied

    # ------------------------------------------------------------------
    # Seed set
    # ------------------------------------------------------------------

    def _determine_seed_set(self, req: NoteGraphRequest, max_nodes: int) -> list[str]:
        """Resolve initial seed note IDs for BFS."""
        if req.center_note_id:
            return [req.center_note_id]

        if req.tag:
            return self._db.get_note_ids_by_tag_for_graph(
                req.tag,
                include_deleted=False,
                limit=max_nodes,
            )

        if req.source:
            return self._db.get_note_ids_by_source_for_graph(
                req.source,
                include_deleted=False,
                limit=max_nodes,
            )

        # Seedless: full graph if small enough
        total = self._db.count_user_notes(include_deleted=False)
        if total == 0:
            return []
        cap = _all_notes_note_cap()
        if total <= min(max_nodes, cap):
            return self._db.get_all_note_ids_for_graph(include_deleted=False, limit=max_nodes)

        if req.allow_heavy and self._allow_heavy_limits:
            return self._db.get_all_note_ids_for_graph(include_deleted=False, limit=max_nodes)

        if total <= cap:
            raise InputError(  # noqa: TRY003
                f"max_nodes={max_nodes} is below this library's {total} notes. "
                f"Ask for at least {total} nodes, or provide center_note_id, tag, or source filter."
            )
        raise InputError(  # noqa: TRY003
            f"Too many notes ({total}) for a graph without a focus note: the All-notes cap of {cap} applies. "
            f"Provide center_note_id, tag, or source filter, or request allow_heavy with elevated graph permission."
        )

    def _window_seed_query(self):
        """The projection store's window seed query, when this database has one."""
        query = getattr(self._projection_store(), "list_live_note_ids_in_window", None)
        return query if callable(query) else None

    def _time_window_note_limit(
        self,
        req: NoteGraphRequest,
        max_nodes: int,
        all_notes_note_cap: int,
    ) -> int | None:
        """How many notes a time window may seed, or None when it seeds nothing.

        A window seeds the graph only when nothing else does: no focus note,
        tag or source. It shows its newest notes up to the All-notes cap, so a
        library over the cap can still be graphed by time (#3558). Without the
        store query, the window filters the ordinary seedless gather.
        """
        if req.time_range is None or req.center_note_id or req.tag or req.source:
            return None
        if self._window_seed_query() is None:
            return None
        return min(max_nodes, all_notes_note_cap)

    def _time_window_seed_ids(self, req: NoteGraphRequest, limit: int) -> list[str]:
        """The window's newest notes, one past ``limit`` so the graph can report truncation."""
        window = req.time_range
        query = self._window_seed_query()
        if window is None or query is None:
            return []
        return list(
            query(
                time_field=req.time_range_field,
                start=as_utc(window.start) if window.start else None,
                end=as_utc(window.end) if window.end else None,
                limit=limit + 1,
            )
        )

    @staticmethod
    def _time_filter(req: NoteGraphRequest) -> GraphTimeFilter | None:
        """The window this graph applied, echoed so a client can tell it was honored."""
        window = req.time_range
        if window is None:
            return None
        return GraphTimeFilter(
            field=req.time_range_field,
            start=as_utc(window.start) if window.start else None,
            end=as_utc(window.end) if window.end else None,
        )

    # ------------------------------------------------------------------
    # BFS expansion
    # ------------------------------------------------------------------

    def _bfs_expand(
        self,
        seed_ids: list[str],
        radius: int,
        max_nodes: int,
        max_degree: int,
        req: NoteGraphRequest,
        wanted: set[EdgeType],
        cursor_binding: dict[str, object],
        *,
        admit: set[str] | None = None,
    ) -> tuple[list[str], list[dict], bool, list[str], dict | None]:
        """Layer-by-layer BFS from seeds, collecting note IDs and manual edges.

        With ``admit``, only those notes join the graph; edges to others are
        still collected and dropped later with the notes they lead to.
        """
        seen: set[str] = set()
        page_seen: set[str] = set()
        page_order: list[str] = []
        all_edges: list[dict] = []
        edge_ids_seen: set[str] = set()
        truncated = False
        truncated_by: list[str] = []
        cursor_info: dict | None = None

        # Parse cursor for resume
        cur = _decode_cursor(
            req.cursor,
            expected_dataset_hash=str(cursor_binding["dataset_hash"]),
            expected_graph_revision=int(cursor_binding["graph_revision"]),
            expected_parser_version=int(cursor_binding["parser_version"]),
            expected_request_hash=str(cursor_binding["request_hash"]),
        )
        start_layer = cur["layer"] if cur else 0
        start_pos = cur["pos"] if cur else 0
        start_neighbor_pos = cur["neighbor_pos"] if cur else 0
        if cur and start_layer >= radius:
            raise InputError("Graph cursor is stale or mismatched")

        frontier: deque[str] = deque()

        # Initial seeds
        for sid in seed_ids:
            if len(page_order) >= max_nodes:
                truncated = True
                if "max_nodes" not in truncated_by:
                    truncated_by.append("max_nodes")
                break
            if sid not in seen:
                seen.add(sid)
                page_seen.add(sid)
                page_order.append(sid)
                frontier.append(sid)

        page_can_expand = len(page_order) < max_nodes
        for layer in range(radius):
            if not frontier:
                break
            next_frontier: deque[str] = deque()
            layer_nodes = list(frontier)
            frontier.clear()
            if cur and layer == start_layer and (
                start_pos >= len(layer_nodes)
                or layer_nodes[start_pos] != cur["last_id"]
            ):
                raise InputError("Graph cursor is stale or mismatched")

            edges = (
                self._db.get_manual_edges_for_notes(self._user_id, layer_nodes)
                if EdgeType.manual in wanted
                else []
            )
            projection_store = self._projection_store()
            projected_edges = (
                projection_store.list_live_edges_for_notes(layer_nodes)
                if projection_store is not None
                and wanted.intersection({EdgeType.wikilink, EdgeType.backlink})
                else ()
            )

            for idx, nid in enumerate(layer_nodes):
                neighbors: list[str] = []

                # Manual edge neighbors
                for e in edges:
                    eid = e["edge_id"]
                    if eid in edge_ids_seen:
                        continue
                    if e["from_note_id"] == nid:
                        neighbors.append(e["to_note_id"])
                        edge_ids_seen.add(eid)
                        all_edges.append(e)
                    elif e["to_note_id"] == nid:
                        neighbors.append(e["from_note_id"])
                        edge_ids_seen.add(eid)
                        all_edges.append(e)

                for projected in projected_edges:
                    if projected.source_note_id == nid:
                        neighbors.append(projected.target_note_id)
                    elif projected.target_note_id == nid:
                        neighbors.append(projected.source_note_id)

                # Sort neighbors: deterministic
                neighbors = sorted(set(neighbors))

                # Enforce max_degree per node
                if len(neighbors) > max_degree:
                    neighbors = neighbors[:max_degree]
                    truncated = True
                    if "max_degree" not in truncated_by:
                        truncated_by.append("max_degree")

                replay_neighbor_count = 0
                if layer < start_layer or (layer == start_layer and idx < start_pos):
                    replay_neighbor_count = len(neighbors)
                elif layer == start_layer and idx == start_pos:
                    replay_neighbor_count = start_neighbor_pos

                if replay_neighbor_count > len(neighbors):
                    raise InputError("Graph cursor is stale or mismatched")

                for neighbor_idx, nb in enumerate(neighbors):
                    replaying = neighbor_idx < replay_neighbor_count
                    if nb in seen or (admit is not None and nb not in admit):
                        continue
                    if not replaying and len(page_order) >= max_nodes:
                        truncated = True
                        if "max_nodes" not in truncated_by:
                            truncated_by.append("max_nodes")
                        # Keep the earliest unreturned neighbor even if the next
                        # layer also runs into the limit while collecting edges.
                        if page_can_expand and cursor_info is None:
                            cursor_info = {
                                "layer": layer,
                                "pos": idx,
                                "last_id": nid,
                                "neighbor_pos": neighbor_idx,
                                "has_more": True,
                            }
                        break
                    seen.add(nb)
                    if not replaying and nb not in page_seen:
                        page_seen.add(nb)
                        page_order.append(nb)
                    next_frontier.append(nb)

                if truncated and "max_nodes" in truncated_by:
                    break

            frontier = next_frontier

        return page_order, all_edges, truncated, truncated_by, cursor_info

    # ------------------------------------------------------------------
    # Derived edges
    # ------------------------------------------------------------------

    def _compute_wikilink_edges(
        self,
        note_ids: list[str],
        note_id_set: set[str],
        wanted: set[EdgeType],
    ) -> tuple[list[GraphEdge], list[GraphEdge]]:
        """Compute wikilink and backlink edges within the graph."""
        wl_edges: list[GraphEdge] = []
        bl_edges: list[GraphEdge] = []
        seen_wl: set[str] = set()

        projection_store = self._projection_store()
        if projection_store is None:
            return [], []
        for projected in projection_store.list_live_edges_for_notes(note_ids):
            nid = projected.source_note_id
            target = projected.target_note_id
            if nid not in note_id_set or target not in note_id_set:
                continue

            if EdgeType.wikilink in wanted:
                eid = _wl_edge_id(nid, target)
                if eid not in seen_wl:
                    seen_wl.add(eid)
                    wl_edges.append(GraphEdge(
                        id=eid,
                        source=nid,
                        target=target,
                        type=EdgeType.wikilink,
                        directed=True,
                        weight=1.0,
                    ))

            if EdgeType.backlink in wanted:
                bl_eid = _bl_edge_id(target, nid)
                if bl_eid not in seen_wl:
                    seen_wl.add(bl_eid)
                    bl_edges.append(GraphEdge(
                        id=bl_eid,
                        source=target,
                        target=nid,
                        type=EdgeType.backlink,
                        directed=True,
                        weight=1.0,
                    ))

        return wl_edges, bl_edges

    def _projection_store(self) -> NoteGraphProjectionStore | object | None:
        store = getattr(self._db, "note_graph_projection_store", None)
        if isinstance(store, NoteGraphProjectionStore):
            return store
        required_methods = (
            "get_projection_status",
            "get_revision",
            "count_dirty",
            "list_live_edges_for_notes",
        )
        if any(not callable(getattr(store, method, None)) for method in required_methods):
            return None
        try:
            status = store.get_projection_status()
        except (AttributeError, TypeError):
            return None
        return store if isinstance(status, ProjectionStatus) else None

    def _compute_tag_edges(
        self, note_ids: list[str],
    ) -> tuple[list[GraphEdge], dict[str, GraphNode]]:
        """Compute tag_membership edges and tag nodes."""
        tag_data = self._db.get_note_tag_edges(list(note_ids))
        if not tag_data:
            return [], {}

        # Popularity cutoff
        tag_counts = self._db.count_notes_per_tag()
        total_notes = self._db.count_user_notes(include_deleted=False)
        cutoff_relative = POPULAR_TAG_CUTOFF()
        cutoff_absolute = POPULAR_TAG_ABSOLUTE_MIN()

        popular_kw_ids: set[int] = set()
        if total_notes > 0:
            for kw_id, cnt in tag_counts.items():
                ratio = cnt / total_notes
                if ratio > cutoff_relative and cnt >= cutoff_absolute:
                    popular_kw_ids.add(kw_id)

        edges: list[GraphEdge] = []
        tag_nodes: dict[str, GraphNode] = {}

        for row in tag_data:
            kw_id = row["keyword_id"]
            if kw_id in popular_kw_ids:
                continue
            note_id = row["note_id"]
            kw_label = row["keyword"]
            tag_nid = f"tag:{kw_label}"

            if tag_nid not in tag_nodes:
                tag_nodes[tag_nid] = GraphNode(
                    id=tag_nid,
                    type="tag",
                    label=kw_label,
                    degree=0,
                )

            edges.append(GraphEdge(
                id=_tm_edge_id(note_id, kw_id),
                source=note_id,
                target=tag_nid,
                type=EdgeType.tag_membership,
                directed=False,
                weight=1.0,
            ))

        return edges, tag_nodes

    def _compute_source_edges(
        self, note_ids: list[str],
    ) -> tuple[list[GraphEdge], dict[str, GraphNode]]:
        """Compute source_membership edges and source nodes."""
        source_data = self._db.get_note_source_info(list(note_ids))
        if not source_data:
            return [], {}

        edges: list[GraphEdge] = []
        source_nodes: dict[str, GraphNode] = {}

        for row in source_data:
            note_id = row["note_id"]
            src = row["source"]
            ext_ref = row.get("external_ref")
            src_nid = _source_node_id(src, ext_ref)
            src_label = f"{src}: {ext_ref}" if ext_ref else src

            if src_nid not in source_nodes:
                source_nodes[src_nid] = GraphNode(
                    id=src_nid,
                    type="source",
                    label=src_label,
                    degree=0,
                )

            source_key = f"{src}:{ext_ref}" if ext_ref else src
            edges.append(GraphEdge(
                id=_sm_edge_id(note_id, source_key),
                source=note_id,
                target=src_nid,
                type=EdgeType.source_membership,
                directed=False,
                weight=1.0,
            ))

        return edges, source_nodes

    # ------------------------------------------------------------------
    # Time-range filter
    # ------------------------------------------------------------------

    def _apply_time_range(
        self,
        note_ids: list[str],
        note_map: dict[str, dict],
        req: NoteGraphRequest,
    ) -> list[str]:
        """Filter notes by time range. Maps updated_at → last_modified.

        The focus note stays: a graph without its own center has nothing to
        hang the remaining notes on.
        """
        tr = req.time_range
        if not tr:
            return note_ids

        # Map field name
        field = "last_modified" if req.time_range_field == "updated_at" else "created_at"

        filtered: list[str] = []
        start_naive = self._to_utc_naive(tr.start) if tr.start else None
        end_naive = self._to_utc_naive(tr.end) if tr.end else None
        for nid in note_ids:
            row = note_map.get(nid)
            if not row:
                continue
            if nid == req.center_note_id:
                filtered.append(nid)
                continue
            val = row.get(field)
            if val is None:
                filtered.append(nid)
                continue
            ts_naive = self._to_utc_naive(val)
            if ts_naive is None:
                filtered.append(nid)
                continue

            if start_naive:
                if ts_naive < start_naive:
                    continue
            if end_naive:
                if ts_naive > end_naive:
                    continue
            filtered.append(nid)
        return filtered

    @staticmethod
    def _to_utc_naive(value: str | datetime | None) -> datetime | None:
        """Normalize datetimes to UTC-naive values for consistent comparisons."""
        if value is None:
            return None
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                return None
        if not isinstance(value, datetime):
            return None
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

    def _order_note_ids(self, note_ids: list[str], note_map: dict[str, dict]) -> list[str]:
        """Order note IDs by updated timestamp descending, then ID ascending."""
        def _sort_key(note_id: str) -> tuple[float, str]:
            row = note_map.get(note_id, {})
            ts = self._to_utc_naive(row.get("last_modified"))
            sort_ts = ts.replace(tzinfo=timezone.utc).timestamp() if ts is not None else 0.0
            return (-sort_ts, note_id)

        return sorted(dict.fromkeys(note_ids), key=_sort_key)

    @staticmethod
    def _order_edges(edges: list[GraphEdge]) -> list[GraphEdge]:
        """Order edges deterministically before order-sensitive pruning."""
        return sorted(
            edges,
            key=lambda edge: (edge.type.value, edge.id, edge.source, edge.target),
        )

    # ------------------------------------------------------------------
    # Pruning
    # ------------------------------------------------------------------

    def _apply_pruning(
        self,
        nodes: list[GraphNode],
        edges: list[GraphEdge],
        max_nodes: int,
        max_edges: int,
        max_degree: int,
        truncated: bool,
        truncated_by: list[str],
    ) -> tuple[list[GraphNode], list[GraphEdge], bool, list[str]]:
        """Apply tag, source and global limits after paging the note nodes."""
        truncated_by = list(truncated_by)  # copy

        # Per-type node caps
        note_nodes = [n for n in nodes if n.type == "note"]
        tag_nodes = [n for n in nodes if n.type == "tag"]
        source_nodes = [n for n in nodes if n.type == "source"]

        if len(tag_nodes) > _TAG_CAP:
            tag_nodes = tag_nodes[:_TAG_CAP]
            truncated = True
            if "max_nodes" not in truncated_by:
                truncated_by.append("max_nodes")

        if len(source_nodes) > _SOURCE_CAP:
            source_nodes = source_nodes[:_SOURCE_CAP]
            truncated = True
            if "max_nodes" not in truncated_by:
                truncated_by.append("max_nodes")

        pruned_nodes = note_nodes + tag_nodes + source_nodes

        # Global max_nodes
        if len(pruned_nodes) > max_nodes:
            pruned_nodes = pruned_nodes[:max_nodes]
            truncated = True
            if "max_nodes" not in truncated_by:
                truncated_by.append("max_nodes")

        # Filter edges to only reference present nodes
        node_id_set = {n.id for n in pruned_nodes}
        edges = [e for e in edges if e.source in node_id_set and e.target in node_id_set]

        # Global max_edges: prune in order: tag/source → wikilinks → manual
        if len(edges) > max_edges:
            # Sort by priority (manual last = highest priority to keep)
            _type_priority = {
                EdgeType.tag_membership: 0,
                EdgeType.source_membership: 0,
                EdgeType.backlink: 1,
                EdgeType.wikilink: 1,
                EdgeType.manual: 2,
            }
            edges.sort(key=lambda e: _type_priority.get(e.type, 0), reverse=True)
            edges = edges[:max_edges]
            truncated = True
            if "max_edges" not in truncated_by:
                truncated_by.append("max_edges")

        # Global max_degree enforcement
        degree_count: dict[str, int] = {}
        kept_edges: list[GraphEdge] = []
        for e in edges:
            ds = degree_count.get(e.source, 0)
            dt = degree_count.get(e.target, 0)
            if ds >= max_degree or dt >= max_degree:
                truncated = True
                if "max_degree" not in truncated_by:
                    truncated_by.append("max_degree")
                continue
            degree_count[e.source] = ds + 1
            degree_count[e.target] = dt + 1
            kept_edges.append(e)
        edges = kept_edges

        return pruned_nodes, edges, truncated, truncated_by
