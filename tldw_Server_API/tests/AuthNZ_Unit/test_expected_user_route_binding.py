"""Scope-bound routes retain their expected-user guard as the first dependency."""


from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import (
    character_chat_sessions,
    character_messages,
    chat,
    persona,
    rag_unified,
    research,
    service_prompts,
    sharing,
    workspaces,
)
from tldw_Server_API.app.api.v1.endpoints.media import add as media_add
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes


def test_expected_user_guard_is_bound_only_to_scope_bound_routes() -> None:
    """Reject missing, misplaced or unexpectedly broadened identity guards."""
    guarded_routes: set[tuple[str, str, str]] = set()

    for router_name, router in (
        ("character-chat-sessions", character_chat_sessions.router),
        ("character-messages", character_messages.router),
        ("chat", chat.router),
        ("persona", persona.router),
        ("rag", rag_unified.router),
        ("research", research.router),
        ("service-prompts", service_prompts.router),
        ("media-add", media_add.router),
        ("workspaces", workspaces.router),
        ("sharing", sharing.router),
    ):
        for route in iter_served_routes(router.routes):
            if route.dependant is None:
                continue
            dependencies = {dependency.call for dependency in route.dependant.dependencies}
            if auth_deps.require_expected_user not in dependencies:
                continue
            assert route.dependant.dependencies[0].call is auth_deps.require_expected_user
            for method in route.methods:
                guarded_routes.add((router_name, method, route.path))

    assert guarded_routes == {
        ("sharing", "POST", "/sharing/shared-with-me/{share_id}/clone"),
        ("sharing", "GET", "/sharing/shared-with-me/{share_id}/clone/{operation_id}"),
        ("character-chat-sessions", "POST", "/"),
        ("character-chat-sessions", "POST", "/workspace-startup"),
        # A local chat is saved to the account the user saw when they asked for it (D7 P8).
        ("character-chat-sessions", "POST", "/import"),
        # da0f1cd3a3 (reviewed history selection) scope-binds session reads,
        # settings and the history capture routes.
        ("character-chat-sessions", "GET", "/{chat_id}"),
        ("character-chat-sessions", "GET", "/{chat_id}/settings"),
        ("character-chat-sessions", "PUT", "/{chat_id}/settings"),
        ("character-messages", "POST", "/chats/{chat_id}/messages"),
        ("character-messages", "POST", "/chats/{chat_id}/roleplay/messages"),
        ("character-messages", "GET", "/chats/{chat_id}/messages"),
        ("character-messages", "GET", "/chats/{chat_id}/messages/{message_id}/attachments/{position}"),
        ("character-messages", "GET", "/messages/{message_id}"),
        ("character-messages", "PUT", "/messages/{message_id}"),
        ("character-messages", "DELETE", "/messages/{message_id}"),
        ("character-messages", "GET", "/chats/{chat_id}/messages/search"),
        ("chat", "POST", "/completions"),
        ("chat", "POST", "/completions/media/{media_analysis_id:int}"),
        ("chat", "POST", "/conversations/{conversation_id}/history/selection"),
        ("chat", "POST", "/conversations/{conversation_id}/history/legacy-projection"),
        ("persona", "PATCH", "/profiles/{persona_id}"),
        ("persona", "GET", "/profiles/{persona_id}/voice-commands"),
        ("persona", "GET", "/profiles/{persona_id}/connections"),
        ("persona", "GET", "/catalog"),
        ("rag", "POST", "/api/v1/rag/search"),
        ("research", "POST", "/websearch"),
        ("service-prompts", "DELETE", "/service-prompts/{definition_id}"),
        ("service-prompts", "GET", "/service-prompts"),
        ("service-prompts", "GET", "/service-prompts/{definition_id}"),
        ("service-prompts", "PUT", "/service-prompts/{definition_id}"),
        ("media-add", "POST", "/add"),
        ("workspaces", "GET", "/"),
        ("workspaces", "GET", "/{workspace_id}/context"),
        ("workspaces", "GET", "/{workspace_id}"),
        ("workspaces", "PATCH", "/{workspace_id}"),
        ("workspaces", "DELETE", "/{workspace_id}"),
        ("workspaces", "GET", "/{workspace_id}/deletion-status"),
        ("workspaces", "GET", "/{workspace_id}/notes"),
        ("workspaces", "GET", "/{workspace_id}/capabilities"),
        ("workspaces", "GET", "/{workspace_id}/sources"),
        ("workspaces", "GET", "/{workspace_id}/sources/status"),
        ("workspaces", "GET", "/{workspace_id}/artifacts"),
        ("workspaces", "POST", "/{workspace_id}/notes"),
        ("workspaces", "PUT", "/{workspace_id}/notes/{note_id}"),
        ("workspaces", "DELETE", "/{workspace_id}/notes/{note_id}"),
        ("workspaces", "GET", "/{workspace_id}/sources/{source_id}/preview"),
        ("workspaces", "POST", "/{workspace_id}/artifacts"),
        ("workspaces", "PUT", "/{workspace_id}/artifacts/{artifact_id}"),
    }
