# app/core/Skills/context_integration.py
#
# Integration helpers for injecting skills context into chat
#
"""
Skills Context Integration
==========================

Provides helpers for integrating skills into the chat system:
- Context injection for system messages
- Skill tool definition for tool-enabled chats
- Skill invocation handling
"""

import asyncio
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from tldw_Server_API.app.core.Context_Integrity.resolver import ContextIntegrityBlocked
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.Skills.skill_executor import (
    SKILL_TOOL_DEFINITION,
    RequestContext,
    SkillExecutor,
)
from tldw_Server_API.app.core.Skills.skills_service import SkillsService


def get_skills_context_text(user_id: int, base_path: Path, db: Any | None = None) -> str:
    """
    Get formatted skills context for injection into system message.

    Args:
        user_id: The user ID
        base_path: Base path for user databases

    Returns:
        Formatted skills context string, or empty string if no skills
    """
    try:
        service = SkillsService(user_id=user_id, base_path=base_path, db=db)
        payload = service.get_context_payload()
        return payload.get("context_text", "")
    except Exception as e:
        logger.warning(f"Failed to get skills context for user {user_id}: {e}")
        return ""


async def get_skills_context_text_async(user_id: int, base_path: Path, db: Any | None = None) -> str:
    """
    Async variant of get_skills_context_text for request handlers.

    Uses the service's thread-offloaded context loading path so chat endpoints do
    not perform filesystem scans directly on the event loop.
    """
    try:
        service = await asyncio.to_thread(SkillsService, user_id=user_id, base_path=base_path, db=db)
        payload = await service.get_context_payload_async()
        return payload.get("context_text", "")
    except Exception as e:
        logger.warning(f"Failed to get skills context for user {user_id}: {e}")
        return ""


def build_system_message_with_skills(
    base_system_message: Optional[str],
    user_id: int,
    base_path: Path,
    db: Any | None = None,
) -> str:
    """
    Build a system message that includes available skills.

    Args:
        base_system_message: The original system message (can be None)
        user_id: The user ID
        base_path: Base path for user databases

    Returns:
        System message with skills context appended
    """
    skills_context = get_skills_context_text(user_id, base_path, db=db)

    parts = []
    if base_system_message:
        parts.append(base_system_message)
    if skills_context:
        parts.append(skills_context)

    return "\n\n".join(parts) if parts else ""


async def build_system_message_with_skills_async(
    base_system_message: Optional[str],
    user_id: int,
    base_path: Path,
    db: Any | None = None,
) -> str:
    """Async variant of build_system_message_with_skills."""
    skills_context = await get_skills_context_text_async(user_id, base_path, db=db)

    parts = []
    if base_system_message:
        parts.append(base_system_message)
    if skills_context:
        parts.append(skills_context)

    return "\n\n".join(parts) if parts else ""


def get_skill_tool_definition() -> dict[str, Any]:
    """
    Get the Skill tool definition for tool-enabled chats.

    Returns:
        Tool definition dict in OpenAI function calling format
    """
    return SKILL_TOOL_DEFINITION


async def handle_skill_tool_call(
    skill_name: str,
    args: str,
    user_id: int,
    base_path: Path,
    db: Any | None = None,
    request_context: RequestContext | None = None,
) -> dict[str, Any]:
    """
    Handle a Skill tool invocation from the LLM.

    Args:
        skill_name: The skill to execute
        args: Arguments for the skill
        user_id: The user ID
        base_path: Base path for user databases

    Returns:
        Result dict with rendered prompt and metadata
    """
    from tldw_Server_API.app.core.Skills.exceptions import SkillNotFoundError, SkillsError, SkillToolBudgetExceeded

    try:
        # The registry lookup gets its own operation, so its checkout is returned before a
        # forked skill's LLM call, whatever operation the caller holds. The service's setup
        # (4 table statements) runs off the event loop, like the lookup itself.
        with chacha_operation(independent=True):
            service = await asyncio.to_thread(SkillsService, user_id=user_id, base_path=base_path, db=db)
            skill_data = await service.get_skill(skill_name)
            # Discovery can be stale. Require both the verified file and the
            # current registry revision to permit this model invocation.
            denied = {"success": False, "error": "skill_not_invocable"}
            if skill_data.get("disable_model_invocation") or not skill_data.get("user_invocable", True):
                return denied
            try:
                metadata = await service.get_model_visible_skill_metadata(skill_name)
            except SkillNotFoundError:
                return denied
            if metadata.version != skill_data["version"]:
                return denied

        executor = SkillExecutor()
        result = await executor.execute(
            skill_data=skill_data,
            arguments=args or "",
            context=request_context,
        )

        return {
            "success": True,
            "skill_name": result.skill_name,
            "rendered_prompt": result.rendered_prompt,
            "allowed_tools": result.allowed_tools,
            "model_override": result.model_override,
            "execution_mode": result.execution_mode,
            "fork_output": result.fork_output,
        }
    except SkillNotFoundError:
        logger.warning(f"Skill not found: {skill_name}")
        return {
            "success": False,
            "error": f"Skill '{skill_name}' not found",
        }
    except ContextIntegrityBlocked:
        logger.warning("Blocked quarantined skill invocation: {}", skill_name)
        return {
            "success": False,
            "error": "context_integrity_blocked",
        }
    except SkillToolBudgetExceeded as exc:
        return {"success": False, "error": exc.code}
    except SkillsError:
        logger.error("Error executing skill '{}'", skill_name)
        return {
            "success": False,
            "error": "skill_execution_failed",
        }


def add_skill_tool_to_tools_list(
    tools: Optional[list[dict[str, Any]]],
    user_id: int,
    base_path: Path,
    db: Any | None = None,
) -> list[dict[str, Any]]:
    """
    Add the Skill tool to a tools list if the user has skills.

    Args:
        tools: Existing tools list (can be None)
        user_id: The user ID
        base_path: Base path for user databases

    Returns:
        Tools list with Skill tool added (if user has skills)
    """
    result = list(tools) if tools else []

    # Check if user has any skills
    try:
        service = SkillsService(user_id=user_id, base_path=base_path, db=db)
        skills = service.get_context_payload().get("available_skills", [])
        if skills:
            # Add Skill tool if not already present
            skill_tool = get_skill_tool_definition()
            tool_names = []
            for tool in result:
                if not isinstance(tool, dict):
                    continue
                func = tool.get("function")
                if isinstance(func, dict) and func.get("name"):
                    tool_names.append(func.get("name"))
                elif tool.get("name"):
                    tool_names.append(tool.get("name"))
            if "Skill" not in tool_names:
                result.append(skill_tool)
    except Exception as e:
        logger.warning(f"Failed to check skills for user {user_id}: {e}")

    return result


async def add_skill_tool_to_tools_list_async(
    tools: Optional[list[dict[str, Any]]],
    user_id: int,
    base_path: Path,
    db: Any | None = None,
) -> list[dict[str, Any]]:
    """Async variant of add_skill_tool_to_tools_list."""
    result = list(tools) if tools else []

    try:
        service = await asyncio.to_thread(SkillsService, user_id=user_id, base_path=base_path, db=db)
        skills = (await service.get_context_payload_async()).get("available_skills", [])
        if skills:
            skill_tool = get_skill_tool_definition()
            tool_names = []
            for tool in result:
                if not isinstance(tool, dict):
                    continue
                func = tool.get("function")
                if isinstance(func, dict) and func.get("name"):
                    tool_names.append(func.get("name"))
                elif tool.get("name"):
                    tool_names.append(tool.get("name"))
            if "Skill" not in tool_names:
                result.append(skill_tool)
    except Exception as e:
        logger.warning(f"Failed to check skills for user {user_id}: {e}")

    return result


#
# End of context_integration.py
#######################################################################################################################
