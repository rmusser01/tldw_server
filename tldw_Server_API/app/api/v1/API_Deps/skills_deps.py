"""FastAPI dependency providing the per-user SkillsService."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import Depends, HTTPException, status

import tldw_Server_API.app.core.Skills.skills_service as _skills_service
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import CurrentPrincipal
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

_SKILLS_SERVICE_ATTRIBUTE = "_tldw_skills_service"


async def get_skills_service(
    principal: CurrentPrincipal,
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> SkillsService:
    """
    FastAPI dependency to get the SkillsService instance for the identified user.
    """
    if not isinstance(principal.user_id, int):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User identification failed for Skills service.",
        )

    user_id = principal.user_id
    user_base_dir = await asyncio.to_thread(DatabasePaths.get_user_base_directory, user_id)

    return await asyncio.to_thread(_get_cached_skills_service, user_id, user_base_dir, chacha_db)


def _get_cached_skills_service(
    user_id: int,
    base_path: Path,
    db: CharactersRAGDB,
) -> SkillsService:
    """Reuse service state without extending the owning database's lifetime."""
    cached = getattr(db, _SKILLS_SERVICE_ATTRIBUTE, None)
    if (
        isinstance(cached, _skills_service.SkillsService)
        and cached.user_id == user_id
        and cached.base_path == Path(base_path)
    ):
        return cached
    service = _skills_service.SkillsService(user_id=user_id, base_path=base_path, db=db)
    setattr(db, _SKILLS_SERVICE_ATTRIBUTE, service)
    return service
