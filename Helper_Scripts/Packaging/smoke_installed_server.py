"""Exercise the normal installed server wheel from a scratch working directory."""

from __future__ import annotations

import os
import secrets
from contextlib import chdir
from importlib import import_module
from importlib.metadata import Distribution, distribution
from pathlib import Path
from tempfile import TemporaryDirectory

# These imports cross package boundaries used by startup, OCR and background jobs.
REQUIRED_IMPORTS = (
    "tldw_Server_API.app.main",
    "tldw_Server_API.app.core.Logging.system_log_buffer",
    "tldw_Server_API.app.core.Logging.access_log_middleware",
    "tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.registry",
    "tldw_Server_API.app.core.Prototype_Workspaces.service",
    "tldw_Server_API.app.core.Embeddings.services.jobs_worker",
    "tldw_Server_API.app.core.Scheduler.handlers.workflows",
    "tldw_Server_API.app.core.Slides.visual_style_packs",
    "tldw_Server_API.app.core.Slides.visual_style_resolver",
    "mcp_unified",
    "tldw_profile_core",
)


def check_slide_styles(dist: Distribution, files: set[str]) -> None:
    """Check every registered stylesheet and render a style from the installed package."""
    from tldw_Server_API.app.core.Slides.visual_style_packs import (
        list_visual_style_packs,
        render_pack_custom_css,
    )
    from tldw_Server_API.app.core.Slides.visual_style_resolver import (
        resolve_builtin_visual_style,
    )

    for pack in list_visual_style_packs():
        path = f"tldw_Server_API/app/core/Slides/style_packs/{pack.pack_id}.css"
        if path not in files or not Path(dist.locate_file(path)).read_text(encoding="utf-8").strip():
            raise RuntimeError(f"Missing or empty slide stylesheet in server wheel: {path}")

    resolved = resolve_builtin_visual_style("notebooklm-blueprint")
    resolved_css = (resolved.appearance.get("custom_css") or "") if resolved is not None else ""
    if (
        '.reveal[data-style-pack="technical_grid"] .slides section' not in resolved_css
        or "--visual-style-pack: technical_grid;" not in resolved_css
    ):
        raise RuntimeError("Installed built-in slide style did not resolve its pack CSS and token block")

    css = render_pack_custom_css(
        style_id="notebooklm-blueprint", pack_id="technical_grid", token_overrides={"accent": "#123456"}
    )
    if '.reveal[data-style-pack="technical_grid"] .slides section' not in css or "--accent: #123456;" not in css:
        raise RuntimeError("Installed slide style did not render its grid rules and token overrides")


def main() -> None:
    """Check installed origins, exclusions, and the schemas used by both services."""
    dist = distribution("tldw-server")
    files = set(map(str, dist.files or ()))
    excluded = sorted(
        path
        for path in files
        if "tests" in Path(path).parts
        or path.startswith(
            (
                "tldw_Server_API/models/",
                "tldw_Server_API/app/core/Ingestion_Media_Processing/Audio/models/",
            )
        )
    )
    if excluded:
        raise RuntimeError(f"Unexpected test or model files in server wheel: {excluded[:10]}")
    # SQLite uses triggers and FTS SQL. PostgreSQL translates the schema and
    # indexes and additionally uses the chunking-templates migration.
    migrations = (
        "001_prompt_studio_schema.sql",
        "002_prompt_studio_indexes.sql",
        "003_prompt_studio_iterations.sql",
        "003_prompt_studio_triggers.sql",
        "004_prompt_studio_fts.sql",
        "005_add_chunking_templates.sql",
        "006_prompt_studio_structured_prompts.sql",
    )
    for name in migrations:
        path = f"tldw_Server_API/app/core/DB_Management/migrations/{name}"
        if path not in files or not Path(dist.locate_file(path)).read_text(encoding="utf-8").strip():
            raise RuntimeError(f"Missing Prompt Studio migration in server wheel: {name}")

    for name in REQUIRED_IMPORTS:
        module = import_module(name)
        if Path(module.__file__).relative_to(dist.locate_file("")).as_posix() not in files:
            raise RuntimeError(f"{name} was imported from outside the installed server wheel")

    check_slide_styles(dist, files)

    from tldw_Server_API.app.core.DB_Management.codegraph.repository import CodeGraphRepository
    from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase

    studio = PromptStudioDatabase(Path("studio.db"), "wheel")
    try:
        schema_names = {row[0] for row in studio.get_connection().execute("SELECT name FROM sqlite_master")}
        required = {"idx_ps_projects_user", "prompt_studio_projects_fts", "prompt_studio_optimization_iterations"}
        if missing := required - schema_names:
            raise RuntimeError(f"Fresh Prompt Studio database is missing schema objects: {sorted(missing)}")
        project = studio.create_project("wheel smoke", user_id="1")
        if [p["id"] for p in studio.list_projects(user_id="1")["projects"]] != [project["id"]]:
            raise RuntimeError("Fresh Prompt Studio database could not list its first project")
    finally:
        studio.close_connection()
    graph = CodeGraphRepository(Path("graph.db"))
    graph.initialize()
    if graph.counts()["nodes"] != 0:
        raise RuntimeError("Expected an empty CodeGraph database")

    # The extra -- forwards --help to the packaged audio helper through the installed CLI.
    from tldw_Server_API.cli.evals_cli import main as evals_cli

    result = evals_cli.main(
        args=["watchlists", "audio-smoke", "--", "--help"], prog_name="tldw-evals", standalone_mode=False
    )
    if result not in (None, 0):
        raise RuntimeError(f"Installed Watchlists audio smoke command returned {result}")


if __name__ == "__main__":
    with TemporaryDirectory() as scratch, chdir(scratch):
        os.environ.update(
            AUTH_MODE="single_user",
            SINGLE_USER_API_KEY=secrets.token_hex(32),
            USER_DB_BASE_DIR=str(Path(scratch) / "users"),
            DATABASE_URL=f"sqlite:///{scratch}/auth.db",
        )
        main()
