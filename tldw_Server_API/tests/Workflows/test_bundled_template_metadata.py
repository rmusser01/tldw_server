"""Exercise the template metadata endpoints against directory and archive resources."""

import asyncio
import json
import threading
from importlib import resources
from pathlib import Path
from zipfile import Path as ZipPath
from zipfile import ZipFile

import pytest

from tldw_Server_API.app.api.v1.endpoints import workflows


@pytest.mark.asyncio
async def test_bundled_metadata_is_shared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """List and tags should parse each installed template once even during cold concurrent calls."""
    source = resources.files("tldw_Server_API").joinpath("Samples", "Workflows")
    with ZipFile(tmp_path / "samples.zip", "w") as archive:
        for item in source.iterdir():
            if item.name.endswith(".workflow.json"):
                archive.writestr(f"Samples/Workflows/{item.name}", item.read_bytes())

    reads: list[tuple[str, int]] = []
    loop_thread = threading.get_ident()
    original_files = resources.files
    original_read = ZipPath.read_text

    def counted_read(path: ZipPath, *args, **kwargs) -> str:
        reads.append((path.name, threading.get_ident()))
        return original_read(path, *args, **kwargs)

    with ZipFile(tmp_path / "samples.zip") as package:
        monkeypatch.setattr(
            resources,
            "files",
            lambda anchor: ZipPath(package) if anchor == "tldw_Server_API" else original_files(anchor),
        )
        monkeypatch.setattr(ZipPath, "read_text", counted_read)
        listing, tags = await asyncio.gather(
            workflows.list_workflow_templates(None, None), workflows.list_workflow_template_tags()
        )
        by_name = {item["name"]: item for item in listing}
        assert set(by_name) == {"paper_roundup", "pipeline_l1_acp", "pipeline_l2_acp", "pipeline_l3_acp"}  # nosec B101 - pytest packaged files
        assert sorted(name for name, _ in reads) == sorted(item["filename"] for item in listing)  # nosec B101 - pytest one read per file
        assert all(thread != loop_thread for _, thread in reads)  # nosec B101 - pytest worker dispatch
        assert tags == sorted({tag for item in listing for tag in item["tags"]})  # nosec B101 - pytest sorted unique tags
        by_name["paper_roundup"]["tags"].clear()
        (match,) = await workflows.list_workflow_templates("RoUnDuP", "research")
        assert match["title"] == "paper_roundup"  # nosec B101 - pytest title
        assert await workflows.list_workflow_templates("PDF", "Research") == []  # nosec B101 - pytest exact tag filter
        assert await workflows.list_workflow_template_tags() == tags  # nosec B101 - pytest isolated responses
        assert len(reads) == 4  # nosec B101 - pytest warm reads


@pytest.mark.asyncio
async def test_template_edits_and_missing_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refresh replaced files and retain the filename fallback for malformed templates."""
    original_files = resources.files
    monkeypatch.setattr(
        resources, "files", lambda anchor: tmp_path if anchor == "tldw_Server_API" else original_files(anchor)
    )
    folder = tmp_path / "Samples" / "Workflows"
    assert await workflows.list_workflow_templates(None, None) == []  # nosec B101 - pytest missing directory
    folder.mkdir(parents=True)
    assert await workflows.list_workflow_template_tags() == []  # nosec B101 - pytest empty directory
    path = folder / "one.workflow.json"
    path.write_text("{", encoding="utf-8")
    assert await workflows.list_workflow_templates(None, None) == [  # nosec B101 - pytest malformed file fallback
        {"name": "one", "filename": path.name, "title": "one", "tags": []}
    ]
    assert await workflows.list_workflow_template_tags() == []  # nosec B101 - pytest malformed file tags
    replacement = tmp_path / "updated.json"
    replacement.write_text(json.dumps({"name": " New title ", "tags": [" z ", "a", "a", ""]}), encoding="utf-8")
    replacement.replace(path)
    assert await workflows.list_workflow_template_tags() == ["a", "z"]  # nosec B101 - pytest replacement
    (item,) = await workflows.list_workflow_templates("TITLE", "a")
    assert item["title"] == "New title"  # nosec B101 - pytest updated title
    assert item["tags"] == [" z ", "a", "a", ""]  # nosec B101 - pytest original tag order
    path.unlink()
    assert await workflows.list_workflow_templates(None, None) == []  # nosec B101 - pytest deletion
