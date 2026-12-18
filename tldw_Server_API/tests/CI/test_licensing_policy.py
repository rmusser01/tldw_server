from __future__ import annotations

import json
import os
import re
import shutil

# Git is used only with fixed local inventory arguments.
import subprocess  # nosec B404
from hashlib import sha256
from pathlib import Path

import pytest
import tomllib

LICENSE_DIGESTS = {
    "LICENSES/PolyForm-Perimeter-1.0.1.txt": "5c7a5ccd847fcc285dda039e511ba013693fe979dfc5faee47f6fb59c7add337",
    "LICENSES/PolyForm-Countdown-1.0.0-template.txt": "eebf8d02412aa89d3d82fabdf6c67dfef04067e79f3f42d102a770c73590f2bf",
    "LICENSES/GPL-3.0-only.txt": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    "LICENSES/AGPL-3.0-only.txt": "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0",
    "LICENSES/Apache-2.0.txt": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
PROTECTED_PATHS = [
    "admin-ui/**",
    "apps/tldw-frontend/**",
    "apps/extension/**",
    "apps/packages/ui/**",
]
PROTECTED_PACKAGES = [
    "admin-ui",
    "apps/tldw-frontend",
    "apps/extension",
    "apps/packages/ui",
]


@pytest.mark.unit
@pytest.mark.parametrize(
    "version,plan,task",
    [
        (
            "0.1.43",
            "2026-09-20-release-0.1.43-plan.md",
            "task-13263 - Prepare-the-0.1.43-release-with-all-changes-since-v0.1.42.md",
        ),
        (
            "0.1.44",
            "2026-09-27-release-0.1.44-plan.md",
            "task-13264 - Prepare-0.1.44-release-with-all-changes-since-v0.1.43-and-land-prior-closure-records.md",
        ),
        (
            "0.1.45",
            "2026-09-27-release-0.1.45-plan.md",
            "task-13388 - Prepare-the-0.1.45-release-with-the-dev-changes-since-0.1.44.md",
        ),
        (
            "0.1.48",
            "2026-12-18-release-0.1.48-plan.md",
            "task-16557 - Prepare-the-0.1.48-dev-to-main-promotion-candidate.md",
        ),
    ],
)
def test_release_candidate_authorities_agree_on_protected_source(version: str, plan: str, task: str) -> None:
    """Human release instructions must identify the same source as the legal record."""
    record = json.loads(_read(f"LICENSES/releases/{version}/release.json"))
    authorities = [
        f"Docs/Development/releases/{version}-change-inventory.md",
        f"Docs/superpowers/plans/{plan}",
        f"backlog/tasks/{task}",
    ]
    for path in authorities:
        text = _read(path)
        assert re.findall(r"^Protected source: `([0-9a-f]{40})`\.$", text, re.MULTILINE) == [
            record["protected_source_revision"]
        ], path
        assert re.findall(r"^Protected manifest SHA-256: `([0-9a-f]{64})`\.$", text, re.MULTILINE) == [
            record["protected_file_manifest"]["sha256"]
        ], path


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def test_verbatim_license_corpus_matches_reviewed_upstream_bytes() -> None:
    for path, expected_digest in LICENSE_DIGESTS.items():
        actual_digest = sha256(Path(path).read_bytes()).hexdigest()
        assert actual_digest == expected_digest, path


def test_root_license_maps_only_the_approved_protected_paths() -> None:
    text = _read("LICENSE")
    protected_section = text.split("## Protected Frontend Material", 1)[1].split("\n## ", 1)[0]
    protected_paths = [
        line.removeprefix("- `").removesuffix("`") for line in protected_section.splitlines() if line.startswith("- ")
    ]
    assert protected_paths == PROTECTED_PATHS
    assert "PolyForm Perimeter License 1.0.1" in text
    assert "GPL-3.0-only" in text
    assert "Apache-2.0" in text
    assert "previously public" in text
    assert "No trademark rights are granted" in text


def test_historical_record_preserves_public_refs_and_prior_grants() -> None:
    record = json.loads(_read("LICENSES/history/pre-source-available.json"))
    assert record["schema_version"] == 1
    assert record["recorded_on"] == "2026-07-21"
    assert record["repository"] == "https://github.com/rmusser01/tldw_server"
    assert record["public_refs"]["refs/heads/main"] == "7a23be3202e360f2d8e7cfe208e13ba406cf0507"
    assert record["public_refs"]["refs/heads/dev"] == "29acaca8c781213e27b12066372df13855e2e7a6"
    assert record["public_refs"]["refs/pull/2727/head"] == "e8bcc4c8b705df50a5f7e6299335ba8001ff4811"
    assert record["prior_grants_preserved"] is True
    assert record["ref_snapshot_is_exhaustive"] is False


def test_countdown_template_is_not_misrepresented_as_an_active_grant() -> None:
    readme = _read("LICENSES/releases/README.md")
    assert "No protected frontend release may be published" in readme
    assert "completed release-specific Countdown grant" in readme
    template = _read("LICENSES/PolyForm-Countdown-1.0.0-template.txt")
    assert "{start date}" in template
    assert "{Copy the scheduled license terms here.}" in template


def test_release_0_1_42_has_completed_source_record() -> None:
    release_dir = Path("LICENSES/releases/0.1.42")
    record = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))

    assert record["schema_version"] == 1
    assert record["release_id"] == "0.1.42"
    assert record["product_version"] == "0.1.42"
    assert record["repository"] == "https://github.com/rmusser01/tldw_server"
    assert record["protected_source_revision"] == "bba4b8c8a8baf02ce2b6a5f2a544052aa0ed2c5f"
    assert record["release_date"] == "2026-09-10"
    assert record["countdown_start"] == "2028-09-10T12:00:00Z"
    assert record["protected_paths"] == PROTECTED_PATHS
    assert record["initial_license"] == {
        "name": "PolyForm Perimeter License 1.0.1",
        "path": "LICENSES/PolyForm-Perimeter-1.0.1.txt",
    }
    assert record["countdown_grant"] == {
        "additional_license": "AGPL-3.0-only",
        "path": "LICENSES/releases/0.1.42/PolyForm-Countdown-1.0.0.txt",
    }
    assert record["artifact_verification"]["protected_source_snapshot"] == {
        "manifest": "LICENSES/releases/0.1.42/protected-files.sha256",
        "result": "verified",
        "source_revision": "bba4b8c8a8baf02ce2b6a5f2a544052aa0ed2c5f",
    }
    assert record["artifact_verification"]["protected_binaries"] == {
        "published": False,
        "artifacts": [],
    }
    assert record["human_review_required"] is True

    grant = (release_dir / "PolyForm-Countdown-1.0.0.txt").read_text(encoding="utf-8")
    expected_grant = (
        _read("LICENSES/PolyForm-Countdown-1.0.0-template.txt")
        .replace(
            "{start date}",
            "2028-09-10",
        )
        .replace(
            "{Copy the scheduled license terms here.}",
            _read("LICENSES/AGPL-3.0-only.txt").rstrip(),
        )
    )
    assert grant == expected_grant

    manifest_path = release_dir / "protected-files.sha256"
    manifest_bytes = manifest_path.read_bytes()
    assert sha256(manifest_bytes).hexdigest() == record["protected_file_manifest"]["sha256"]
    assert record["protected_file_manifest"]["path"] == str(manifest_path)

    entries = {}
    for line in manifest_bytes.decode("utf-8").splitlines():
        digest, path = line.split("  ", 1)
        assert len(digest) == 64
        assert path not in entries
        entries[path] = digest

    # Published grants describe immutable source, not every future checkout.
    # Pin the reviewed manifest bytes so later development cannot rewrite 0.1.42.
    assert sha256(manifest_bytes).hexdigest() == ("e38f39788bdbf6ee691a27cc91357e0d92a6b21a47355d745409938ea6e66f76")
    assert len(entries) == 7117
    assert all(any(path.startswith(package + "/") for package in PROTECTED_PACKAGES) for path in entries)


def test_protected_packages_use_local_license_notices() -> None:
    for package in PROTECTED_PACKAGES:
        manifest = json.loads(_read(f"{package}/package.json"))
        assert manifest["license"] == "SEE LICENSE IN LICENSE"
        notice = _read(f"{package}/LICENSE")
        normalized_notice = " ".join(notice.split())
        assert "PolyForm Perimeter License 1.0.1" in notice
        assert (
            "Repository-authored code, tests, build definitions, and original assets in this package"
            in normalized_notice
        )
        assert "Markdown documentation in this package remains GPL-3.0-only" in normalized_notice
        assert "Repository-authored material in this package" not in normalized_notice
        assert "Required Notice:" in notice
        assert "LICENSES/releases" in notice
        assert "No trademark rights are granted" in notice


def test_public_copy_distinguishes_server_and_frontend_terms() -> None:
    root_readme = _read("README.md")
    extension_readme = _read("apps/extension/README.md")
    landing = _read("apps/tldw-frontend/components/landing/LandingLayout.tsx")
    contributing = _read("CONTRIBUTING.md")

    assert "Frontend: source-available" in root_readme
    assert "Server: GPL-3.0-only" in root_readme
    assert "source-available under PolyForm Perimeter 1.0.1" in extension_readme
    assert "Frontend source-available" in landing
    assert "Temporary licensing contribution gate" in contributing
    assert "apps/packages/ui/**" in contributing
    assert "Open source under GPL v2.0" not in landing


def test_extension_contribution_copy_obeys_temporary_gate() -> None:
    extension_readme = _read("apps/extension/README.md")
    assert "extension code contributions are temporarily paused" in extension_readme
    assert "Contributions are welcome! Please open an issue or PR." not in extension_readme


def test_landing_links_to_current_repository() -> None:
    landing = _read("apps/tldw-frontend/components/landing/LandingLayout.tsx")
    links = _read("apps/tldw-frontend/components/landing/links.ts")  # the URLs live here since TASK-15788
    assert 'export const repositoryUrl = "https://github.com/rmusser01/tldw_server"' in links
    assert "href={repositoryUrl}" in landing
    for text in (landing, links):
        assert "https://github.com/rmusser01/tldw\"" not in text


def test_contributing_links_to_current_issue_tracker() -> None:
    contributing = _read("CONTRIBUTING.md")
    assert "https://github.com/rmusser01/tldw_server/issues" in contributing
    assert "https://github.com/rmusser01/tldw/issues" not in contributing


def test_third_party_notices_preserve_frontend_upstream_terms() -> None:
    notices = _read("THIRD_PARTY_NOTICES.txt")
    assert "Host project: multi-license; see LICENSE" in notices
    assert "apps/packages/ui/src/Licenses/Page-Assist-LICENCE" in notices
    assert "apps/extension/public/pdf.worker.min.mjs" in notices


def test_current_release_source_record_is_consistent() -> None:
    version = tomllib.loads(_read("pyproject.toml"))["project"]["version"]
    release_dir = Path("LICENSES/releases") / version
    record = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))
    assert record["release_id"] == record["product_version"] == version
    assert record["protected_paths"] == PROTECTED_PATHS
    assert record["human_review_required"] is True
    assert record["artifact_verification"]["protected_binaries"] == {"published": False, "artifacts": []}
    snapshot = record["artifact_verification"]["protected_source_snapshot"]
    assert snapshot["source_revision"] == record["protected_source_revision"]
    assert len(snapshot["source_revision"]) == 40
    assert snapshot["result"] == "verified"
    manifest_path = release_dir / "protected-files.sha256"
    assert snapshot["manifest"] == record["protected_file_manifest"]["path"] == str(manifest_path)
    manifest = manifest_path.read_bytes()
    assert sha256(manifest).hexdigest() == record["protected_file_manifest"]["sha256"]
    entries = {}
    for line in manifest.decode().splitlines():
        digest, path = line.split("  ", 1)
        assert path not in entries
        entries[path] = digest
    # Development may advance without rewriting an immutable release record.
    # The release plan explicitly enables checkout equality when cutting a release.
    if os.environ.get("TLDW_VERIFY_RELEASE_SOURCE") == "1":
        git = shutil.which("git")
        assert git is not None
        tracked = subprocess.run(  # nosec B603
            [git, "ls-files", "-s", "-z", "--", *PROTECTED_PACKAGES], check=True, capture_output=True
        ).stdout
        modes = {}
        for row in tracked.split(b"\0"):
            if row:
                metadata, path = row.split(b"\t", 1)
                modes[os.fsdecode(path)] = metadata.split(b" ", 1)[0]
        assert set(entries) == set(modes)
        for path, mode in modes.items():
            content = os.fsencode(os.readlink(path)) if mode == b"120000" else Path(path).read_bytes()
            assert sha256(content).hexdigest() == entries[path], path
    for path, digest in record["legal_file_digests"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest, path
    assert record["countdown_start"] == (
        str(int(record["release_date"][:4]) + 2) + record["release_date"][4:] + "T12:00:00Z"
    )
    grant_path = release_dir / "PolyForm-Countdown-1.0.0.txt"
    expected_grant = (
        _read("LICENSES/PolyForm-Countdown-1.0.0-template.txt")
        .replace("{start date}", record["countdown_start"][:10])
        .replace("{Copy the scheduled license terms here.}", _read("LICENSES/AGPL-3.0-only.txt").rstrip())
    )
    assert grant_path.read_text(encoding="utf-8") == expected_grant
