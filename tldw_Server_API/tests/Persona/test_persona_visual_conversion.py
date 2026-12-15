"""Transparent media must pass the real bounded decoder and alpha checks."""

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Persona.visual_service import PersonaVisualService, PersonaVisualServiceError

pytestmark = pytest.mark.unit


@pytest.fixture
def green_clip(tmp_path: Path) -> Path:
    """Create a tiny local video with a solid green background and red subject."""
    from tldw_Server_API.app.core.Persona.visual_media import visual_conversion_blockers

    ffmpeg = shutil.which("ffmpeg")
    blockers = visual_conversion_blockers()
    if not ffmpeg or blockers:
        pytest.skip(f"local VP9-alpha media tools unavailable: {', '.join(blockers)}")
    path = tmp_path / "green.webm"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x00ff00:s=48x48:r=10:d=1",
            "-vf",
            "drawbox=x=14:y=14:w=20:h=20:color=red:t=fill",
            "-c:v",
            "libvpx-vp9",
            "-an",
            str(path),
        ],
        check=True,
        timeout=15,
    )
    return path


def test_green_screen_conversion_produces_silent_true_alpha_and_png(
    green_clip: Path,
    tmp_path: Path,
) -> None:
    """Real media decodes with both transparent and visible pixels."""
    from tldw_Server_API.app.core.Persona import visual_media

    proposal = visual_media.inspect_visual_source(green_clip)
    assert proposal["confidence"] >= 0.8
    color = bytes.fromhex(proposal["controls"].key_color[1:])
    assert color[1] > 220 and color[0] < 25 and color[2] < 25
    assert len(proposal["sample_timestamps_ms"]) == 5
    video = tmp_path / "output.webm"
    still = tmp_path / "still.png"
    metadata = visual_media.convert_visual_source(green_clip, video, still, proposal["controls"])
    assert 20 < metadata.width == metadata.height <= 48
    with Image.open(still) as image:
        assert image.format == "PNG"
        assert image.n_frames == 1
        assert image.getchannel("A").getextrema() == (0, 255)


def test_video_validation_rejects_opaque_clip(green_clip: Path) -> None:
    """VP9 alone does not qualify an output as a transparent clip."""
    from tldw_Server_API.app.core.Persona import visual_media

    with pytest.raises(visual_media.VisualMediaError, match="alpha"):
        visual_media.validate_persona_video_output(green_clip)


def test_native_video_requires_webm_container(green_clip: Path, tmp_path: Path) -> None:
    """A clip remuxed into the broader Matroska format is only a conversion source."""
    from tldw_Server_API.app.core.Persona import visual_media

    webm, still = tmp_path / "clip.webm", tmp_path / "still.png"
    visual_media.convert_visual_source(green_clip, webm, still, visual_media.VisualConversionControls())
    matroska = tmp_path / "remux.mkv"
    subprocess.run(
        [shutil.which("ffmpeg"), "-v", "error", "-i", str(webm), "-c", "copy", str(matroska)],
        check=True,
        timeout=15,
    )
    assert visual_media.inspect_video(matroska).codec == "vp9"
    with pytest.raises(visual_media.VisualMediaError, match="webm"):
        visual_media.validate_persona_video_output(matroska)


def test_confident_proposal_crops_to_union_and_scales_within_video_canvas() -> None:
    """Keep sampled subject motion and a transparent margin in the proposed crop."""
    from tldw_Server_API.app.core.Persona import visual_media

    samples = []
    for x in (460, 920):
        image = Image.new("RGB", (1920, 900), "#00ff00")
        ImageDraw.Draw(image).rectangle((x, 240, x + 560, 700), fill="#c90000")
        samples.append(image)
    proposal = visual_media.propose_visual_controls(samples)
    controls = proposal["controls"]
    assert not proposal["requires_manual_confirmation"]
    assert 0 < controls.crop_x < 460 / 1920
    assert 1480 / 1920 < controls.crop_x + controls.crop_width < 1
    assert 0 < controls.crop_y < 240 / 900
    assert 700 / 900 < controls.crop_y + controls.crop_height < 1
    assert 0.7 < controls.baseline < 1
    assert controls.scale < 1
    assert 1920 * controls.crop_width * controls.scale <= 1024


def test_low_consensus_border_requires_manual_confirmation() -> None:
    """A mixed background cannot pass as a high-confidence proposal."""
    from tldw_Server_API.app.core.Persona import visual_media

    samples = [Image.new("RGB", (12, 12), color) for color in ("red", "blue", "green", "orange", "purple")]
    proposal = visual_media.propose_visual_controls(samples)
    assert proposal["requires_manual_confirmation"] is True


@pytest.mark.parametrize("options", [{"scale": float("nan")}, {"crop_x": 0.8, "crop_width": 0.5}])
def test_invalid_conversion_controls_fail_before_encoding(options: dict) -> None:
    """Controls cannot construct an invalid or unbounded filter graph."""
    from tldw_Server_API.app.core.Persona import visual_media

    with pytest.raises(ValueError):
        visual_media.VisualConversionControls(**options)


def test_reviewed_video_activation_reuses_media_validation_and_rechecks_bytes(
    green_clip: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exact review avoids repeat decoding without trusting changed clips."""
    from tldw_Server_API.app.core.Persona import visual_media, visual_service
    from tldw_Server_API.app.core.Persona.visuals import VISUAL_STATE_IDS

    monkeypatch.setattr(DatabasePaths, "get_user_persona_visuals_dir", lambda _: tmp_path / "assets")
    video, still = tmp_path / "verified.webm", tmp_path / "still.png"
    visual_media.convert_visual_source(green_clip, video, still, visual_media.VisualConversionControls())
    db = CharactersRAGDB(tmp_path / "video.sqlite", "video-service")
    service = PersonaVisualService(db)
    persona = db.create_persona_profile({"user_id": "owner", "name": "Video Persona"})
    try:
        pack = db.create_persona_visual_pack(
            persona_id=persona,
            user_id="owner",
            title="Video",
            renderer_type="video_clips",
        )
        asset = service.create_video_asset_from_file(
            persona_id=persona,
            user_id="owner",
            pack_id=pack["id"],
            source=video,
        )
        with pytest.raises(PersonaVisualServiceError, match="alpha"):
            service.create_video_asset_from_file(
                persona_id=persona,
                user_id="owner",
                pack_id=pack["id"],
                source=green_clip,
            )
        png = service.create_asset_from_upload(
            persona_id=persona,
            user_id="owner",
            pack_id=pack["id"],
            content=still.read_bytes(),
            mime_type="image/png",
            original_filename="still.png",
            asset_role="still_pose",
        )
        manifest = {
            "renderer_type": "video_clips",
            "manifest_version": 1,
            "states": {"idle": {"animation_id": "clip"}},
            "animations": {"clip": {"asset_id": asset["id"], "loop": True, "alignment": {"baseline": 0.9}}},
            "fallback_manifest": {
                "renderer_type": "sprite_frames",
                "manifest_version": 1,
                "states": {state: {"animation_id": "still"} for state in VISUAL_STATE_IDS},
                "animations": {"still": {"frames": [{"asset_id": png["id"]}]}},
            },
        }
        updated = db.update_persona_visual_pack_manifest(
            pack_id=pack["id"],
            persona_id=persona,
            user_id="owner",
            manifest=manifest,
            expected_version=pack["version"],
        )
        review = service.review_pack(
            pack_id=pack["id"],
            user_id="owner",
            reviewer_user_id="owner",
            expected_version=updated["version"],
        )
        previous = db.create_persona_visual_pack(persona_id=persona, user_id="owner", title="Prior sprite")
        previous_png = service.create_asset_from_upload(
            persona_id=persona, user_id="owner", pack_id=previous["id"],
            content=still.read_bytes(), mime_type="image/png", original_filename="still.png",
        )
        previous = db.update_persona_visual_pack_manifest(
            pack_id=previous["id"], persona_id=persona, user_id="owner", expected_version=previous["version"],
            manifest={
                **manifest["fallback_manifest"],
                "animations": {"still": {"frames": [{"asset_id": previous_png["id"]}]}},
            },
        )
        previous_review = service.review_pack(
            pack_id=previous["id"], user_id="owner", reviewer_user_id="owner", expected_version=previous["version"],
        )
        service.activate_pack(
            pack_id=previous["id"], persona_id=persona, user_id="owner", expected_version=previous["version"],
            reviewed_fingerprint=previous_review["fingerprint"],
        )
        monkeypatch.setattr(
            visual_service, "validate_persona_video_output",
            lambda *args, **kwargs: pytest.fail("activation decoded a durably reviewed video clip"),
        )
        activation = {
            "pack_id": pack["id"], "persona_id": persona, "user_id": "owner",
            "expected_version": updated["version"], "reviewed_fingerprint": review["fingerprint"],
        }
        stored_clip = Path(asset["storage_path"])
        clip_bytes = stored_clip.read_bytes()
        stored_clip.write_bytes(bytes([clip_bytes[0] ^ 1]) + clip_bytes[1:])
        with pytest.raises(PersonaVisualServiceError) as corrupted:
            service.activate_pack(**activation)
        assert corrupted.value.code == "asset_checksum_mismatch"
        active = db.get_active_persona_visual_pack(persona_id=persona, user_id="owner")
        assert active is not None and active["id"] == previous["id"]

        stored_clip.write_bytes(clip_bytes)
        result = service.activate_pack(**activation)
        assert result["status"] == "active"
    finally:
        db.close_connection()


def test_conversion_publication_replays_a_single_inactive_revision(
    green_clip: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost worker response replays the same reviewed revision without new files."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import PersonaVideoStore
    from tldw_Server_API.app.core.Persona.visual_conversion_worker import publish_converted_pack
    from tldw_Server_API.app.core.Persona.visual_media import VisualConversionControls, convert_visual_source

    monkeypatch.setattr(DatabasePaths, "get_user_persona_visuals_dir", lambda _: tmp_path / "assets")
    video, still = tmp_path / "verified.webm", tmp_path / "still.png"
    convert_visual_source(green_clip, video, still, VisualConversionControls())
    db = CharactersRAGDB(tmp_path / "conversion.sqlite", "conversion-service")
    try:
        persona = db.create_persona_profile({"user_id": "owner", "name": "Video Persona"})
        store = PersonaVideoStore(db)
        source = store.register_source(
            source_id="1" * 32,
            persona_id=persona,
            user_id="owner",
            checksum="a" * 64,
            byte_size=green_clip.stat().st_size,
            kind="video",
        )
        assert store.get_source(source["id"], persona_id=persona, user_id="someone-else") is None
        options = {
            "db": db,
            "source": source,
            "intent": "b" * 64,
            "authority_uuid": "authority",
            "generation": 1,
            "title": "Converted",
            "clips": {"idle": (video, still)},
            "baseline": 0.92,
            "cancelled": lambda: False,
        }
        published = publish_converted_pack(**options)
        assert publish_converted_pack(**options) == published
        pack = db.get_persona_visual_pack(
            pack_id=published["pack_id"],
            persona_id=persona,
            user_id="owner",
        )
        assert pack["status"] == "review"
        with pytest.raises(InputError, match="immutable"):
            db.update_persona_visual_pack_payload(
                pack_id=pack["id"],
                user_id="owner",
                manifest=pack["manifest"],
                companion_behavior=None,
                expected_version=pack["version"],
            )
        with pytest.raises(InputError, match="immutable"):
            db.update_persona_visual_pack_status(
                pack_id=pack["id"],
                persona_id=persona,
                user_id="owner",
                status="draft",
            )
        assert (
            len(
                db.list_persona_visual_assets(
                    pack_id=published["pack_id"],
                    persona_id=persona,
                    user_id="owner",
                )
            )
            == 2
        )
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    ("archive_source", "retain_source"),
    [(None, False), ("shared", False), ("mixed", False), (None, True)],
    ids=["video", "dsh-zip", "mixed-dsh", "retain-source"],
)
def test_leased_creation_and_native_archive_round_trip(
    green_clip: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    archive_source: str | None,
    retain_source: bool,
) -> None:
    """Run real Jobs and import the resulting native archive with verified clips."""
    from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import PersonaVideoStore
    from tldw_Server_API.app.core.DB_Management.PersonaVisualPortability_DB import PersonaVisualPortabilityRepository
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Persona.visual_conversion_worker import (
        VIDEO_EXPIRY_JOB_TYPE,
        clean_video_source,
        enqueue_video_operation,
        execute_video_job,
        preview_asset_path,
        stage_video_source,
        video_stage_directory,
    )
    from tldw_Server_API.app.core.Persona.visual_jobs import PERSONA_VISUALS_DOMAIN, persona_visual_portability_queue
    from tldw_Server_API.app.core.Persona.visual_media import VisualConversionControls, convert_visual_source
    from tldw_Server_API.app.core.Persona.visual_portability.exporter import PersonaVisualPackExporter
    from tldw_Server_API.app.core.Persona.visual_portability.importer import PersonaVisualPackImporter
    from tldw_Server_API.app.core.Persona.visual_portability.models import PersonaVisualPackExportOptions
    from tldw_Server_API.app.core.Persona.visual_portability.preview import PersonaVisualPackImportPreviewer

    monkeypatch.setattr(DatabasePaths, "get_user_persona_visuals_dir", lambda _: tmp_path / "assets")
    db = CharactersRAGDB(tmp_path / "roundtrip.sqlite", "video-roundtrip")
    jobs = JobManager(db_path=tmp_path / "jobs.sqlite")
    persona = db.create_persona_profile({"user_id": "owner", "name": "Video Persona"})
    target = db.create_persona_profile({"user_id": "owner", "name": "Imported Persona"})
    try:
        source_path = green_clip
        if archive_source:
            source_path = tmp_path / "dsh.zip"
            idle_name = "green"
            if archive_source == "mixed":
                idle_name = "alpha"
                alpha_path = tmp_path / "alpha.webm"
                convert_visual_source(green_clip, alpha_path, tmp_path / "alpha.png", VisualConversionControls())
            with zipfile.ZipFile(source_path, mode="w") as archive:
                archive.writestr(
                    "package/assets/config.jsonc",
                    '{"animations":{"idle":["' + idle_name + '"],"turn":["green"],"clicks":["green"]}}',
                )
                archive.write(green_clip, "package/assets/webm/green.webm")
                if archive_source == "mixed":
                    archive.write(alpha_path, "package/assets/webm/alpha.webm")
        with source_path.open("rb") as stream:
            source = stage_video_source(db, persona_id=persona, user_id="owner", stream=stream)
        root = video_stage_directory("owner", source["id"])

        def run(operation: str, settings: dict) -> dict:
            job = enqueue_video_operation(jobs, source, operation, settings)
            acquired = jobs.acquire_next_job(
                domain=PERSONA_VISUALS_DOMAIN,
                queue=persona_visual_portability_queue(),
                lease_seconds=60,
                worker_id="video-test",
            )
            assert acquired["id"] == job["id"]
            result = execute_video_job(db, jobs, acquired)
            assert (root / "source").is_file()
            assert jobs.complete_job(
                job["id"],
                result=result,
                worker_id="video-test",
                lease_id=acquired["lease_id"],
                expected_uuid=acquired["uuid"],
            )
            return result

        analysis = run("analyze", {})
        if archive_source:
            states = [item["state"] for item in analysis["archive"]["entries"]]
            assert states[0] == "idle"
            assert states[1].startswith("ambient.turn.")
            assert states[2].startswith("reaction.click.")
        controls = analysis["controls"]
        generation = 2 if retain_source else 1
        if retain_source:
            earlier = run("preview", {"controls": controls, "generation": 1})
            expiry = jobs.get_job_or_archived_by_idempotency_key(
                idempotency_key=f"persona-video-expire:{source['id']}:{earlier['preview_key']}",
                domain=PERSONA_VISUALS_DOMAIN,
                queue=persona_visual_portability_queue(),
                job_type=VIDEO_EXPIRY_JOB_TYPE,
                owner_user_id="owner",
            )
            assert expiry["payload"]["preview_key"] == earlier["preview_key"]
        preview = run("preview", {"controls": controls, "generation": generation})
        if archive_source:
            assert all(item["normalization"]["width"] > 0 for item in preview["archive"]["entries"])
            if archive_source == "mixed":
                assert controls["key_color"] is None
                background = bytes.fromhex(preview["archive"]["entries"][1]["normalization"]["key_color"][1:])
                assert background[1] > 220 and background[0] < 25 and background[2] < 25
        assert preview_asset_path("owner", source["id"], preview["preview_key"], "clip").is_file()
        published = run(
            "publish",
            {
                "controls": controls,
                "generation": generation,
                "title": "Pack",
                "retain_source": retain_source,
                "preview_key": preview["preview_key"],
            },
        )
        store = PersonaVideoStore(db)
        clean_video_source(store, source, expired_only=False, preview_key=preview["preview_key"])
        assert (root / "source").is_file() is retain_source
        assert not (root / preview["preview_key"]).exists()

        exported = PersonaVisualPackExporter(db=db, user_id="owner", staging_root=tmp_path / "exports").export_pack(
            persona_id=persona,
            pack_id=published["pack_id"],
            options=PersonaVisualPackExportOptions(strict=True),
        )
        report = PersonaVisualPackImportPreviewer().create_preview(
            archive_path=exported.archive_path,
            owner_user_id="owner",
            target_persona_id=target,
        )
        assert report["status"] == "completed"
        repo = PersonaVisualPortabilityRepository.initialized(db)
        saved = repo.create_import_preview(
            owner_user_id="owner",
            job_id="video-import",
            status="completed",
            stage="completed",
            archive_path=str(exported.archive_path),
            archive_sha256=report["archive_sha256"],
            canonical_payload_fingerprint=report["canonical_payload_fingerprint"],
            schema_version=report["schema_version"],
            target_persona_id=target,
            bundle_summary=report["bundle_summary"],
            proposed_plan=report["proposed_plan"],
            required_choices=report["required_choices"],
        )
        imported = PersonaVisualPackImporter(db=db, repo=repo, user_id="owner").import_preview(
            preview_id=saved["id"],
            target_persona_id=target,
            trust_mode="untrusted_import",
        )
        assert imported["pack"]["renderer_type"] == "video_clips"
        assets = db.list_persona_visual_assets(pack_id=imported["pack_id"], persona_id=target, user_id="owner")
        assert {asset["asset_role"] for asset in assets} == {"video_clip", "still_pose"}
        assert len(assets) == (3 if archive_source == "mixed" else 2)
        if archive_source:
            assert set(imported["pack"]["manifest"]["states"]) == set(states)
    finally:
        db.close_connection()
