# Kokoro Voice Mixer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let users blend Kokoro voices into named, server-stored mixes that work in every voice picker, plus ship read-only starter mixes.

**Architecture:** The Kokoro adapter discovers every installed English voice and blends recipe strings (`af_nicole+af_aoede(0.2)`) into one style array. A saved mix is an `audio_presets` row with `kind="voice_mix"`. The speech service turns `mix:<id>` voices into recipes before validation. The voice catalog and providers endpoints append starter mixes and the caller's own mixes to Kokoro's voice list. The Speech Playground gets a mixer panel.

**Tech Stack:** FastAPI, Pydantic v2, numpy, kokoro_onnx / kokoro (PyTorch), Media DB v2 (SQLite/Postgres), React + antd + @tanstack/react-query, Vitest.

**Spec:** `Docs/superpowers/specs/2026-12-09-kokoro-voice-mixer-design.md`

## Global Constraints

- Work in the worktree `.worktrees/kokoro-voice-mixer` (branch `feat/kokoro-voice-mixer`, based on `origin/dev`). Run Python as `../../.venv/bin/python` from the worktree root, never system `python3`.
- Frontend tests: `cd apps/packages/ui && npx vitest run <path> --no-file-parallelism`. If imports fail to resolve, run `bun install` in `apps/`, then `git restore apps/bun.lock apps/packages/ui/node_modules` before committing.
- **Recipe grammar:** `voice[(weight)]` terms joined by `+`. A term without a weight has weight 1. Rules: 1–5 terms, no duplicate voices, every voice known, weight finite and > 0. The first term is the base voice and decides language.
- **Blend:** `style = Σ(wᵢ · styleᵢ) / Σwᵢ`. Style arrays have shape `(510, 1, 256)`, `float32`.
- **Mix IDs** match `^mix:[A-Za-z0-9_-]{1,100}$`. A user mix is `mix:<preset_id>`; a starter mix is `mix:starter-<slug>`.
- **Saved-mix storage:** an `audio_presets` row with `kind="voice_mix"`, `config = {"provider": "kokoro", "voices": [{"id": str, "weight": float}, ...], "speed": float}`. `is_default` must be false.
- **Voices:** English Kokoro voices only (`a`/`b` prefix). These are the 28 IDs listed in the spec's Background section.
- **Errors:** a bad recipe or `mix:` ID raises `TTSInvalidInputError` / `TTSVoiceNotFoundError` (HTTP 400). A bad `voice_mix` preset config returns HTTP 422. A deleted user mix keeps resolving.
- **UI constants** (from the reference app): `MAX_MIX_VOICES = 5`, `SPEED_MIN = 0.6`, `SPEED_MAX = 1.3`, `SPEED_STEP = 0.05`, `DEFAULT_SPEED = 0.9`.
- **i18n:** new UI strings go under `playground:tts.mixer.*` in `apps/packages/ui/src/assets/locale/en/playground.json`. Mirror them with `cd apps/extension && node scripts/sync-public-locales.js playground.json`; the test `playground-locale-mirror.test.ts` enforces this.
- **Attribution:** code and preset data ported from soundglade/kokoro-voice-mixer (MIT) carry a one-line credit comment.
- Use loguru, and never log secrets. Commit after each task with a `feat(tts):` / `feat(tts-ui):` / `docs(tts):` prefix, ending with the `Co-Authored-By` trailer.

## Review Focus

1. **A mix naming a voice this server lacks** (for example a PyTorch install with fewer `.pt` files) gets a 400, not a 500 and not a silent Bella. The adapter's `TTSInvalidInputError` names the voice. The HTTP body does not: `tts_service_v2._safe_tts_failure` replaces every error message with a fixed one. The test lives in Task 3.
2. **Another user's `mix:<id>`** gets the same 400 as a nonexistent ID, so it doesn't reveal that the ID exists. The test lives in Task 6.
3. **A `mix:` voice sent with a non-Kokoro model** (for example `tts-1`) resolves to a recipe, then fails that provider's strict validation with a 400 and is never sent upstream. The test lives in Task 7.
4. **A server without Kokoro configured** shows no mix entries in the catalog or providers response and doesn't error. The test lives in Task 8.
5. **Renaming a mix to a name the user already has** returns 409 through the existing unique index, not a 500. The test lives in Task 5.

---

## Stage 1 — Server blending

### Task 1: Recipe grammar and blending module

**Files:**
- Create: `tldw_Server_API/app/core/TTS/kokoro_voice_mix.py`
- Test: `tldw_Server_API/tests/TTS/unit/test_kokoro_voice_mix.py`

**Interfaces:**
- Produces (all in `kokoro_voice_mix.py`):
  - `KOKORO_ENGLISH_VOICES: tuple[str, ...]` (the 28 IDs)
  - `MAX_MIX_VOICES = 5`
  - `RECIPE_SYNTAX_RE: re.Pattern`, a full-match syntax check of 1–5 terms with no semantic checks
  - `MIX_ID_RE = re.compile(r"^mix:[A-Za-z0-9_-]{1,100}$")`
  - `@dataclass(frozen=True) class MixTerm: voice_id: str; weight: float`
  - `is_recipe(voice: str) -> bool`, true when `"+"` or `"("` is in `voice`
  - `parse_recipe(recipe: str, known_voice_ids: Collection[str] | None = None) -> list[MixTerm]`, which raises `TTSInvalidInputError`
  - `format_recipe(terms: Sequence[MixTerm]) -> str`
  - `blend_styles(terms: Sequence[MixTerm], load_style: Callable[[str], T]) -> T`
  - `describe_kokoro_voice(voice_id: str) -> dict[str, str]`, returning keys `name`, `gender`, `language`, `description`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from tldw_Server_API.app.core.TTS.kokoro_voice_mix import (
    KOKORO_ENGLISH_VOICES, MixTerm, blend_styles, describe_kokoro_voice,
    format_recipe, is_recipe, parse_recipe,
)
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError

pytestmark = pytest.mark.unit
KNOWN = {"af_bella", "af_sky", "af_nicole", "af_aoede", "bm_lewis", "am_onyx"}

def test_parse_recipe_defaults_missing_weight_to_one():
    assert parse_recipe("af_nicole+af_aoede(0.2)", KNOWN) == [
        MixTerm("af_nicole", 1.0), MixTerm("af_aoede", 0.2)]

def test_parse_recipe_accepts_legacy_integer_weights():
    assert parse_recipe("af_bella(2)+af_sky(1)", KNOWN)[0] == MixTerm("af_bella", 2.0)

@pytest.mark.parametrize("bad", [
    "", "af_bella+", "af_bella(0)", "af_bella(-1)", "af_bella(nan)", "af_bella(inf)",
    "af_bella+af_bella", "af_bella(2", "af_nope",
    "af_bella+af_sky+af_nicole+af_aoede+bm_lewis+am_onyx",  # 6 terms
])
def test_parse_recipe_rejects(bad):
    with pytest.raises(TTSInvalidInputError):
        parse_recipe(bad, KNOWN)

def test_format_recipe_omits_unit_weight():
    assert format_recipe([MixTerm("af_nicole", 1.0), MixTerm("af_aoede", 0.2)]) == "af_nicole+af_aoede(0.2)"

def test_blend_styles_is_weighted_mean():
    styles = {"af_bella": np.full((510, 1, 256), 1.0, np.float32),
              "af_sky": np.full((510, 1, 256), 4.0, np.float32)}
    out = blend_styles(parse_recipe("af_bella(2)+af_sky(1)", styles), styles.__getitem__)
    assert out.shape == (510, 1, 256) and np.allclose(out, 2.0)

def test_is_recipe():
    assert not is_recipe("af_bella") and is_recipe("af_bella+af_sky") and is_recipe("af_bella(2)")

def test_describe_kokoro_voice_and_english_list():
    assert describe_kokoro_voice("bf_lily") == {
        "name": "Lily", "gender": "female", "language": "en-gb", "description": "British female voice"}
    assert len(KOKORO_ENGLISH_VOICES) == 28 and "am_santa" in KOKORO_ENGLISH_VOICES
```

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS/unit/test_kokoro_voice_mix.py -q`. Expected: an `ImportError` (the module doesn't exist yet).

- [ ] **Step 3: Implement `kokoro_voice_mix.py`.**
  - Parse with one term regex, `^([a-z]{2}_[a-z]+)(?:\((\d+(?:\.\d+)?)\))?$`, applied to each `+`-separated part.
  - Weights: `float()`, then reject anything not `math.isfinite` or `<= 0`.
  - `known_voice_ids=None` skips the known-voice check.
  - `format_recipe` writes weights with `f"{w:g}"`.
  - `blend_styles` returns `sum(w * load(id)) / sum(w)`. It works for numpy and torch alike; callers cast the result.
  - `RECIPE_SYNTAX_RE` is the term pattern repeated as `term(\+term){0,4}`.
  - The module docstring credits soundglade/kokoro-voice-mixer (MIT).

- [ ] **Step 4: Run and confirm it passes.** Same command. Expected: all pass.

- [ ] **Step 5: Commit** with message `feat(tts): add Kokoro voice recipe grammar and blending`.

### Task 2: Discover installed English voices

**Files:**
- Modify: `tldw_Server_API/app/core/TTS/adapters/kokoro_adapter.py`, in `_load_dynamic_voices` (~1309) and `_process_voice` (~1243)
- Test: `tldw_Server_API/tests/TTS/adapters/test_kokoro_voice_discovery.py`

**Interfaces:**
- Consumes: `KOKORO_ENGLISH_VOICES` and `describe_kokoro_voice` (Task 1).
- Produces: `KokoroAdapter.known_voice_ids() -> set[str]` (the static `VOICES` IDs plus discovered IDs). `_dynamic_voices` holds the discovered English voices with derived metadata.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pytest
from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter
from tldw_Server_API.app.core.TTS.kokoro_voice_mix import KOKORO_ENGLISH_VOICES

pytestmark = pytest.mark.unit

def _write_bundle(path, ids):
    with open(path, "wb") as f:  # file handle: np.savez would append ".npz" to a bare path
        np.savez(f, **{i: np.zeros((510, 1, 256), np.float32) for i in ids})

def test_onnx_bundle_lists_english_voices_only(tmp_path):
    bundle = tmp_path / "voices-v1.0.bin"
    _write_bundle(bundle, ["af_nicole", "bf_lily", "jf_alpha", "zm_yunxi"])
    adapter = KokoroAdapter({"kokoro_use_onnx": True, "kokoro_voices_json": str(bundle)})
    adapter._load_dynamic_voices()
    assert {v.id for v in adapter._dynamic_voices} == {"af_nicole", "bf_lily"}
    lily = next(v for v in adapter._dynamic_voices if v.id == "bf_lily")
    assert (lily.name, lily.gender, lily.language) == ("Lily", "female", "en-gb")

def test_pytorch_voice_dir_lists_english_pt_files(tmp_path):
    (tmp_path / "af_nicole.pt").write_bytes(b"x"); (tmp_path / "jf_alpha.pt").write_bytes(b"x")
    adapter = KokoroAdapter({"kokoro_use_onnx": False, "kokoro_voices_json": str(tmp_path),
                             "kokoro_voice_dir": str(tmp_path)})
    adapter._load_dynamic_voices()
    assert "af_nicole" in adapter.known_voice_ids() and "jf_alpha" not in adapter.known_voice_ids()

def test_pytorch_without_voice_files_falls_back_to_known_english_list(tmp_path):
    missing = str(tmp_path / "missing")
    adapter = KokoroAdapter({"kokoro_use_onnx": False, "kokoro_voices_json": missing, "kokoro_voice_dir": missing})
    adapter._load_dynamic_voices()
    assert adapter.known_voice_ids() == set(KOKORO_ENGLISH_VOICES)

def test_process_voice_keeps_discovered_ids_and_recipes(tmp_path):
    bundle = tmp_path / "v.bin"; _write_bundle(bundle, ["af_nicole"])
    adapter = KokoroAdapter({"kokoro_use_onnx": True, "kokoro_voices_json": str(bundle)})
    adapter._load_dynamic_voices()
    assert adapter._process_voice("af_nicole") == "af_nicole"
    assert adapter._process_voice("af_bella+af_sky") == "af_bella+af_sky"

def test_loading_twice_keeps_discovered_voices(tmp_path):
    bundle = tmp_path / "v.bin"; _write_bundle(bundle, ["af_nicole"])
    adapter = KokoroAdapter({"kokoro_use_onnx": True, "kokoro_voices_json": str(bundle)})
    adapter._load_dynamic_voices(); adapter._load_dynamic_voices()
    assert "af_nicole" in adapter.known_voice_ids()

def test_process_voice_unknown_name_still_falls_back_and_warns(monkeypatch):
    warnings = []
    monkeypatch.setattr("tldw_Server_API.app.core.TTS.adapters.kokoro_adapter.logger.warning",
                        lambda msg, *a, **k: warnings.append(msg))
    assert KokoroAdapter({})._process_voice("nobody") == "af_bella"
    assert warnings
```

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS/adapters/test_kokoro_voice_discovery.py -q`. Expected: the bundle test fails (`.bin` is parsed as JSON, so nothing is listed), and `known_voice_ids` is missing.

- [ ] **Step 3: Implement.**
  - **`_load_dynamic_voices`:**
    - (a) If the path is a file ending in `.bin`/`.npz`, run `with np.load(path) as bundle:` over `bundle.files`.
    - (b) The existing directory branch keeps only IDs matching `^[ab][fm]_[a-z]+$`.
    - (c) In PyTorch mode, if nothing was discovered, add `KOKORO_ENGLISH_VOICES`.
    - In all branches, build entries as `VoiceInfo(id=vid, **describe_kokoro_voice(vid))` and skip IDs already in `VOICES`.
    - Rebuild the list from scratch on every call, skipping only `VOICES`. Today the method also skips IDs already in `_dynamic_voices` and then overwrites that list, so a second call empties it.
  - **`_process_voice`:** pass `is_recipe(voice)` through unchanged. For an unknown name, `logger.warning(...)` before `map_voice`.
  - **`known_voice_ids()`:** return `set(self.VOICES) | {v.id for v in self._dynamic_voices}`.

- [ ] **Step 4: Run and confirm it passes.** Run the same command, plus `tldw_Server_API/tests/TTS/adapters/test_kokoro_adapter_mock.py`. Expected: all pass.

- [ ] **Step 5: Commit** with message `feat(tts): list every installed English Kokoro voice`.

### Task 3: Blend recipes in every Kokoro generation path

**Files:**
- Modify: `kokoro_adapter.py`, in `_generate_complete_kokoro` (~1023, the ONNX `create` call) and `_stream_audio_kokoro` (~854: ONNX `create_stream` and the PyTorch `pipeline(...)` call)
- Test: `tldw_Server_API/tests/TTS/adapters/test_kokoro_voice_blend.py`, plus `test_kokoro_voice_blend_real_model.py`

**Interfaces:**
- Consumes: `parse_recipe`, `blend_styles`, `is_recipe` (Task 1); `known_voice_ids()` (Task 2).
- Produces: `KokoroAdapter._resolve_voice_style(voice: str, load_style: Callable[[str], Any]) -> Any`. It returns `voice` unchanged when the voice isn't a recipe; otherwise it returns the blend, after `parse_recipe(voice, self.known_voice_ids())`.

- [ ] **Step 1: Write the failing tests**

```python
import sys, types
import numpy as np, pytest, torch
from unittest.mock import MagicMock
from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
RECIPE = "af_bella(2)+af_sky(1)"
STYLES = {"af_bella": np.full((510, 1, 256), 1.0, np.float32),
          "af_sky": np.full((510, 1, 256), 4.0, np.float32)}

def _onnx_adapter():
    a = KokoroAdapter({"kokoro_use_onnx": True}); a._ensure_audio_normalizer()
    inst = MagicMock(); inst.voices = STYLES
    inst.create.return_value = (np.zeros(2400, np.float32), 24000)
    a.kokoro_instance = inst
    return a, inst

async def test_onnx_complete_receives_blended_float32_style():
    a, inst = _onnx_adapter()
    await a._generate_complete_kokoro("hi", RECIPE, "en-us",
                                      TTSRequest(text="hi", voice=RECIPE, format=AudioFormat.WAV, speed=1.0))
    style = inst.create.call_args.args[1]
    assert isinstance(style, np.ndarray) and style.dtype == np.float32 and np.allclose(style, 2.0)

async def test_onnx_stream_receives_blended_style():
    a, inst = _onnx_adapter()
    inst.create_stream.return_value = iter([(np.zeros(2400, np.float32), 24000)])
    req = TTSRequest(text="hi", voice=RECIPE, format=AudioFormat.WAV, speed=1.0)
    _ = [c async for c in a._stream_audio_kokoro("hi", RECIPE, "en-us", req)]
    assert np.allclose(inst.create_stream.call_args.kwargs["voice"], 2.0)

async def test_recipe_with_unavailable_voice_is_a_400_naming_it():
    a, _ = _onnx_adapter()
    with pytest.raises(TTSInvalidInputError, match="af_nope"):
        await a._generate_complete_kokoro("hi", "af_bella+af_nope", "en-us",
                                          TTSRequest(text="hi", voice="x", format=AudioFormat.WAV, speed=1.0))

async def test_pytorch_pipeline_receives_blended_tensor_and_base_language(monkeypatch):
    seen = {}
    class FakePipeline:
        def __init__(self, lang_code, **_): seen["lang"] = lang_code
        def load_voice(self, ref):
            return torch.full((510, 1, 256), 1.0 if "af_bella" in ref else 4.0)
        def __call__(self, text, voice, speed, model):
            seen["voice"] = voice; return iter([])
    monkeypatch.setitem(sys.modules, "kokoro", types.ModuleType("kokoro"))
    monkeypatch.setitem(sys.modules, "kokoro.pipeline", types.SimpleNamespace(KPipeline=FakePipeline))
    a = KokoroAdapter({"kokoro_use_onnx": False}); a.kokoro_pt_model = object()
    req = TTSRequest(text="hi", voice=RECIPE, format=AudioFormat.WAV, speed=1.0)
    _ = [c async for c in a._stream_audio_kokoro("hi", RECIPE, "en-us", req)]
    assert seen["lang"] == "a" and torch.allclose(seen["voice"], torch.tensor(2.0))
```

  Real-model file, `test_kokoro_voice_blend_real_model.py`, marked `@pytest.mark.integration`:
  - Skip unless `Path(os.getenv("KOKORO_ONNX_DIR", "models/kokoro/onnx"))` contains `model.onnx` and `voices-v1.0.bin`.
  - Build `KokoroAdapter({"kokoro_use_onnx": True, "kokoro_model_path": ..., "kokoro_voices_json": ...})` and `await adapter.initialize()`.
  - Generate `"Hello there."` with voice `"af_nicole+af_aoede(0.2)"`, `format=WAV`, `stream=False`.
  - Assert the audio bytes are over 1000, and that the decoded samples' `np.abs(...).max() > 0.01`.

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS/adapters/test_kokoro_voice_blend.py -q`. Expected: FAIL, because the raw recipe string reaches `create`.

- [ ] **Step 3: Implement `_resolve_voice_style` and use it at the three call sites.** These three cover all of `generate()`'s paths. The alignment path delegates to the complete path (ONNX) or the stream path (PyTorch). In ONNX mode, `generate()` always takes the complete path, but keep `create_stream` covered for direct callers.
  - **ONNX:** `load_style=lambda vid: self.kokoro_instance.voices[vid]`, then wrap the result with `np.asarray(..., dtype=np.float32)`.
  - **PyTorch:** `load_style=lambda vid: pipeline.load_voice(<voice_dir>/<vid>.pt if it exists else vid)`.
  - Choose the KPipeline language from the base voice: `parse_recipe(voice)[0].voice_id` when `is_recipe(voice)`.

- [ ] **Step 4: Run and confirm it passes.** Run both files. Run the real-model test from the main checkout, which has `models/`: `KOKORO_ONNX_DIR=$(git rev-parse --path-format=absolute --git-common-dir)/../models/kokoro/onnx ../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS/adapters/test_kokoro_voice_blend_real_model.py -q`. Expected: PASS.

- [ ] **Step 5: Commit** with message `feat(tts): blend Kokoro voice recipes on ONNX and PyTorch`.

### Task 4: Let recipes through request validation

**Files:**
- Modify: `tldw_Server_API/app/core/TTS/tts_validation.py`, in `TTSInputValidator._validate_voice` (~860)
- Test: `tldw_Server_API/tests/TTS/unit/test_tts_validation_voice_mix.py`

**Interfaces:**
- Consumes: `RECIPE_SYNTAX_RE` (Task 1).
- Produces: `validate_tts_request` accepts recipe syntax when `provider` is `None` or `"kokoro"`, and still rejects it for every other known provider.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSVoiceNotFoundError
from tldw_Server_API.app.core.TTS.tts_validation import validate_tts_request

pytestmark = pytest.mark.unit
def _req(voice): return TTSRequest(text="hello", voice=voice, format=AudioFormat.MP3, speed=1.0)

@pytest.mark.parametrize("provider", [None, "kokoro"])
@pytest.mark.parametrize("voice", ["af_nicole+af_aoede(0.2)", "af_bella(2)+af_sky(1)", "af_bella+af_sky"])
def test_recipe_passes(provider, voice):
    validate_tts_request(_req(voice), provider=provider)

@pytest.mark.parametrize("voice", ["mix:../x", "af_bella(-1)", "af_bella;rm", "a" * 300])
def test_malformed_voices_rejected_for_kokoro(voice):
    with pytest.raises(TTSVoiceNotFoundError):
        validate_tts_request(_req(voice), provider="kokoro")

def test_recipe_rejected_for_other_known_provider():
    with pytest.raises(TTSVoiceNotFoundError):
        validate_tts_request(_req("af_bella+af_sky"), provider="openai")
```

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS/unit/test_tts_validation_voice_mix.py -q`. Expected: `test_recipe_passes` fails.

- [ ] **Step 3: Implement.** In `_validate_voice`, before the strict `^[a-zA-Z0-9_-]+$` check, add: if `normalized_provider in ("", "kokoro")` and `RECIPE_SYNTAX_RE.fullmatch(voice)`, return. The adapter (Task 3) does the semantic checks.

- [ ] **Step 4: Run and confirm it passes.** Run the same command, plus `tldw_Server_API/tests/TTS/` with `-k validation -q`. Expected: all pass.

- [ ] **Step 5: Commit** with message `feat(tts): accept Kokoro voice recipes in request validation`.

## Stage 2 — Mixes as voices

### Task 5: `voice_mix` preset kind

**Files:**
- Modify: `tldw_Server_API/app/api/v1/schemas/audio_presets.py` (`AudioPresetKind`)
- Modify: `tldw_Server_API/app/api/v1/endpoints/audio/audio_presets.py`, in `_normalize_audio_preset_config` (~77) and `_validation_warnings_for_preset` (~120), plus the `is_default` handling on create and update
- Modify: `kokoro_voice_mix.py`
- Test: `tldw_Server_API/tests/Audio/test_audio_presets_endpoint.py` (add tests using the `preset_client` fixture)

**Interfaces:**
- Produces: `normalize_voice_mix_config(config: dict[str, Any]) -> dict[str, Any]` in `kokoro_voice_mix.py`.
  - Returns `{"provider": "kokoro", "voices": [{"id", "weight"}...], "speed": float}`, with `speed` defaulting to 1.0 and allowed from 0.5 to 2.0.
  - Raises `ValueError` on bad input. Voices are checked against `KOKORO_ENGLISH_VOICES` with the Task 1 rules.

- [ ] **Step 1: Write the failing tests**

```python
MIX = {"kind": "voice_mix", "name": "Grace",
       "config": {"provider": "kokoro", "voices": [{"id": "af_nicole", "weight": 1}, {"id": "af_aoede", "weight": 0.2}], "speed": 0.9}}

def test_voice_mix_preset_round_trips(preset_client):
    r = preset_client.client.post("/api/v1/audio/presets", json=MIX)
    assert r.status_code == 201, r.text
    assert r.json()["config"]["voices"][1] == {"id": "af_aoede", "weight": 0.2}
    listed = preset_client.client.get("/api/v1/audio/presets", params={"kind": "voice_mix"}).json()
    assert [p["name"] for p in listed["items"]] == ["Grace"]

@pytest.mark.parametrize("voices", [[], [{"id": "jf_alpha", "weight": 1}],
                                    [{"id": "af_bella", "weight": 0}], [{"id": "af_bella", "weight": 1}] * 2])
def test_voice_mix_rejects_bad_voices(preset_client, voices):
    body = {**MIX, "config": {**MIX["config"], "voices": voices}}
    assert preset_client.client.post("/api/v1/audio/presets", json=body).status_code == 422

def test_voice_mix_cannot_be_default(preset_client):
    assert preset_client.client.post("/api/v1/audio/presets", json={**MIX, "is_default": True}).status_code == 422

def test_voice_mix_rename_to_existing_name_conflicts(preset_client):
    c = preset_client.client
    c.post("/api/v1/audio/presets", json=MIX)
    other = c.post("/api/v1/audio/presets", json={**MIX, "name": "Kate"}).json()
    assert c.patch(f"/api/v1/audio/presets/{other['id']}", json={"name": "Grace"}).status_code == 409
```

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/Audio/test_audio_presets_endpoint.py -q -k voice_mix`. Expected: 422 on create, because the kind is unknown.

- [ ] **Step 3: Implement.**
  - Add `"voice_mix"` to `AudioPresetKind`.
  - In `_normalize_audio_preset_config`, when `kind == "voice_mix"`, return `normalize_voice_mix_config(config)` and map `ValueError` to 422.
  - Reject `is_default=True` for `voice_mix` (422) on create and patch. On patch, look up the stored row's kind.
  - `_validation_warnings_for_preset`: when the `voice_mix` config no longer passes `normalize_voice_mix_config`, return a `voice_mix_invalid` warning. The gateway preflight only runs for `kind == "tts"` with a `backend`, so `voice_mix` never reaches it.
  - Already true, nothing to build: the spec's "keep mixes out of preset lists". Both UI preset pickers (`AudioPresetControls`, which is `kind="tts"` in the Speech Playground and `kind="stt"` in the STT Playground) filter by kind.

- [ ] **Step 4: Run and confirm it passes.** Run the whole `test_audio_presets_endpoint.py`. Expected: all pass, including the existing tests.

- [ ] **Step 5: Commit** with message `feat(tts): store voice mixes as voice_mix audio presets`.

### Task 6: Starter mixes and `mix:` resolution

**Files:**
- Create: `tldw_Server_API/app/core/TTS/kokoro_starter_mixes.py`
- Modify: `kokoro_voice_mix.py`
- Test: `tldw_Server_API/tests/TTS/unit/test_kokoro_mix_resolution.py`

**Interfaces:**
- Consumes: `normalize_voice_mix_config`, `format_recipe`, `MixTerm`, `MIX_ID_RE`.
- Produces:
  - `STARTER_MIXES: tuple[StarterMix, ...]`, where `@dataclass(frozen=True) class StarterMix: slug: str; name: str; recipe: str; speed: float; sample_text: str`. The data is the seven entries below, verbatim from the reference app (MIT).
  - `async def resolve_mix_voice(voice: str, user_id: int | None) -> str`. It returns a recipe and raises `TTSVoiceNotFoundError` for a malformed ID, an unknown starter, a missing `user_id`, or an unknown, other-user or non-`voice_mix` preset. Soft-deleted presets still resolve.
  - `def mix_catalog_entries(user_id: int | None, available_voice_ids: Collection[str]) -> list[dict[str, Any]]`. Each entry is `{"id", "name", "language", "description", "kind": "mix", "starter": bool, "recipe": str, "speed": float}`.
    - Starter mixes whose voices aren't all in `available_voice_ids` are dropped. A starter's name is `f"{name} · starter"`.
    - User mixes are active `voice_mix` presets. Their `language` comes from `describe_kokoro_voice(base)`.
- Media DB access outside a request follows `tts_jobs_worker._open_media_db_for_history`: `managed_media_database("tts_voice_mix", db_path=str(DatabasePaths.get_media_db_path(user_id)), existing_only=True)`. In async code, run it via `asyncio.to_thread`.
  - `existing_only=True` skips the schema bootstrap that would otherwise run on every catalog GET, and avoids creating a DB for a user who has none. If the DB doesn't exist, the user has no mixes: resolution raises the usual "not found", and the catalog lists starters only. Find the exception `existing_only` raises for a missing DB and catch only that.
  - The factory selects the Postgres backend from config on its own. `audio_presets` has no row-level-security policy, so a handle opened outside a request sees the same rows.
  - Preset rows store `user_id` as a string (`audio_presets._user_id` is `str(request_user.id)`), so call the DB with `str(user_id)`.

  Starter data (slug, name, recipe, speed, sample text):
  - `grace`, Grace, `af_nicole+af_aoede(0.2)`, 0.9: "Hi, I'm Grace. Today we're making pasta with fresh basil, oregano, and a very ripe tomato. Don't tell anyone, but I can't cook at all."
  - `kate`, Kate, `af_nicole+af_aoede`, 0.85: "Hey, it's Kate. I took the long route past the zoo, and a zebra winked at me. Nobody believes me, but I know what I saw."
  - `emily`, Emily, `bf_lily+af_nicole(0.3)`, 0.85: "Hello, Emily here. I've had a bath, a banana, and a cup of tea, and I'm rather proud of myself. That counts as a productive afternoon."
  - `james`, James, `bm_lewis+am_onyx(0.2)+af_aoede(0.2)`, 0.85: "Good evening, this is James. Tonight's programme: a slow walk to the garage, a short laugh, and absolutely no work. You can thank me later."
  - `matthew`, Matthew, `am_michael+af_aoede(0.5)`, 0.85: "Hey there, Matthew speaking. My doctor says I need more vitamins and fewer pizzas. We're still negotiating."
  - `ben`, Ben, `am_echo`, 0.85: "This is Ben. I've read the whole schedule, and the only thing on it is a nap. Either way, I'm in."
  - `santa`, Santa, `am_santa`, 0.9: "Ho, ho, ho! Santa here, and I've checked my list twice. Leave the cookies and a glass of water by the tree, and go to sleep. The reindeer can't land while you're watching."

- [ ] **Step 1: Write the failing tests.**
  - Fixture: a `MediaDatabase(db_path=tmp_path/"m.db", client_id="t")`, with `DatabasePaths.get_media_db_path` monkeypatched to return that path for every user. Create one preset for user 1 with `db.create_audio_preset(...)` (kind `voice_mix`, the config from Task 5).

```python
async def test_starter_mix_resolves_without_user():
    assert await resolve_mix_voice("mix:starter-grace", None) == "af_nicole+af_aoede(0.2)"

async def test_user_mix_resolves_for_owner(db_with_mix):
    db, preset_id = db_with_mix
    assert await resolve_mix_voice(f"mix:{preset_id}", 1) == "af_nicole+af_aoede(0.2)"

async def test_soft_deleted_mix_still_resolves(db_with_mix):
    db, preset_id = db_with_mix
    db.soft_delete_audio_preset(user_id="1", preset_id=preset_id)
    assert await resolve_mix_voice(f"mix:{preset_id}", 1) == "af_nicole+af_aoede(0.2)"

@pytest.mark.parametrize("voice,user", [("mix:../x", 1), ("mix:starter-nope", 1), ("mix:{pid}", None),
                                        ("mix:{pid}", 2), ("mix:does-not-exist", 1)])
async def test_unresolvable_mix_is_same_400(db_with_mix, voice, user):
    _, pid = db_with_mix
    with pytest.raises(TTSVoiceNotFoundError, match="Voice mix not found"):
        await resolve_mix_voice(voice.format(pid=pid), user)

def test_catalog_entries_filter_starters_by_available_voices(db_with_mix):
    entries = mix_catalog_entries(1, {"af_nicole", "af_aoede"})
    ids = {e["id"] for e in entries}
    assert {"mix:starter-grace", "mix:starter-kate"} <= ids and "mix:starter-james" not in ids
    assert any(not e["starter"] and e["name"] == "Grace" for e in entries)
```

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS/unit/test_kokoro_mix_resolution.py -q`. Expected: an `ImportError`.

- [ ] **Step 3: Implement.** Every "not found" case raises the same message, `"Voice mix not found: <id>"`. The user-mix branch requires `row["kind"] == "voice_mix"` and builds the recipe from `config["voices"]` with `format_recipe`.

- [ ] **Step 4: Run and confirm it passes.** Same command. Expected: all pass.

- [ ] **Step 5: Commit** with message `feat(tts): add starter Kokoro mixes and mix: voice resolution`.

### Task 7: Resolve `mix:` in the speech service and pass the user through

**Files:**
- Modify: `tldw_Server_API/app/core/TTS/tts_service_v2.py`, in `_prepare_generate_speech_request` (~586), before the first `validate_tts_request`
- Modify the callers that lack `user_id`:
  - `tldw_Server_API/app/core/Workflows/adapters/audio/tts.py:190`
  - `tldw_Server_API/app/core/Workflows/adapters/audio/multi_voice_tts.py`, in `_synthesize_section` (~86) and its caller (~679)
  - `tldw_Server_API/app/api/v1/endpoints/voice_assistant.py`, in `_generate_tts_audio` (~186, called from `process_voice_command` ~297) and `_stream_tts_response` (~1476, called from `_process_text_command` ~1464)
  - `tldw_Server_API/app/services/outputs_service.py`, in `_write_tts_audio_file` (~378, called from `endpoints/outputs.py:365` and `endpoints/watchlists.py:7555`)
- Test: `tldw_Server_API/tests/TTS/unit/test_tts_service_voice_mix.py`

**Interfaces:**
- Consumes: `resolve_mix_voice` (Task 6).
- Produces:
  - A new keyword-only parameter, `user_id: int | None = None`, on `_synthesize_section`, `_generate_tts_audio`, `_stream_tts_response` and `_write_tts_audio_file`. Each forwards it to `generate_speech(..., user_id=...)`.
  - Workflow adapters derive the user from `resolve_context_user_id(context)` (in `Workflows/adapters/_common.py`), converted to `int`; a non-numeric value becomes `None`.

- [ ] **Step 1: Write the failing tests.**
  - Build a `TTSServiceV2` with a fake Kokoro adapter that records the `TTSRequest` it receives. Copy the fake-adapter setup from an existing `tests/TTS_NEW` service unit test that stubs `_get_adapter`.
  - Set `_stream_errors_as_audio = False` on the service. Otherwise a validation error is yielded as `b"ERROR: ..."` audio instead of being raised.
  - The service keeps the exception class but replaces its message (`_safe_tts_exception`). Assert on the class, not the text.

```python
async def test_mix_voice_reaches_adapter_as_recipe(service_with_fake_kokoro):
    service, seen = service_with_fake_kokoro
    req = OpenAISpeechRequest(model="kokoro", input="hi", voice="mix:starter-grace", response_format="wav")
    _ = [c async for c in service.generate_speech(req, user_id=1)]
    assert seen["voice"] == "af_nicole+af_aoede(0.2)"

async def test_mix_voice_with_non_kokoro_provider_is_rejected_before_upstream(service_with_fake_openai):
    service, seen = service_with_fake_openai
    req = OpenAISpeechRequest(model="tts-1", input="hi", voice="mix:starter-grace")
    with pytest.raises(TTSVoiceNotFoundError):
        _ = [c async for c in service.generate_speech(req, user_id=1, fallback=False)]
    assert "voice" not in seen

async def test_workflow_tts_adapter_forwards_user_id(monkeypatch):
    calls = {}
    class FakeService:
        async def generate_speech(self, req, **kw):
            calls.update(kw)
            yield b"x"
    # The adapter imports get_tts_service_v2 at module load, so patch it where it is used.
    monkeypatch.setattr("tldw_Server_API.app.core.Workflows.adapters.audio.tts.get_tts_service_v2",
                        AsyncMock(return_value=FakeService()))
    await run_tts_adapter({"input": "hi", "model": "kokoro", "voice": "mix:starter-grace"},
                          {"user_id": "7", "step_run_id": "s1"})
    assert calls["user_id"] == 7
```

  - If the workflow adapter needs more config or context to reach `generate_speech` (for example an artifacts dir), copy it from the existing tests in `tldw_Server_API/tests/Workflows` that call `run_tts_adapter`.
  - Add one test per remaining caller (voice assistant, outputs service) in the same style: patch `generate_speech` and assert `user_id` is forwarded.

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS/unit/test_tts_service_voice_mix.py -q`. Expected: FAIL, because the voice reaches validation as `mix:...` and gets a 400.

- [ ] **Step 3: Implement.**
  - In `_prepare_generate_speech_request`: `if isinstance(tts_request.voice, str) and tts_request.voice.startswith("mix:"): tts_request.voice = await resolve_mix_voice(tts_request.voice, user_id)`. Place it before the generic `validate_tts_request`.
  - Then thread `user_id` through the callers listed above.

- [ ] **Step 4: Run and confirm it passes.** Run the new file, then the touched suites: `-q tldw_Server_API/tests/TTS_NEW tldw_Server_API/tests/Workflows -k "tts or voice"`. Expected: all pass.

- [ ] **Step 5: Commit** with message `feat(tts): resolve mix: voices in the speech service`.

### Task 8: Mixes in the voice catalog and providers list

**Files:**
- Modify: `tldw_Server_API/app/api/v1/endpoints/audio/audio_tts.py`, in `list_tts_providers` (~1520) and `list_tts_voices` (~1668, on the `tts_service.list_voices()` path, not the gateway early-return)
- Test: `tldw_Server_API/tests/Audio/test_voice_mix_catalog.py`

**Interfaces:**
- Consumes: `mix_catalog_entries` (Task 6); `_tts_catalog_user_id(principal)` (existing, ~221).
- Produces: `async def _with_kokoro_mixes(voices: dict[str, list[dict]], user_id: int | None) -> dict[str, list[dict]]` in `audio_tts.py`. It returns `voices` unchanged when it has no `"kokoro"` key. Otherwise it appends `await asyncio.to_thread(mix_catalog_entries, user_id, {v["id"] for v in voices["kokoro"]})`. It must not mutate the dict `list_voices()` returned; copy the Kokoro list.

- [ ] **Step 1: Write the failing tests.**
  - Use a minimal app like the `preset_client` fixture (audio router plus `get_request_user` override), and patch `TTSServiceV2.list_voices` to return `{"kokoro": [{"id": "af_nicole"}, {"id": "af_aoede"}], "openai": [{"id": "alloy"}]}`.
  - Seed one `voice_mix` for user 1 directly with `db.create_audio_preset(...)`.
  - The overlay opens the DB through `DatabasePaths.get_media_db_path`, not through the `get_media_db_for_user` dependency. Monkeypatch that function to return the fixture's DB path.
  - `client.as_user(n)` is a fixture helper you write: it swaps the `get_request_user` override to a user with id `n`.

```python
def test_catalog_lists_starters_and_only_own_mixes(client):
    kokoro = client.get("/api/v1/audio/voices/catalog?provider=kokoro").json()["kokoro"]
    ids = [v["id"] for v in kokoro]
    assert "mix:starter-grace" in ids and any(v.get("kind") == "mix" and not v["starter"] for v in kokoro)
    client.as_user(2)
    other = client.get("/api/v1/audio/voices/catalog?provider=kokoro").json()["kokoro"]
    assert not any(v.get("kind") == "mix" and not v["starter"] for v in other)

def test_providers_response_includes_mixes_in_kokoro_voices(client):
    voices = client.get("/api/v1/audio/providers").json()["voices"]
    assert any(v["id"] == "mix:starter-kate" for v in voices["kokoro"]) and voices["openai"] == [{"id": "alloy"}]

def test_no_kokoro_means_no_mix_entries(client, monkeypatch):
    # patch list_voices to {"openai": [...]} only
    data = client.get("/api/v1/audio/voices/catalog").json()
    assert "kokoro" not in data and not any(str(v.get("id", "")).startswith("mix:") for vs in data.values() for v in vs)
```

- [ ] **Step 2: Run and confirm it fails.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/Audio/test_voice_mix_catalog.py -q`. Expected: FAIL, because no `mix:` entries appear.

- [ ] **Step 3: Implement `_with_kokoro_mixes`** and apply it in both endpoints before they return, including the `format=openai` branch.

- [ ] **Step 4: Run and confirm it passes.** Run the new file, plus `tldw_Server_API/tests/TTS_NEW/integration/test_tts_endpoints.py -k "voices or providers"`. Expected: all pass.

- [ ] **Step 5: Commit** with message `feat(tts): list Kokoro mixes in the voice catalog and providers`.

## Stage 3 — Mixer UI and docs

### Task 9: Frontend mix helpers and types

**Files:**
- Create: `apps/packages/ui/src/components/Option/Speech/voice-mix.ts`
- Modify: `apps/packages/ui/src/types/audio-presets.ts:1`. Change `AudioPresetKind` to `"tts" | "stt" | "speech" | "voice_mix"`.
- Modify: `apps/packages/ui/src/services/tldw/audio-providers.ts:11-19`. Add optional `kind?: string; starter?: boolean; recipe?: string; speed?: number` to `TldwTtsVoiceInfo`.
- Test: `apps/packages/ui/src/components/Option/Speech/__tests__/voice-mix.test.ts`

**Interfaces:**
- Produces, in `voice-mix.ts`:
  - `type MixVoice = { id: string; weight: number }`
  - The UI constants from Global Constraints
  - `percentages(voices: MixVoice[]): number[]`, ported verbatim from the reference app (largest remainder)
  - `formatRecipe(voices: MixVoice[]): string`: weights relative to the largest, `toFixed(2)`, a minimum of 0.01, and weight 1 omitted
  - `parseRecipe(recipe: string): MixVoice[]`: weights rescaled to integers 1–100 relative to the largest
  - `makeBase(voices: MixVoice[], index: number): MixVoice[]`
  - `randomMix(voiceIds: string[], rand?: () => number): { voices: MixVoice[]; speed: number }`: base weight 70–100, 1–2 others at 15–60, speed picked from `[0.8, 0.85, 0.9, 0.95, 1]`
  - `isMixVoiceId(id?: string): boolean`

- [ ] **Step 1: Write the failing tests**

```ts
import { describe, expect, it } from "vitest"
import { formatRecipe, isMixVoiceId, makeBase, parseRecipe, percentages, randomMix } from "../voice-mix"

describe("voice-mix", () => {
  it("percentages always total 100", () => {
    expect(percentages([{ id: "a", weight: 1 }, { id: "b", weight: 1 }, { id: "c", weight: 1 }])).toEqual([34, 33, 33])
  })
  it("formats recipes relative to the strongest voice", () => {
    expect(formatRecipe([{ id: "af_nicole", weight: 100 }, { id: "af_aoede", weight: 20 }])).toBe("af_nicole+af_aoede(0.2)")
  })
  it("parses recipes back to 1-100 weights", () => {
    expect(parseRecipe("af_nicole+af_aoede(0.2)")).toEqual([{ id: "af_nicole", weight: 100 }, { id: "af_aoede", weight: 20 }])
  })
  it("makeBase moves a voice to the front", () => {
    expect(makeBase([{ id: "a", weight: 1 }, { id: "b", weight: 2 }], 1).map((v) => v.id)).toEqual(["b", "a"])
  })
  it("randomMix uses 2-3 distinct voices with a strong base", () => {
    const mix = randomMix(["af_bella", "af_sky", "bm_lewis", "am_onyx"])
    expect(mix.voices.length).toBeGreaterThanOrEqual(2)
    expect(mix.voices.length).toBeLessThanOrEqual(3)
    expect(new Set(mix.voices.map((v) => v.id)).size).toBe(mix.voices.length)
    expect(mix.voices[0].weight).toBeGreaterThanOrEqual(70)
  })
  it("recognises mix ids", () => {
    expect(isMixVoiceId("mix:starter-grace")).toBe(true)
    expect(isMixVoiceId("af_bella")).toBe(false)
  })
})
```

- [ ] **Step 2: Run and confirm it fails.** Run `cd apps/packages/ui && npx vitest run src/components/Option/Speech/__tests__/voice-mix.test.ts --no-file-parallelism`. Expected: the import fails.

- [ ] **Step 3: Implement `voice-mix.ts`.** Add a credit comment for the ported `percentages` / `formatRecipe` / `randomMix`.

- [ ] **Step 4: Run and confirm it passes.** Same command. Expected: PASS.

- [ ] **Step 5: Commit** with message `feat(tts-ui): add voice mix helpers`.

### Task 10: `VoiceMixer` component

**Files:**
- Create: `apps/packages/ui/src/components/Option/Speech/VoiceMixer.tsx`
- Modify: `apps/packages/ui/src/assets/locale/en/playground.json`, adding `tts.mixer.*` keys, then run the sync script from Global Constraints
- Test: `apps/packages/ui/src/components/Option/Speech/__tests__/VoiceMixer.test.tsx`

**Interfaces:**
- Consumes: Task 9 helpers. `tldwClient.synthesizeSpeechDetailed(text, { model, voice, speed, responseFormat: "mp3" })`, and `createAudioPreset`, `updateAudioPreset`, `deleteAudioPreset` (from `@/services/tldw/TldwApiClient`).
- Produces: `export function VoiceMixer(props: { model: string; voices: TldwTtsVoiceInfo[]; onUseVoice: (voiceId: string) => void }): JSX.Element`, plus `export const VOICE_LIST_QUERY_ROOTS = ["tldw-tts-providers", "tldw-tts-providers-picker", "fetchTldwTtsProviders", "tldw-voice-catalog", "fetchTldwVoices", "audio-voices"]`.
  - Audio Studio's keys share the `"audio-studio"` root with its project queries (`useAudioStudioProjects`). Match those only when `queryKey[1]` is `"voices"` or `"speech-providers"`, so a save doesn't refetch every project.

Behavior:
- **Base voices** are `voices` without `isMixVoiceId` entries. **Starter mixes** have `starter: true`; **My mixes** are the other mix entries, with `recipe` and `speed` from the catalog. The preset ID is `id.slice(4)`.
- **Editor:** a name input; per-voice rows with a share slider, percentage (`percentages`), a "make base" star, and remove; an "Add voice" select (disabled at 5); a speed slider (0.6–1.3, step 0.05, default 0.9); Surprise me; Preview; Save; Save as new.
- **Preview** calls `synthesizeSpeechDetailed` with `voice: formatRecipe(voices)` and plays it through an `<audio>` element (same pattern as `VoiceCloningManager.handlePreview`). The text is the loaded starter's sample text, or a fixed default line.
- **Save** calls `createAudioPreset({ kind: "voice_mix", name, config: { provider: "kokoro", voices, speed } })`, or `updateAudioPreset` when editing your own mix. **Delete** asks for confirmation in an antd `Modal.confirm` whose text includes `tts.mixer.deleteWarning`: "Screens using this mix may switch to another voice."
- After a save or delete: `queryClient.invalidateQueries({ predicate })`. The predicate matches `VOICE_LIST_QUERY_ROOTS.includes(String(q.queryKey[0]))`, plus the two Audio Studio keys above.
- **Lists:** Starter mixes offer Use and Duplicate (Duplicate loads the recipe into the editor as a new mix). My mixes offer Use, Edit and Delete. Use calls `onUseVoice(entry.id)`.
- Sliders and icon buttons have `aria-label`s.

- [ ] **Step 1: Write the failing tests.** Follow `components/Option/TTS/__tests__/VoiceCloningManager.test.tsx`: mock `react-i18next` (returning the fallback) and `@/services/tldw/TldwApiClient`, and wrap in a `QueryClientProvider` with retries off. The fixture voices are `af_nicole`, `af_aoede`, `bm_lewis`, `{ id: "mix:starter-grace", name: "Grace · starter", kind: "mix", starter: true, recipe: "af_nicole+af_aoede(0.2)", speed: 0.9 }` and `{ id: "mix:p1", name: "Mine", kind: "mix", starter: false, recipe: "bm_lewis", speed: 1 }`. Tests:
  - `preview sends the recipe, not a mix id`. Duplicate Grace, click Preview, and expect `synthesizeSpeechDetailed` to have been called with `expect.any(String)` and `expect.objectContaining({ voice: "af_nicole+af_aoede(0.2)", speed: 0.9 })`.
  - `save creates a voice_mix preset and invalidates voice lists`. Type a name, click Save, and expect `createAudioPreset` to have been called with `expect.objectContaining({ kind: "voice_mix", config: expect.objectContaining({ provider: "kokoro" }) })`. Spy on `QueryClient.prototype.invalidateQueries` and expect it to have been called.
  - `add voice is disabled at five voices`.
  - `use calls onUseVoice with the mix id`. Clicking Use on Grace calls `onUseVoice("mix:starter-grace")`.
  - `delete warns that screens may switch voice`. The confirmation text includes "may switch to another voice"; confirming calls `deleteAudioPreset("p1")`.

- [ ] **Step 2: Run and confirm it fails.** Run `npx vitest run src/components/Option/Speech/__tests__/VoiceMixer.test.tsx --no-file-parallelism`. Expected: the import fails.

- [ ] **Step 3: Implement `VoiceMixer.tsx`** and the locale keys, then run the locale sync.

- [ ] **Step 4: Run and confirm it passes.** Run the same file, plus `src/components/Option/Playground/__tests__/playground-locale-mirror.test.ts`. Expected: PASS.

- [ ] **Step 5: Commit** with message `feat(tts-ui): add Kokoro voice mixer component`.

### Task 11: Wire the mixer into the Speech Playground

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Speech/TtsAdvancedTab.tsx` (props at :8-22; block before Voice Cloning at :76)
- Modify: `apps/packages/ui/src/components/Option/Speech/TtsVoiceTab.tsx` (props at :7-32)
- Modify: `apps/packages/ui/src/components/Option/Speech/SpeechPlaygroundPage.tsx` (~:3576 inspector, ~:3702-3735 advanced tab)
- Modify the page tests `SpeechPlaygroundPage.render.test.tsx` and `SpeechPlaygroundPage.audio-source.test.tsx`: add `vi.mock` for `VoiceMixer`, next to the existing `VoiceCloningManager` mock.
- Test: `apps/packages/ui/src/components/Option/Speech/__tests__/TtsInspectorTabs.test.tsx` (extend)

**Interfaces:**
- Consumes: `VoiceMixer` (Task 10).
- Produces:
  - `TtsAdvancedTab` gets the prop `voiceMixerContent?: React.ReactNode`, rendered under a "Voice mixer" heading above Voice Cloning.
  - `TtsVoiceTab` gets the prop `onOpenVoiceMixer?: () => void`. When set, it renders a "Mix a voice" link button.
  - In the page: `const isKokoro = isTldw && normalizeTtsProviderKey(activeProviderCaps?.key ?? inferredProviderKey) === "kokoro"`. Pass `voiceMixerContent={isKokoro ? <VoiceMixer model={tldwModel || ttsSettings?.tldwTtsModel || "kokoro"} voices={providerVoices} onUseVoice={setTldwVoice} /> : undefined}`. That is the page's effective model expression (`SpeechPlaygroundPage.tsx` ~:939); `tldwModel` alone is often unset. and `onOpenVoiceMixer={isKokoro ? () => openInspectorAt("advanced") : undefined}`.

- [ ] **Step 1: Write the failing tests** in `TtsInspectorTabs.test.tsx`:
  - `advanced tab renders voice mixer content when provided`: render `TtsAdvancedTab` with `voiceMixerContent={<div>mixer-here</div>}`, then expect the text.
  - `voice tab shows Mix a voice only when handler given`: the button is absent without the prop; with it, clicking calls the handler.

- [ ] **Step 2: Run and confirm it fails.** Run `npx vitest run src/components/Option/Speech/__tests__/TtsInspectorTabs.test.tsx --no-file-parallelism`. Expected: FAIL.

- [ ] **Step 3: Implement** the two props and the page wiring, and add the `VoiceMixer` mocks to both page tests.

- [ ] **Step 4: Run and confirm it passes.** Run `npx vitest run src/components/Option/Speech src/components/Option/TTS --no-file-parallelism`. Expected: all pass.

- [ ] **Step 5: Commit** with message `feat(tts-ui): show voice mixer in Speech Playground for Kokoro`.

### Task 12: Docs

**Files:**
- Modify: `Docs/STT-TTS/TTS-SETUP-GUIDE.md` (Kokoro section)
- Modify: `Docs/API-related/TTS_API.md`

- [ ] **Step 1: Write the docs:**
  - Recipe syntax, with an example `curl` to `/api/v1/audio/speech` using `"voice": "af_nicole+af_aoede(0.2)"`.
  - `mix:` IDs (starter and user), and that mixes appear in `/audio/voices/catalog` and `/audio/providers` with `kind`, `starter`, `recipe` and `speed`.
  - Saving mixes via `/api/v1/audio/presets` with `kind: "voice_mix"`, and the config shape.
  - That a deleted mix keeps speaking where already chosen.
  - English voices only.
  - Credit soundglade/kokoro-voice-mixer (MIT).
- [ ] **Step 2: Check that the docs tests still pass.** Run `../../.venv/bin/python -m pytest tldw_Server_API/tests/Docs -q`. Expected: PASS.
- [ ] **Step 3: Commit** with message `docs(tts): document Kokoro voice mixes`.

## Final verification

- [ ] Run the backend suites: `../../.venv/bin/python -m pytest tldw_Server_API/tests/TTS tldw_Server_API/tests/TTS_NEW tldw_Server_API/tests/Audio -q -p no:cacheprovider`. Expected: no new failures compared with `origin/dev`. Pre-existing environmental failures are listed in the memory notes.
- [ ] Run the frontend: `cd apps/packages/ui && npx vitest run src/components/Option/Speech src/components/Option/TTS src/components/Option/Playground/__tests__/playground-locale-mirror.test.ts --no-file-parallelism`. Expected: PASS.
- [ ] Run `ruff check` on the changed Python files. Expected: clean.
