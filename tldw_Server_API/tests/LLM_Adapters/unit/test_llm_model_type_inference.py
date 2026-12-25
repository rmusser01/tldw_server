"""Model type inference from model names (TASK-17906).

The shared UI repeats this inference; keep the cases in step with
``apps/packages/ui/src/services/tldw/__tests__/TldwModels.model-type.test.ts``.
"""

import pytest

from tldw_Server_API.app.api.v1.endpoints.llm_providers import (
    _infer_model_type,
    _should_probe_model_tokenizer,
    _with_pricing_models,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name",
    [
        "inkling-2-mini",
        "Inkling-2-Mini",
        "thinkingmachines/inkling-2-mini",
        "duckling-7b",
        "klingon-translator-7b",
        "caveon-7b",
        "sorabian-7b",
        "influx-chat",
        "reflux-13b",
        "futurecraft-8b",
        "basra-7b",
        "alan-watts-7b",
        "invoice-parser-7b",
        "claudio-7b",
        "speechless-llama2-13b",
        "embedded-systems-coder-7b",
        "horse-whisperer-7b",
        "nightwhisper",
        "scottsdale-7b",
        "invoicechat-7b",
        "gpt-4o-mini",
    ],
)
def test_media_hint_inside_a_longer_word_stays_chat(name):
    assert _infer_model_type({"name": name}) == "chat"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("kling-v2", "video"),
        ("klingv2.1", "video"),
        ("KlingAI-v2", "video"),
        ("kwaivgi/kling-1.6", "video"),
        ("veo-3", "video"),
        ("veo3-fast", "video"),
        ("sora-2-pro", "video"),
        ("sora_turbo", "video"),
        ("opensora-v2", "video"),
        ("cogvideox-5b", "video"),
        ("hunyuanvideo", "video"),
        ("black-forest-labs/flux.1-dev", "image"),
        ("flux1-schnell", "image"),
        ("recraftv3", "image"),
        ("recraft-v3", "image"),
        ("gpt-image-1", "image"),
        ("imagen-4.0-generate-001", "image"),
        ("dall-e-3", "image"),
        ("dalle3", "image"),
        ("gpt-4o-mini-tts", "audio"),
        ("tts-1-hd", "audio"),
        ("xtts-v2", "audio"),
        ("chattts", "audio"),
        ("melotts-english", "audio"),
        ("cosyvoice-v2", "audio"),
        ("SenseVoiceSmall", "audio"),
        ("vibevoice-1.5b", "audio"),
        ("speecht5_tts", "audio"),
        ("speech-02-hd", "audio"),
        ("fastspeech2", "audio"),
        ("qwen3-asr-flash", "audio"),
        ("fireredasr-aed", "audio"),
        ("gpt-4o-audio-preview", "audio"),
        ("qwen2audio-7b", "audio"),
        ("openaudio-s1", "audio"),
        ("musicgen-audiogen-medium", "audio"),
        ("whisper-1", "audio"),
        ("whisperx-large", "audio"),
        ("neuphonic/neutts-air-q4-gguf", "audio"),
        ("kittentts", "audio"),
        ("omnivoice", "audio"),
        ("pockettts-onnx", "audio"),
        ("echotts", "audio"),
        ("fireredtts2", "audio"),
        ("megatts3", "audio"),
        ("moss-ttsd", "audio"),
        ("emotivoice", "audio"),
        ("nemotron-voicechat", "audio"),
        ("speechgpt-7b", "audio"),
        ("faster-whisper-large-v3", "audio"),
        ("fasterwhisper", "audio"),
        ("distilwhisper-small", "audio"),
        ("whisperkit-coreml", "audio"),
        ("whispercpp", "audio"),
        ("whisperspeech", "audio"),
        ("nyrahealth/faster_CrisperWhisper", "audio"),
        ("vinai/PhoWhisper-large", "audio"),
        ("gpt-4o-transcribe", "audio"),
        ("bge-reranker-v2-m3", "other"),
        ("omni-moderation-latest", "other"),
        ("llama-3.1-nemotron-safety-guard-8b", "other"),
        ("text-embedding-3-small", "embedding"),
        ("embeddinggemma-300m", "embedding"),
        ("nomic-embed-text", "embedding"),
    ],
)
def test_real_media_and_utility_models_keep_their_type(name, expected):
    assert _infer_model_type({"name": name}) == expected


def test_inkling_tokenizer_is_probed():
    assert _should_probe_model_tokenizer(
        provider_type="local",
        model_info={"name": "inkling-2-mini"},
        model_name="inkling-2-mini",
        configured_model_names=set(),
        model_index=0,
    ) == (True, None)


def test_pricing_catalog_keeps_embedded_chat_models(monkeypatch):
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Usage.pricing_catalog.list_provider_models",
        lambda _provider: ["embedded-coder", "text-embedding-3-small"],
    )
    assert _with_pricing_models("openai", []) == ["embedded-coder"]
