"""Local native codec checkpoints restore a complete model without remote constructor calls."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.TTS.vendors.neuttsair import neutts


@pytest.mark.parametrize("distilled", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_native_codec_restores_local_weights_and_semantic_assets(tmp_path, monkeypatch, distilled, cached):
    import huggingface_hub

    codec_id = "neuphonic/distill-neucodec" if distilled else "neuphonic/neucodec"
    key = "codec_encoder.conv.weight" if distilled else "CodecEnc.conv.weight"
    state = {key: object(), "generator.model.bias": object()}
    weights = tmp_path / "pytorch_model.bin"
    weights.touch()
    snapshot = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    torch = Mock()
    monkeypatch.setattr(neutts, "torch", torch)
    torch.load.return_value = state

    class FakeModule:
        def eval(self):
            return self

        def to(self, device):
            return self

        def load_state_dict(self, restored, strict):
            self.restored = restored

    class Codec(FakeModule):
        def __init__(self, *args, **kwargs):
            raise AssertionError("Upstream constructor may contact the Hub")

    class Distilled(Codec):
        pass

    torch.nn.Module = FakeModule
    parts = ModuleType("neucodec.model")
    parts.NeuCodec = Codec
    parts.DistillNeuCodec = Distilled
    parts.SemanticEncoder = parts.CodecEncoder = parts.DistillCodecEncoder = parts.CodecDecoderVocos = Mock()
    monkeypatch.setitem(sys.modules, "neucodec", SimpleNamespace(model=parts))
    monkeypatch.setitem(sys.modules, "neucodec.model", parts)
    monkeypatch.setattr(neutts, "NeuCodec", Codec)
    monkeypatch.setattr(neutts, "DistillNeuCodec", Distilled)
    semantic = Mock()
    feature = Mock()
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            HubertModel=semantic,
            Wav2Vec2BertModel=semantic,
            AutoFeatureExtractor=feature,
        ),
    )
    model = neutts.NeuTTSAir.__new__(neutts.NeuTTSAir)
    model._auto_download = False
    model._load_codec(codec_id if cached else str(tmp_path), "cpu")

    assert isinstance(model.codec, Distilled if distilled else Codec)
    assert model.codec.restored == state
    assert torch.load.call_args.kwargs["weights_only"] is True
    for factory in (semantic, feature):
        assert factory.from_pretrained.call_args.kwargs["local_files_only"] is True
    if cached:
        assert snapshot.call_args.kwargs["local_files_only"] is True
    else:
        snapshot.assert_not_called()


def test_backbone_rejects_ambiguous_gguf_directory(tmp_path, monkeypatch):
    for name in ("one.gguf", "two.gguf"):
        (tmp_path / name).touch()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Mock()))
    model = neutts.NeuTTSAir.__new__(neutts.NeuTTSAir)
    model._auto_download = False
    with pytest.raises(ValueError, match="GGUF"):
        model._load_backbone(str(tmp_path), "cpu")


def test_local_transformers_backbone_keeps_local_only_loader(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    tokenizer, weights = Mock(), Mock()
    monkeypatch.setattr(neutts, "AutoModelForCausalLM", weights)
    monkeypatch.setattr(neutts, "AutoTokenizer", tokenizer)
    monkeypatch.setattr(neutts, "torch", SimpleNamespace(device=str))
    model = neutts.NeuTTSAir.__new__(neutts.NeuTTSAir)
    model._auto_download = False
    model._load_backbone(str(tmp_path), "cpu")
    tokenizer.from_pretrained.assert_called_once_with(str(tmp_path), local_files_only=True)
    weights.from_pretrained.assert_called_once_with(str(tmp_path), local_files_only=True)


def test_online_gguf_and_codec_keep_the_configured_repositories(monkeypatch):
    llama, codec = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=llama))
    monkeypatch.setattr(neutts, "NeuCodec", codec)
    model = neutts.NeuTTSAir.__new__(neutts.NeuTTSAir)
    model._auto_download = True
    model.max_context = 2048
    model._load_backbone("neuphonic/neutts-air-q4-gguf", "cpu")
    model._load_codec("neuphonic/neucodec", "cpu")
    assert llama.from_pretrained.call_args.kwargs["repo_id"] == "neuphonic/neutts-air-q4-gguf"
    codec.from_pretrained.assert_called_once_with("neuphonic/neucodec")


@pytest.mark.asyncio
async def test_adapter_initializes_local_gguf_and_local_codec_without_hub(tmp_path, monkeypatch):
    import huggingface_hub

    from tldw_Server_API.app.core.TTS.adapters.neutts_adapter import NeuTTSAdapter

    # Some adapter tests install their own fake engine at this import path.
    monkeypatch.setitem(sys.modules, neutts.__name__, neutts)
    llama, onnx = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=llama))
    monkeypatch.setitem(sys.modules, "neucodec", SimpleNamespace(NeuCodecOnnxDecoder=onnx))
    monkeypatch.setattr(neutts, "EspeakBackend", Mock())
    monkeypatch.setattr(neutts, "perth", None)
    hub = Mock(side_effect=AssertionError("A local path must never invoke the Hub"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub)
    backbone, codec = tmp_path / "air.gguf", tmp_path / "decoder.onnx"
    backbone.touch()
    codec.touch()
    adapter = NeuTTSAdapter({"backbone_repo": str(backbone), "codec_repo": str(codec), "auto_download": False})
    assert await adapter.initialize()
    assert (await adapter.get_capabilities()).supports_streaming
    assert llama.call_args.kwargs["model_path"] == str(backbone)
    onnx.assert_called_once_with(str(codec))
    hub.assert_not_called()


@pytest.mark.parametrize("loader", ["_load_backbone", "_load_codec"])
def test_missing_local_assets_fail_before_hub_lookup(tmp_path, loader, monkeypatch):
    import huggingface_hub

    hub = Mock(side_effect=AssertionError("Unreachable"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)
    model = neutts.NeuTTSAir.__new__(neutts.NeuTTSAir)
    model._auto_download = False
    with pytest.raises(FileNotFoundError, match="does not exist"):
        getattr(model, loader)(str(tmp_path / "missing"), "cpu")
    hub.assert_not_called()


def test_local_directory_with_two_codec_types_requires_explicit_file(tmp_path):
    (tmp_path / "model.onnx").touch()
    (tmp_path / "pytorch_model.bin").touch()
    model = neutts.NeuTTSAir.__new__(neutts.NeuTTSAir)
    model._auto_download = False
    with pytest.raises(ValueError, match="one ONNX or"):
        model._load_codec(str(tmp_path), "cpu")
