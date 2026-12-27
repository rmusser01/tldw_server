from __future__ import annotations

import re
from collections.abc import Generator, Iterable
from contextlib import ExitStack
from pathlib import Path

import numpy as np

# Defer heavy imports; set to None if missing and import lazily where needed
try:  # pragma: no cover
    import torch  # type: ignore
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

try:  # pragma: no cover
    import librosa  # type: ignore
except ImportError:  # pragma: no cover
    librosa = None  # type: ignore

# Try to import perth; fall back to local stub if unavailable
try:
    import perth  # type: ignore
except ImportError:  # pragma: no cover - dev env fallback
    try:
        from vendor_stubs import perth  # type: ignore
    except ImportError:
        perth = None  # type: ignore

try:
    from neucodec import DistillNeuCodec, NeuCodec  # type: ignore
except ImportError:  # pragma: no cover - adapter will gracefully handle missing dep
    NeuCodec = None  # type: ignore
    DistillNeuCodec = None  # type: ignore

# Import phonemizer/transformers lazily in _load_backbone
EspeakBackend = None  # type: ignore
AutoTokenizer = None  # type: ignore
AutoModelForCausalLM = None  # type: ignore


def _local_asset(source: str) -> Path | None:
    path = Path(source).expanduser()
    if path.exists():
        return path
    if path.is_absolute() or str(source).startswith(("./", "../", "~")):
        raise FileNotFoundError(f"NeuTTS model path does not exist: {path}")
    return None


def _cached_snapshot(repo: str) -> Path:
    from huggingface_hub import snapshot_download

    # Resolve the revision already installed by the operator. No remote request is permitted.
    snapshot = snapshot_download(repo_id=repo, local_files_only=True)  # nosec B615
    return Path(snapshot)


def _matching_files(path: Path, *patterns: str) -> list[Path]:
    if path.is_file():
        return [path] if any(path.match(pattern) for pattern in patterns) else []
    return [file for pattern in patterns for file in path.rglob(pattern) if file.is_file()]


def _local_native_codec(checkpoint: Path):
    """Build the upstream codec using cache-only semantic weights and a local state dict."""
    if NeuCodec is None or DistillNeuCodec is None or torch is None:
        raise ImportError("Loading a native NeuCodec checkpoint requires neucodec and torch")
    from neucodec import model as parts
    from transformers import AutoFeatureExtractor, HubertModel, Wav2Vec2BertModel

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    standard = any(name.startswith("CodecEnc.") for name in state)
    distilled = any(name.startswith("codec_encoder.") for name in state)
    if standard == distilled:
        raise ValueError("Cannot identify NeuCodec encoder type from the checkpoint weights")

    # neucodec.model constructors eagerly call from_pretrained without forwarding
    # local_files_only. Initialize their checkpoint-compatible modules locally.
    cls = DistillNeuCodec if distilled else NeuCodec
    codec = cls.__new__(cls)
    torch.nn.Module.__init__(codec)
    codec.sample_rate, codec.hop_length = 24_000, 480
    if distilled:
        semantic, model_id, width = HubertModel, "ntu-spml/distilhubert", 768
        codec.codec_encoder = parts.DistillCodecEncoder()
        codec.fc_sq_prior = torch.nn.Linear(512, width)
    else:
        semantic, model_id, width = Wav2Vec2BertModel, "facebook/w2v-bert-2.0", 1024
        codec.CodecEnc = parts.CodecEncoder()
    codec.semantic_model = semantic.from_pretrained(model_id, output_hidden_states=True, local_files_only=True)
    # Both semantic loaders must use the operator's installed cache, including the feature extractor.
    codec.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, local_files_only=True)  # nosec B615
    codec.SemanticEncoder_module = parts.SemanticEncoder(width, width, 1024)
    codec.generator = parts.CodecDecoderVocos(hop_length=codec.hop_length)
    codec.fc_prior = torch.nn.Linear(2 * width, 2048)
    codec.fc_post_a = torch.nn.Linear(2048, 1024)
    # Published checkpoints can also contain unused training layers.
    codec.load_state_dict(state, strict=False)
    return codec


class _OverlapAdd:
    """Retain the weighted audio and weights that can still overlap the next frame."""

    def __init__(self, stride: int):
        self.stride = stride
        self.tail: np.ndarray | None = None
        self.weights: np.ndarray | None = None

    def emit(self, frame: np.ndarray, *, final: bool = False) -> np.ndarray:
        t = np.linspace(0, 1, len(frame) + 2, dtype=frame.dtype)[1:-1]
        weights = np.abs(0.5 - (t - 0.5))
        audio = weights * frame
        if self.tail is not None and self.weights is not None:
            size = len(self.tail)
            if size > len(frame):
                padding = size - len(frame)
                weights = np.pad(weights, (0, padding))
                audio = np.pad(audio, (0, padding))
            audio[:size] += self.tail
            weights[:size] += self.weights
        end = len(audio) if final else self.stride
        self.tail = audio[end:].copy()
        self.weights = weights[end:].copy()
        return audio[:end] / weights[:end]


class NeuTTSAir:

    def __init__(
        self,
        backbone_repo="neuphonic/neutts-air",
        backbone_device="cpu",
        codec_repo="neuphonic/neucodec",
        codec_device="cpu",
        *,
        auto_download: bool = True,
    ):

        # Consts
        self.sample_rate = 24_000
        self.max_context = 2048
        self.hop_length = 480
        self.streaming_overlap_frames = 1
        self.streaming_frames_per_chunk = 25
        self.streaming_lookforward = 5
        self.streaming_lookback = 50
        self.streaming_stride_samples = self.streaming_frames_per_chunk * self.hop_length

        # ggml & onnx flags
        self._is_quantized_model = False
        self._is_onnx_codec = False
        self._auto_download = bool(auto_download)

        # HF tokenizer
        self.tokenizer = None

        # Load phonemizer + models
        global EspeakBackend
        if EspeakBackend is None:
            try:
                from phonemizer.backend import EspeakBackend as _EspeakBackend  # type: ignore
                EspeakBackend = _EspeakBackend
            except Exception as e:  # pragma: no cover
                raise ImportError("phonemizer is required for NeuTTS. pip install phonemizer") from e
        self.phonemizer = EspeakBackend(
            language="en-us", preserve_punctuation=True, with_stress=True
        )

        self._load_backbone(backbone_repo, backbone_device)
        self._load_codec(codec_repo, codec_device)

        # Load watermarker (optional)
        self.watermarker = perth.PerthImplicitWatermarker() if perth else None

    def _load_backbone(self, backbone_repo, backbone_device):
        path = _local_asset(backbone_repo)
        gguf = _matching_files(path, "*.gguf") if path is not None else []
        if gguf or str(backbone_repo).lower().endswith("gguf"):
            if path is None and not self._auto_download:
                path = _cached_snapshot(backbone_repo)
                gguf = _matching_files(path, "*.gguf")
            if path is not None and len(gguf) != 1:
                raise ValueError("Expected exactly one GGUF backbone file; configure its path explicitly")
            try:
                from llama_cpp import Llama
            except ImportError as e:  # pragma: no cover
                raise ImportError("NeuTTS GGUF backbones require llama-cpp-python") from e
            options = {
                "verbose": False,
                "n_gpu_layers": -1 if backbone_device == "gpu" else 0,
                "n_ctx": self.max_context,
                "mlock": True,
                "flash_attn": backbone_device == "gpu",
            }
            if path is None:
                self.backbone = Llama.from_pretrained(repo_id=backbone_repo, filename="*.gguf", **options)
            else:
                self.backbone = Llama(model_path=str(gguf[0]), **options)
            self._is_quantized_model = True
        else:
            # Lazy import transformers to avoid mandatory dependency at import time
            global AutoTokenizer, AutoModelForCausalLM
            if AutoTokenizer is None or AutoModelForCausalLM is None:
                try:
                    from transformers import AutoModelForCausalLM as _AM
                    from transformers import AutoTokenizer as _AT  # type: ignore
                    AutoTokenizer, AutoModelForCausalLM = _AT, _AM
                except Exception as e:  # pragma: no cover
                    raise ImportError(
                        "transformers is required for NeuTTS torch backbone. pip install transformers"
                    ) from e
            local_only = path is not None or not self._auto_download
            if path is not None:
                backbone_repo = str(path)
            self.tokenizer = AutoTokenizer.from_pretrained(backbone_repo, local_files_only=local_only)
            if torch is None:  # pragma: no cover
                raise ImportError("PyTorch is required for NeuTTS torch backbone. pip install torch")
            self.backbone = AutoModelForCausalLM.from_pretrained(backbone_repo, local_files_only=local_only).to(
                torch.device(backbone_device)
            )

    def _load_codec(self, codec_repo, codec_device):
        onnx_repo = "neuphonic/neucodec-onnx-decoder"
        native = {"neuphonic/neucodec": NeuCodec, "neuphonic/distill-neucodec": DistillNeuCodec}
        path = _local_asset(codec_repo)
        if path is None:
            if codec_repo not in native and codec_repo != onnx_repo:
                raise ValueError("Expected a supported NeuCodec repository or a local codec checkpoint")
            if not self._auto_download:
                path = _cached_snapshot(codec_repo)
        if path is not None:
            candidates = _matching_files(path, "*.onnx", "pytorch_model.bin")
            if len(candidates) != 1:
                raise ValueError("Expected one ONNX or pytorch_model.bin codec file; configure its path explicitly")
            path = candidates[0]
            onnx = path.suffix == ".onnx"
        else:
            onnx = codec_repo == onnx_repo
        if onnx:
            try:
                from neucodec import NeuCodecOnnxDecoder
            except ImportError as e:  # pragma: no cover
                raise ImportError("NeuTTS ONNX decoders require onnxruntime and neucodec>=0.0.4") from e
            self.codec = NeuCodecOnnxDecoder(str(path)) if path is not None else NeuCodecOnnxDecoder.from_pretrained(codec_repo)
            self._is_onnx_codec = True
        else:
            if path is not None:
                self.codec = _local_native_codec(path)
            else:
                loader = native[codec_repo]
                if loader is None:
                    raise ImportError("NeuTTS native codecs require neucodec")
                self.codec = loader.from_pretrained(codec_repo)
            self.codec.eval().to(codec_device)

    def infer(self, text: str, ref_codes: np.ndarray | torch.Tensor, ref_text: str) -> np.ndarray:
        # Generate tokens
        if self._is_quantized_model:
            output_str = self._infer_ggml(ref_codes, ref_text, text)
        else:
            prompt_ids = self._apply_chat_template(ref_codes, ref_text, text)
            output_str = self._infer_torch(prompt_ids)

        # Decode
        wav = self._decode(output_str)
        if self.watermarker:
            wav = self.watermarker.apply_watermark(wav, sample_rate=24_000)
        return wav

    def infer_stream(self, text: str, ref_codes: np.ndarray | torch.Tensor, ref_text: str) -> Generator[np.ndarray, None, None]:
        if self._is_quantized_model:
            return self._infer_stream_ggml(ref_codes, ref_text, text)
        else:
            raise NotImplementedError("Streaming is not implemented for the torch backend!")

    def encode_reference(self, ref_audio_path: str | Path):
        if librosa is None:  # pragma: no cover
            raise ImportError("librosa is required for NeuTTS reference encoding. pip install librosa")
        if torch is None:  # pragma: no cover
            raise ImportError("PyTorch is required for NeuTTS reference encoding. pip install torch")
        wav, _ = librosa.load(ref_audio_path, sr=16000, mono=True)
        wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0)  # [1, 1, T]
        with torch.no_grad():
            ref_codes = self.codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0)
        return ref_codes

    def _decode(self, codes: str):
        speech_ids = [int(num) for num in re.findall(r"<\|speech_(\d+)\|>", codes)]
        if len(speech_ids) > 0:
            if self._is_onnx_codec:
                onnx_codes = np.array(speech_ids, dtype=np.int32)[np.newaxis, np.newaxis, :]
                recon = self.codec.decode_code(onnx_codes)
            else:
                with torch.no_grad():
                    tensor_codes = torch.tensor(speech_ids, dtype=torch.long)[None, None, :].to(
                        self.codec.device
                    )
                    recon = self.codec.decode_code(tensor_codes).cpu().numpy()
            return recon[0, 0, :]
        else:
            raise ValueError("No valid speech tokens found in the output.")

    def _to_phones(self, text: str) -> str:
        phones = self.phonemizer.phonemize([text])
        phones = phones[0].split()
        phones = " ".join(phones)
        return phones

    def _apply_chat_template(
        self, ref_codes: list[int], ref_text: str, input_text: str
    ) -> list[int]:
        input_text = self._to_phones(ref_text) + " " + self._to_phones(input_text)
        speech_replace = self.tokenizer.convert_tokens_to_ids("<|SPEECH_REPLACE|>")
        speech_gen_start = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        text_replace = self.tokenizer.convert_tokens_to_ids("<|TEXT_REPLACE|>")
        text_prompt_start = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_START|>")
        text_prompt_end = self.tokenizer.convert_tokens_to_ids("<|TEXT_PROMPT_END|>")

        input_ids = self.tokenizer.encode(input_text, add_special_tokens=False)
        chat = """user: Convert the text to speech:<|TEXT_REPLACE|>\nassistant:<|SPEECH_REPLACE|>"""
        ids = self.tokenizer.encode(chat)

        text_replace_idx = ids.index(text_replace)
        ids = (
            ids[:text_replace_idx]
            + [text_prompt_start]
            + input_ids
            + [text_prompt_end]
            + ids[text_replace_idx + 1 :]
        )

        speech_replace_idx = ids.index(speech_replace)
        codes_str = "".join([f"<|speech_{i}|>" for i in ref_codes])
        codes = self.tokenizer.encode(codes_str, add_special_tokens=False)
        ids = ids[:speech_replace_idx] + [speech_gen_start] + list(codes)
        return ids

    def _infer_torch(self, prompt_ids: list[int]) -> str:
        prompt_tensor = torch.tensor(prompt_ids).unsqueeze(0).to(self.backbone.device)
        speech_end_id = self.tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
        with torch.no_grad():
            output_tokens = self.backbone.generate(
                prompt_tensor,
                max_length=self.max_context,
                eos_token_id=speech_end_id,
                do_sample=True,
                temperature=1.0,
                top_k=50,
                use_cache=True,
                min_new_tokens=50,
            )
        input_length = prompt_tensor.shape[-1]
        output_str = self.tokenizer.decode(
            output_tokens[0, input_length:].cpu().numpy().tolist(), add_special_tokens=False
        )
        return output_str

    def _infer_ggml(self, ref_codes: list[int], ref_text: str, input_text: str) -> str:
        ref_text = self._to_phones(ref_text)
        input_text = self._to_phones(input_text)
        codes_str = "".join([f"<|speech_{idx}|>" for idx in ref_codes])
        prompt = (
            f"user: Convert the text to speech:<|TEXT_PROMPT_START|>{ref_text} {input_text}"
            f"<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{codes_str}"
        )
        output = self.backbone(
            prompt,
            max_tokens=self.max_context,
            temperature=1.0,
            top_k=50,
            stop=["<|SPEECH_GENERATION_END|>"],
        )
        output_str = output["choices"][0]["text"]
        return output_str

    def _infer_stream_ggml(self, ref_codes: torch.Tensor, ref_text: str, input_text: str) -> Generator[np.ndarray, None, None]:
        ref_text = self._to_phones(ref_text)
        input_text = self._to_phones(input_text)

        codes_str = "".join([f"<|speech_{idx}|>" for idx in ref_codes])
        prompt = (
            f"user: Convert the text to speech:<|TEXT_PROMPT_START|>{ref_text} {input_text}"
            f"<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{codes_str}"
        )

        stream = self.backbone(
            prompt,
            max_tokens=self.max_context,
            temperature=1.0,
            top_k=50,
            stop=["<|SPEECH_GENERATION_END|>"],
            stream=True,
        )
        with ExitStack() as cleanup:
            close = getattr(stream, "close", None)
            if close is not None:
                cleanup.callback(close)
            yield from self._decode_stream(ref_codes, stream)

    def _decode_stream(self, ref_codes: torch.Tensor | list[int], stream: Iterable[dict]) -> Generator[np.ndarray, None, None]:
        """Decode each chunk once, keeping only its codec lookback and uncommitted overlap."""
        history = self.streaming_lookback + self.streaming_overlap_frames
        cache = [f"<|speech_{idx}|>" for idx in ref_codes[-history:]] if history else []
        decoded = len(cache)
        frames = self.streaming_frames_per_chunk
        overlap = self.streaming_overlap_frames
        mixer = _OverlapAdd(self.streaming_stride_samples)
        for item in stream:
            cache.append(item["choices"][0]["text"])
            if len(cache) - decoded < frames + self.streaming_lookforward:
                continue
            recon = self._decode("".join(cache))
            if self.watermarker:
                recon = self.watermarker.apply_watermark(recon, sample_rate=24_000)
            start = decoded * self.hop_length
            end = start + (frames + 2 * overlap) * self.hop_length
            block = mixer.emit(recon[start:end])
            decoded += frames
            discard = max(0, decoded - history)
            del cache[:discard]
            decoded -= discard
            yield block

        if len(cache) > decoded:
            recon = self._decode("".join(cache))
            if self.watermarker:
                recon = self.watermarker.apply_watermark(recon, sample_rate=24_000)
            start = (decoded - overlap) * self.hop_length
            yield mixer.emit(recon[start:], final=True)
