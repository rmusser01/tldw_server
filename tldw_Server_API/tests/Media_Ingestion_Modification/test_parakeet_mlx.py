"""
Unit and integration tests for Parakeet MLX transcription implementation.
"""

import pytest
import numpy as np
import tempfile
import os
import builtins
import sys
import types
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, call
import soundfile as sf
from typing import Optional, Callable

# Mark tests
pytestmark = pytest.mark.unit


def _install_fake_mlx_core(monkeypatch):
    """Prevent unit tests from importing the native MLX extension."""
    import sys
    import types

    mock_mlx = types.ModuleType("mlx")
    mock_mlx.__path__ = []
    mock_core = types.ModuleType("mlx.core")
    mock_core.bfloat16 = object()
    mock_mlx.core = mock_core
    monkeypatch.setitem(sys.modules, "mlx", mock_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mock_core)


class TestParakeetMLX:
    """Test suite for Parakeet MLX transcription."""

    @pytest.fixture
    def sample_audio_data(self):
        """Generate realistic audio data for testing."""
        sample_rate = 16000
        duration = 2.0
        # Create a more complex waveform simulating speech patterns
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        # Mix of frequencies to simulate speech
        audio = (
            0.3 * np.sin(200 * 2 * np.pi * t) +  # Low frequency
            0.2 * np.sin(400 * 2 * np.pi * t) +  # Mid frequency
            0.1 * np.sin(800 * 2 * np.pi * t) +  # High frequency
            0.05 * np.random.randn(len(t))       # Noise
        )
        # Add envelope to simulate speech patterns
        envelope = np.exp(-t * 0.5) * (1 + 0.5 * np.sin(3 * 2 * np.pi * t))
        audio = audio * envelope
        return audio.astype(np.float32), sample_rate

    @pytest.fixture
    def long_audio_data(self):
        """Generate long audio data for chunking tests."""
        sample_rate = 16000
        duration = 120.0  # 2 minutes
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        # Simple waveform for long audio
        audio = 0.5 * np.sin(440 * 2 * np.pi * t)
        # Add periodic amplitude modulation
        audio = audio * (1 + 0.3 * np.sin(0.5 * 2 * np.pi * t))
        return audio.astype(np.float32), sample_rate

    @pytest.fixture
    def temp_audio_file(self, sample_audio_data):
        """Create a temporary audio file for testing."""
        audio_data, sample_rate = sample_audio_data
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            sf.write(tmp_file.name, audio_data, sample_rate)
            yield tmp_file.name
        # Cleanup
        if os.path.exists(tmp_file.name):
            os.remove(tmp_file.name)

    def test_import_module(self):

        """Test that the MLX module can be imported."""
        try:
            from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
                transcribe_with_parakeet_mlx,
                check_mlx_available,
                load_parakeet_mlx_model
            )
            assert transcribe_with_parakeet_mlx is not None
            assert check_mlx_available is not None
            assert load_parakeet_mlx_model is not None
        except ImportError as e:
            pytest.skip(f"MLX module not available: {e}")

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_mlx_availability_check(self, mock_check):
        """Test MLX availability checking."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            check_mlx_available
        )

        # Test when MLX is available
        mock_check.return_value = True
        assert check_mlx_available() == True

        # Test when MLX is not available
        mock_check.return_value = False
        assert check_mlx_available() == False

    def test_build_decoding_config_uses_loguru_on_import_error(self, monkeypatch):
        """Decoding config import errors should log through Loguru, not stdlib logging."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx_mod

        loguru_calls = {"count": 0}

        def _capture_loguru(*args, **kwargs):
            loguru_calls["count"] += 1

        monkeypatch.setattr(mlx_mod.logger, "debug", _capture_loguru, raising=True)
        assert not hasattr(mlx_mod, "logging")

        original_import = builtins.__import__

        def _fake_import(name, *args, **kwargs):
            if name == "parakeet_mlx":
                raise ImportError("boom")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _fake_import, raising=True)

        cfg = mlx_mod._build_decoding_config(decoding_mode="beam")
        assert cfg is None
        assert loguru_calls["count"] >= 1

    def test_model_loading(self, monkeypatch):

        """Test Parakeet MLX model loading."""
        import sys, types
        # Create mock parakeet_mlx module and inject into sys.modules
        mock_parakeet_mlx = types.ModuleType('parakeet_mlx')
        mock_model = MagicMock()
        mock_model.name = "parakeet-tdt-0.6b"
        def _from_pretrained(*args, **kwargs):
            return mock_model
        mock_parakeet_mlx.from_pretrained = MagicMock(side_effect=_from_pretrained)
        monkeypatch.setitem(sys.modules, 'parakeet_mlx', mock_parakeet_mlx)

        # Import after injecting the fake module
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx_mod

        # Force macOS availability in tests and MLX availability
        monkeypatch.setattr(mlx_mod, 'IS_MACOS', True)
        monkeypatch.setattr(mlx_mod, 'check_mlx_available', lambda: True)
        _install_fake_mlx_core(monkeypatch)

        # Load model
        model = mlx_mod.load_parakeet_mlx_model(force_reload=True)

        assert model is not None
        assert model == mock_model
        mock_parakeet_mlx.from_pretrained.assert_called_once()

        # Test cache hit (should not call from_pretrained again)
        model2 = mlx_mod.load_parakeet_mlx_model()
        assert model2 == mock_model
        assert mock_parakeet_mlx.from_pretrained.call_count == 1  # Still only called once

    def test_model_loading_with_custom_path(self, monkeypatch):

        """Test loading model from custom path."""
        import sys, types
        mock_parakeet_mlx = types.ModuleType('parakeet_mlx')
        mock_model = MagicMock()
        def _from_pretrained(*args, **kwargs):
            return mock_model
        mock_parakeet_mlx.from_pretrained = MagicMock(side_effect=_from_pretrained)
        monkeypatch.setitem(sys.modules, 'parakeet_mlx', mock_parakeet_mlx)

        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx_mod
        monkeypatch.setattr(mlx_mod, 'IS_MACOS', True)
        monkeypatch.setattr(mlx_mod, 'check_mlx_available', lambda: True)
        _install_fake_mlx_core(monkeypatch)

        custom_path = "/path/to/custom/model"
        model = mlx_mod.load_parakeet_mlx_model(force_reload=True, model_path=custom_path)

        assert model == mock_model
        mock_parakeet_mlx.from_pretrained.assert_called_once()

    def test_model_loading_does_not_runtime_install_when_package_missing(self, monkeypatch):
        """Runtime requests should fail fast when parakeet-mlx is not installed."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx_mod

        monkeypatch.setattr(mlx_mod, "IS_MACOS", True)
        monkeypatch.setattr(mlx_mod, "check_mlx_available", lambda: True)
        monkeypatch.setattr(mlx_mod, "check_parakeet_mlx_installed", lambda: False)

        def _unexpected_install():
            raise AssertionError("Runtime installation should not be attempted")

        monkeypatch.setattr(mlx_mod, "install_parakeet_mlx", _unexpected_install)
        mlx_mod._mlx_model_cache = {}

        model = mlx_mod.load_parakeet_mlx_model(force_reload=True)
        assert model is None

    def test_speech_to_text_parakeet_mlx_buffered_converts_compressed_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """MLX buffered path should not pass compressed source files to soundfile loaders."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Buffered_Transcription as buffered_mod
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atlib
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx_mod

        compressed_file = tmp_path / "sample.m4a"
        compressed_file.write_bytes(b"not really m4a")
        converted_wav = tmp_path / "sample.wav"
        converted_wav.write_bytes(b"RIFFfakeWAVE")
        captured = {}

        monkeypatch.setattr(mlx_mod, "check_mlx_available", lambda: True)
        monkeypatch.setattr(atlib, "get_stt_config", lambda: {"mlx_chunk_duration": 30.0})
        monkeypatch.setitem(
            sys.modules,
            "librosa",
            types.SimpleNamespace(get_duration=lambda path: 120.0),
        )

        def fake_convert_to_wav(path: str, *args: object, **kwargs: object) -> str:
            captured["convert_input"] = str(path)
            captured["overwrite"] = kwargs.get("overwrite")
            return str(converted_wav)

        def fake_transcribe_long_audio(audio_path: str, *args: object, **kwargs: object) -> str:
            captured["audio_path"] = str(audio_path)
            return "mlx transcript"

        monkeypatch.setattr(atlib, "convert_to_wav", fake_convert_to_wav)
        monkeypatch.setattr(buffered_mod, "transcribe_long_audio", fake_transcribe_long_audio)

        segments = atlib.speech_to_text_parakeet(
            str(compressed_file),
            variant="mlx",
            base_dir=tmp_path,
        )

        assert captured["convert_input"] == str(compressed_file)
        assert captured["overwrite"] is True
        assert captured["audio_path"] == str(converted_wav)
        assert segments[0]["Text"] == "mlx transcript"

    def test_speech_to_text_parakeet_mlx_rejects_existing_wav_outside_base_dir(
        self,
        tmp_path: Path,
    ) -> None:
        """Existing WAV inputs should still be checked by the MLX helper."""
        from tldw_Server_API.app.core.exceptions import STTTranscriptionError
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atlib

        outside_dir = tmp_path.parent / f"{tmp_path.name}_existing_wav_outside"
        outside_dir.mkdir(exist_ok=True)
        outside_wav = outside_dir / "sample.wav"
        outside_wav.write_bytes(b"RIFFfakeWAVE")

        with pytest.raises(STTTranscriptionError, match="WAV path is outside the allowed directory"):
            atlib._ensure_wav_path_for_parakeet_mlx(
                str(outside_wav),
                base_dir=tmp_path,
            )

    def test_speech_to_text_parakeet_mlx_rejects_converted_path_outside_base_dir(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """MLX conversion output should remain inside base_dir when one is provided."""
        from tldw_Server_API.app.core.exceptions import STTTranscriptionError
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as atlib
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx_mod

        compressed_file = tmp_path / "sample.m4a"
        compressed_file.write_bytes(b"not really m4a")
        outside_dir = tmp_path.parent / f"{tmp_path.name}_outside"
        outside_dir.mkdir(exist_ok=True)
        converted_wav = outside_dir / "sample.wav"
        converted_wav.write_bytes(b"RIFFfakeWAVE")

        monkeypatch.setattr(mlx_mod, "check_mlx_available", lambda: True)
        monkeypatch.setattr(atlib, "get_stt_config", lambda: {"mlx_chunk_duration": 30.0})
        monkeypatch.setattr(atlib, "convert_to_wav", lambda *args, **kwargs: str(converted_wav))

        with pytest.raises(STTTranscriptionError, match="outside the allowed directory"):
            atlib.speech_to_text_parakeet(
                str(compressed_file),
                variant="mlx",
                base_dir=tmp_path,
            )

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_transcribe_simple(self, mock_check_mlx, mock_load_model, sample_audio_data):
        """Test simple transcription without chunking."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        audio_data, sample_rate = sample_audio_data

        # Setup mocks
        mock_check_mlx.return_value = True
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_result.text = "This is a test transcription"
        mock_model.transcribe.return_value = mock_result
        mock_load_model.return_value = mock_model

        # Transcribe
        result = transcribe_with_parakeet_mlx(audio_data, sample_rate)

        assert result == "This is a test transcription"
        mock_model.transcribe.assert_called_once()

        # Check that audio was saved to temp file
        call_args = mock_model.transcribe.call_args
        assert call_args[0][0].endswith('.wav')

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_transcribe_returns_structured_artifact_when_requested(self, mock_check_mlx, mock_load_model, sample_audio_data):
        """MLX wrapper should expose sentence/token timing metadata when requested."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        audio_data, sample_rate = sample_audio_data
        mock_check_mlx.return_value = True
        mock_model = MagicMock()

        token1 = MagicMock()
        token1.id = 101
        token1.text = "Hello"
        token1.start = 0.5
        token1.end = 0.8
        token1.duration = 0.3
        token1.confidence = 0.93

        token2 = MagicMock()
        token2.id = 102
        token2.text = " world"
        token2.start = 0.8
        token2.end = 1.2
        token2.duration = 0.4
        token2.confidence = 0.91

        sentence = MagicMock()
        sentence.text = "Hello world"
        sentence.start = 0.5
        sentence.end = 1.2
        sentence.duration = 0.7
        sentence.confidence = 0.92
        sentence.tokens = [token1, token2]

        aligned_result = MagicMock()
        aligned_result.text = "Hello world"
        aligned_result.sentences = [sentence]
        aligned_result.tokens = [token1, token2]
        mock_model.transcribe.return_value = aligned_result
        mock_load_model.return_value = mock_model

        artifact = transcribe_with_parakeet_mlx(
            audio_data,
            sample_rate,
            return_structured=True,
        )

        assert isinstance(artifact, dict)
        assert artifact["text"] == "Hello world"
        assert len(artifact["sentences"]) == 1
        assert artifact["sentences"][0]["start"] == pytest.approx(0.5)
        assert artifact["sentences"][0]["end"] == pytest.approx(1.2)
        assert artifact["sentences"][0]["confidence"] == pytest.approx(0.92)
        assert artifact["tokens"][0]["id"] == 101
        assert artifact["tokens"][0]["text"] == "Hello"
        assert artifact["tokens"][0]["confidence"] == pytest.approx(0.93)

    def test_model_loading_defaults_to_parakeet_v3(self, monkeypatch):
        """Default MLX model id should align with upstream parakeet-mlx default."""
        import sys, types
        mock_parakeet_mlx = types.ModuleType('parakeet_mlx')
        mock_model = MagicMock()
        captured = {}

        def _from_pretrained(model_id, **kwargs):
            captured["model_id"] = model_id
            captured["kwargs"] = kwargs
            return mock_model

        mock_parakeet_mlx.from_pretrained = MagicMock(side_effect=_from_pretrained)
        monkeypatch.setitem(sys.modules, 'parakeet_mlx', mock_parakeet_mlx)

        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx_mod
        import tldw_Server_API.app.core.config as config_mod

        monkeypatch.setattr(mlx_mod, 'IS_MACOS', True)
        monkeypatch.setattr(mlx_mod, 'check_mlx_available', lambda: True)
        monkeypatch.setattr(config_mod, "get_stt_config", lambda: {})
        _install_fake_mlx_core(monkeypatch)
        mlx_mod._mlx_model_cache = {}

        model = mlx_mod.load_parakeet_mlx_model(force_reload=True)

        assert model == mock_model
        assert captured["model_id"] == "mlx-community/parakeet-tdt-0.6b-v3"

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_transcribe_with_chunking(self, mock_check_mlx, mock_load_model, long_audio_data):
        """Test transcription with chunking."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        audio_data, sample_rate = long_audio_data

        # Setup mocks
        mock_check_mlx.return_value = True
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_result.text = "Chunk transcription"
        mock_model.transcribe.return_value = mock_result
        mock_load_model.return_value = mock_model

        # Track chunk callbacks
        chunk_callbacks = []
        def chunk_callback(current, total):
            chunk_callbacks.append((current, total))

        # Transcribe with chunking
        result = transcribe_with_parakeet_mlx(
            audio_data,
            sample_rate,
            chunk_duration=30.0,
            overlap_duration=5.0,
            chunk_callback=chunk_callback
        )

        assert result == "Chunk transcription"
        assert mock_model.transcribe.called

        # Check chunking parameters were passed
        call_args = mock_model.transcribe.call_args[1]
        assert 'chunk_duration' in call_args
        assert call_args['chunk_duration'] == 30.0
        assert 'overlap_duration' in call_args
        assert call_args['overlap_duration'] == 5.0

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_transcribe_mlx_not_available(self, mock_check_mlx, sample_audio_data):
        """Test transcription when MLX is not available."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        audio_data, sample_rate = sample_audio_data
        mock_check_mlx.return_value = False
        # Ensure cache is clear to avoid reuse of previously mocked models
        import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX as mlx_mod
        mlx_mod._mlx_model_cache = {}

        result = transcribe_with_parakeet_mlx(audio_data, sample_rate)

        assert "[Error:" in result
        # Accept either error message
        assert "MLX" in result or "Parakeet MLX" in result

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_transcribe_from_file_path(self, mock_check_mlx, mock_load_model, temp_audio_file):
        """Test transcription from file path."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        # Setup mocks
        mock_check_mlx.return_value = True
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_result.text = "Transcription from file"
        mock_model.transcribe.return_value = mock_result
        mock_load_model.return_value = mock_model

        # Transcribe from file path
        result = transcribe_with_parakeet_mlx(temp_audio_file)

        assert result == "Transcription from file"
        mock_model.transcribe.assert_called_once()

        # Should pass the file path directly
        call_args = mock_model.transcribe.call_args[0]
        assert temp_audio_file in call_args[0]

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    def test_missing_audio_file_path_is_sanitized(self, mock_load_model, tmp_path):
        """Missing audio file errors should not expose local paths."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        missing_path = tmp_path / "private" / "audio" / "input.wav"
        mock_load_model.return_value = MagicMock()

        result = transcribe_with_parakeet_mlx(missing_path)

        assert result == "[Error: Audio file not found]"
        assert str(missing_path) not in result

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    def test_decoding_config_import_error_is_sanitized(
        self,
        mock_load_model,
        monkeypatch,
        sample_audio_data,
    ):
        """Missing dependency errors should not expose import internals."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
            Audio_Transcription_Parakeet_MLX as mlx_mod,
        )

        audio_data, sample_rate = sample_audio_data
        mock_load_model.return_value = MagicMock()

        def raise_import_error(**_kwargs):
            raise ImportError("missing mlx dependency at /private/mlx/libmlx.dylib")

        monkeypatch.setattr(mlx_mod, "_build_decoding_config", raise_import_error)

        result = mlx_mod.transcribe_with_parakeet_mlx(audio_data, sample_rate)

        assert result == "[Error: Missing required library]"
        assert "libmlx.dylib" not in result
        assert "/private/mlx" not in result

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_transcribe_error_handling(self, mock_check_mlx, mock_load_model, sample_audio_data):
        """Transcription failures should not expose internal exception details."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        audio_data, sample_rate = sample_audio_data

        # Setup mocks
        mock_check_mlx.return_value = True
        mock_model = MagicMock()
        mock_model.transcribe.side_effect = Exception("Model error at /private/mlx/model.bin")
        mock_load_model.return_value = mock_model

        # Transcribe with error
        result = transcribe_with_parakeet_mlx(audio_data, sample_rate)

        assert result == "[Error: Parakeet MLX transcription failed]"
        assert "Model error" not in result
        assert "model.bin" not in result

    def test_streaming_transcription_sanitizes_runtime_errors(self, monkeypatch):
        """Streaming generator failures should not expose internal exception details."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
            Audio_Transcription_Parakeet_MLX as mlx_mod,
        )

        class FailingSession:
            closed = False

            def add_audio(self, audio_np, sample_rate=16000):
                raise RuntimeError("MLX stream failed at /private/mlx/chunk.raw")

            def close(self):
                self.closed = True

        failing_session = FailingSession()
        monkeypatch.setattr(mlx_mod, "IS_MACOS", True)
        monkeypatch.setattr(
            mlx_mod,
            "create_parakeet_mlx_streaming_session",
            lambda: failing_session,
        )

        result = list(
            mlx_mod.transcribe_streaming_mlx(
                iter([np.ones(4, dtype=np.float32)]),
                chunk_size=4,
                overlap=0.0,
            )
        )

        assert result == ["[Error: Parakeet MLX streaming transcription failed]"]
        assert "private" not in result[0]
        assert "chunk.raw" not in result[0]
        assert failing_session.closed is True

    def test_chunk_callback_functionality(self):

        """Test that chunk callbacks work correctly."""
        callbacks_received = []

        def test_callback(current: int, total: int):
            callbacks_received.append((current, total))

        # Simulate chunking process
        total_chunks = 5
        for i in range(1, total_chunks + 1):
            test_callback(i, total_chunks)

        assert len(callbacks_received) == 5
        assert callbacks_received[0] == (1, 5)
        assert callbacks_received[-1] == (5, 5)

    @patch('soundfile.write')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_audio_preprocessing(self, mock_check_mlx, mock_load_model, mock_sf_write, sample_audio_data):
        """Test audio preprocessing (resampling, mono conversion)."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )

        # Create stereo audio
        audio_mono, sample_rate = sample_audio_data
        audio_stereo = np.stack([audio_mono, audio_mono * 0.8], axis=1)

        # Setup mocks
        mock_check_mlx.return_value = True
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_result.text = "Processed audio"
        mock_model.transcribe.return_value = mock_result
        mock_load_model.return_value = mock_model

        # Transcribe stereo audio
        result = transcribe_with_parakeet_mlx(audio_stereo, sample_rate)

        assert result == "Processed audio"

        # Check that audio was converted to mono
        mock_sf_write.assert_called()
        call_args = mock_sf_write.call_args[0]
        written_audio = call_args[1]
        assert written_audio.ndim == 1  # Mono audio


@pytest.mark.integration
class TestParakeetMLXIntegration:
    """Integration tests for Parakeet MLX with other components."""

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Nemo.transcribe_with_parakeet')
    def test_integration_with_nemo_module(self, mock_transcribe):
        """Test integration with Audio_Transcription_Nemo module."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Nemo import (
            transcribe_with_nemo
        )

        mock_transcribe.return_value = "MLX transcription result"

        audio_data = np.array([0.1, 0.2, 0.3])
        result = transcribe_with_nemo(
            audio_data,
            sample_rate=16000,
            model='parakeet',
            variant='mlx'
        )

        assert result == "MLX transcription result"
        mock_transcribe.assert_called_once()

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib.transcribe_audio')
    def test_integration_with_main_library(self, mock_transcribe):
        """Test integration with main transcription library."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import (
            transcribe_audio
        )

        mock_transcribe.return_value = "Library transcription"

        audio_data = np.array([0.1, 0.2, 0.3])
        result = transcribe_audio(
            audio_data,
            transcription_provider='parakeet',
            sample_rate=16000
        )

        assert result == "Library transcription"


@pytest.mark.performance
class TestParakeetMLXPerformance:
    """Performance benchmarks for Parakeet MLX."""

    @pytest.fixture
    def benchmark_audio(self):
        """Generate audio for benchmarking."""
        durations = [10, 30, 60, 120, 300]  # Various durations in seconds
        sample_rate = 16000
        audios = []
        for duration in durations:
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            audio = 0.5 * np.sin(440 * 2 * np.pi * t)
            audios.append((audio.astype(np.float32), duration))
        return audios, sample_rate

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_performance_scaling(self, mock_check_mlx, mock_load_model, benchmark_audio):
        """Test performance scaling with audio duration."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )
        import time

        audios, sample_rate = benchmark_audio

        # Setup mocks
        mock_check_mlx.return_value = True
        mock_model = MagicMock()

        def mock_transcribe(*args, **kwargs):

            # Simulate processing time proportional to audio length
            time.sleep(0.01)  # Small delay
            result = MagicMock()
            result.text = "Benchmark transcription"
            return result

        mock_model.transcribe = mock_transcribe
        mock_load_model.return_value = mock_model

        results = []
        for audio_data, duration in audios:
            start_time = time.time()
            result = transcribe_with_parakeet_mlx(audio_data, sample_rate)
            elapsed = time.time() - start_time

            results.append({
                'duration': duration,
                'processing_time': elapsed,
                'real_time_factor': duration / elapsed if elapsed > 0 else 0
            })

        # Verify results
        for result in results:
            assert result['processing_time'] > 0
            print(f"Duration: {result['duration']:.2f}s, "
                  f"Processing: {result['processing_time']:.3f}s, "
                  f"RTF: {result['real_time_factor']:.1f}x")

    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.load_parakeet_mlx_model')
    @patch('tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX.check_mlx_available')
    def test_chunking_performance(self, mock_check_mlx, mock_load_model):
        """Test performance difference between chunked and non-chunked processing."""
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
            transcribe_with_parakeet_mlx
        )
        import time

        # Generate long audio
        sample_rate = 16000
        duration = 120.0
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        audio_data = (0.5 * np.sin(440 * 2 * np.pi * t)).astype(np.float32)

        # Setup mocks
        mock_check_mlx.return_value = True
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_result.text = "Performance test"
        mock_model.transcribe.return_value = mock_result
        mock_load_model.return_value = mock_model

        # Test without chunking
        start_time = time.time()
        result1 = transcribe_with_parakeet_mlx(audio_data, sample_rate)
        time_no_chunk = time.time() - start_time

        # Test with chunking
        start_time = time.time()
        result2 = transcribe_with_parakeet_mlx(
            audio_data,
            sample_rate,
            chunk_duration=30.0,
            overlap_duration=5.0
        )
        time_chunked = time.time() - start_time

        assert result1 == "Performance test"
        assert result2 == "Performance test"

        print(f"No chunking: {time_no_chunk:.3f}s")
        print(f"With chunking: {time_chunked:.3f}s")
        print(f"Speedup: {time_no_chunk/time_chunked:.2f}x" if time_chunked > 0 else "N/A")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _fake_mlx_loader(monkeypatch, stt_cfg):
    """Stub parakeet_mlx.from_pretrained to return a distinct object per model id."""
    import types

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
        Audio_Transcription_Parakeet_MLX as mlx_mod,
    )
    import tldw_Server_API.app.core.config as config_mod

    fake = types.ModuleType("parakeet_mlx")
    fake.from_pretrained = MagicMock(side_effect=lambda model_id, **_kw: object())
    monkeypatch.setitem(sys.modules, "parakeet_mlx", fake)
    monkeypatch.setattr(mlx_mod, "IS_MACOS", True)
    monkeypatch.setattr(mlx_mod, "check_mlx_available", lambda: True)
    monkeypatch.setattr(mlx_mod, "check_parakeet_mlx_installed", lambda: True)
    monkeypatch.setattr(config_mod, "get_stt_config", lambda: stt_cfg)
    monkeypatch.setattr(mlx_mod, "_mlx_model_cache", None)
    monkeypatch.setattr(mlx_mod, "_mlx_model_cache_key", None)
    _install_fake_mlx_core(monkeypatch)
    return mlx_mod, fake.from_pretrained


def test_mlx_loader_cache_discriminates_by_model_path(monkeypatch):
    """Regression: the cache was a single slot, so a request for a different
    model_path received whichever model was loaded first while still reporting
    the requested name upstream."""
    mlx_mod, from_pretrained = _fake_mlx_loader(monkeypatch, {})

    model_a = mlx_mod.load_parakeet_mlx_model(model_path="org/model-a")
    model_b = mlx_mod.load_parakeet_mlx_model(model_path="org/model-b")

    assert model_a is not None and model_b is not None
    assert model_a is not model_b
    # Single slot (models are 1-3 GB): the resident model is reused only for its own key.
    assert mlx_mod.load_parakeet_mlx_model(model_path="org/model-b") is model_b
    assert from_pretrained.call_count == 2



def test_mlx_loader_concurrent_same_key_loads_once(monkeypatch):
    """Two threads asking for one model must not both run from_pretrained."""
    import threading
    import time

    mlx_mod, from_pretrained = _fake_mlx_loader(monkeypatch, {})

    def slow_load(model_id, **_kw):
        time.sleep(0.2)
        return object()

    from_pretrained.side_effect = slow_load
    results: list[object] = []
    threads = [
        threading.Thread(target=lambda: results.append(mlx_mod.load_parakeet_mlx_model(model_path="org/model-a")))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert from_pretrained.call_count == 1
    assert results[0] is results[1]

def test_mlx_loader_cache_keys_on_resolved_config_model_id(monkeypatch):
    """With no model_path the loader resolves the id from config; the cache must
    key on that resolved id, or a config change keeps serving the old model."""
    stt_cfg = {"mlx_model_id": "org/model-a"}
    mlx_mod, _ = _fake_mlx_loader(monkeypatch, stt_cfg)

    model_a = mlx_mod.load_parakeet_mlx_model()
    stt_cfg["mlx_model_id"] = "org/model-b"
    model_b = mlx_mod.load_parakeet_mlx_model()

    assert model_a is not model_b


@pytest.mark.parametrize(
    ("attributes", "expected"),
    [({"confidence": 0}, 0.0), ({"confidence": 0.5}, 0.5), ({"confidence": 1}, 1.0),
     ({}, 1.0), ({"confidence": None}, 1.0), ({"confidence": "unknown"}, 1.0)],
)
def test_mlx_structured_confidence_matches_normalized_dictionary(monkeypatch, attributes, expected):
    mlx_mod, _ = _fake_mlx_loader(monkeypatch, {})
    token = types.SimpleNamespace(text="word", **attributes)
    sentence = types.SimpleNamespace(text="word", tokens=[token], **attributes)
    object_result = mlx_mod._as_structured_artifact(types.SimpleNamespace(text="word", sentences=[sentence]))
    reference = mlx_mod._as_structured_artifact({
        "text": "word",
        "sentences": [{"text": "word", "confidence": expected, "tokens": [{"text": "word", "confidence": expected}]}],
    })
    for result in (object_result, reference):
        assert result["sentences"][0]["confidence"] == expected  # nosec B101
        assert result["sentences"][0]["tokens"][0]["confidence"] == expected  # nosec B101
        assert result["tokens"][0]["confidence"] == expected  # nosec B101


def test_mlx_file_and_live_sessions_retain_their_requested_models(monkeypatch, tmp_path):
    from contextlib import ExitStack, closing

    settings = {"mlx_model_id": "model-A"}
    mlx_mod, factory = _fake_mlx_loader(monkeypatch, settings)
    core = sys.modules["mlx.core"]
    monkeypatch.setattr(core, "array", np.asarray, raising=False)
    monkeypatch.setattr(core, "float32", np.float32, raising=False)

    def build(model_id, **_kwargs):
        word = types.SimpleNamespace(text=model_id, confidence=0)
        sentence = types.SimpleNamespace(text=model_id, confidence=0, tokens=[word])
        result = types.SimpleNamespace(text=model_id, sentences=[sentence])
        return types.SimpleNamespace(
            transcribe=lambda *args, **kwargs: result,
            transcribe_stream=lambda **kwargs: types.SimpleNamespace(result=result, add_audio=lambda _samples: None,
                                                                      __exit__=lambda *_exc: None),
        )

    factory.side_effect = build
    samples = np.zeros(64, dtype=np.float32)
    wav = tmp_path / "short.wav"
    sf.write(wav, samples, 16000)

    with ExitStack() as sessions:
        a = sessions.enter_context(closing(mlx_mod.create_parakeet_mlx_streaming_session(model_path="model-A")))
        first = mlx_mod.transcribe_with_parakeet_mlx(wav, model_path="model-A", return_structured=True)
        b = sessions.enter_context(closing(mlx_mod.create_parakeet_mlx_streaming_session(model_path="model-B")))
        second = mlx_mod.transcribe_with_parakeet_mlx(wav, model_path="model-B", return_structured=True)
        settings["mlx_model_id"] = "model-B"
        assert factory.call_count == 2  # nosec B101
        assert mlx_mod.load_parakeet_mlx_model() is b.model  # nosec B101
        assert mlx_mod.load_parakeet_mlx_model(force_reload=True) is not b.model  # nosec B101
        settings["mlx_model_id"] = "configured-C"
        assert mlx_mod.transcribe_with_parakeet_mlx(wav) == "configured-C"  # nosec B101
        mlx_mod.unload_parakeet_mlx_model()
        for artifact, model_id in ((first, "model-A"), (second, "model-B"),
                                   (a.add_audio(samples), "model-A"), (b.add_audio(samples), "model-B")):
            assert artifact["text"] == model_id  # nosec B101
            assert artifact["sentences"][0]["confidence"] == 0  # nosec B101
            assert artifact["tokens"][0]["confidence"] == 0  # nosec B101


def test_mlx_unload_and_overlapping_load_retire_only_the_old_model(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    mlx_mod, factory = _fake_mlx_loader(monkeypatch, {})
    old = mlx_mod.load_parakeet_mlx_model(model_path="A")
    order = []

    def new_model(model_id, **_kwargs):
        order.append(model_id)
        return object()

    factory.side_effect = new_model
    metal = types.SimpleNamespace(clear_cache=lambda: order.append("clear"))
    monkeypatch.setattr(sys.modules["mlx.core"], "metal", metal, raising=False)
    detached = threading.Event()
    request_started = threading.Event()
    real_lock = mlx_mod._mlx_model_cache_lock
    retire_thread = None

    class PauseAfterUnlock:
        def __enter__(self):
            real_lock.acquire()

        def __exit__(self, *_exc):
            real_lock.release()
            if threading.current_thread() is retire_thread:
                detached.set()
                assert request_started.wait(5)  # nosec B101

    def retire():
        nonlocal retire_thread
        retire_thread = threading.current_thread()
        mlx_mod.unload_parakeet_mlx_model()

    def request_b():
        try:
            return mlx_mod.load_parakeet_mlx_model(model_path="B")
        finally:
            request_started.set()

    monkeypatch.setattr(mlx_mod, "_mlx_model_cache_lock", PauseAfterUnlock())
    def runtime_available():
        request_started.set()
        return True

    monkeypatch.setattr(mlx_mod, "check_mlx_available", runtime_available)
    with ThreadPoolExecutor(max_workers=2) as workers:
        retiring = workers.submit(retire)
        assert detached.wait(5)  # nosec B101
        replacement = workers.submit(request_b).result(timeout=5)
        retiring.result(timeout=5)

    assert replacement is not old  # nosec B101
    assert order == ["clear", "B"]  # nosec B101
    assert mlx_mod.load_parakeet_mlx_model(model_path="B") is replacement  # nosec B101
    assert factory.call_count == 2  # nosec B101


def test_mlx_direct_injected_cache_needs_no_runtime(monkeypatch):
    mlx_mod, factory = _fake_mlx_loader(monkeypatch, {})
    injected = object()
    monkeypatch.setattr(mlx_mod, "_mlx_model_cache", injected)
    monkeypatch.setattr(mlx_mod, "check_mlx_available", lambda: False)
    assert mlx_mod.load_parakeet_mlx_model(model_path="requested") is injected  # nosec B101
    assert factory.call_count == 0  # nosec B101
