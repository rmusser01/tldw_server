"""stable-diffusion.cpp backend adapter."""

from __future__ import annotations

import math
import os
import subprocess  # nosec B404 # Required for configured local stable-diffusion.cpp binary invocation.
import tempfile
import time
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest, ImageGenResult
from tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils import validate_and_convert_image_output
from tldw_Server_API.app.core.Image_Generation.config import (
    DEFAULT_SD_CPP_CFG_SCALE,
    DEFAULT_SD_CPP_SAMPLER,
    DEFAULT_SD_CPP_STEPS,
    get_image_generation_config,
)
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageBackendUnavailableError, ImageGenerationError
from tldw_Server_API.app.core.Image_Generation.request_validation import (
    allowed_extra_params_for_backend,
    effective_inline_max_bytes,
)

# Output and core flags managed by the adapter that caller passthrough may never override.
_BLOCKED_CLI_FLAGS = frozenset(
    {
        "-o",
        "--output",
        "--out",
        "--output-begin-idx",
        "--output-end-idx",
        "--preview",
        "--preview-path",
        "--preview-interval",
        "--preview-noisy",
        "-M",
        "--mode",
        "-b",
        "--batch-count",
        "-p",
        "--prompt",
        "-n",
        "--negative-prompt",
        "-W",
        "--width",
        "-H",
        "--height",
        "--steps",
        "--cfg-scale",
        "-s",
        "--seed",
        "--sampling-method",
        "--device",
        "-m",
        "--model",
        "--diffusion-model",
    }
)
_BLOCKED_LONG_FLAGS = frozenset(flag.lower() for flag in _BLOCKED_CLI_FLAGS if flag.startswith("--"))
_BLOCKED_SHORT_PREFIXES = ("-o", "-p", "-n", "-W", "-H", "-m", "-M", "-s", "-b")
_RESERVED_EXTRA_KEYS = frozenset(
    {
        "prompt",
        "negative-prompt",
        "width",
        "height",
        "steps",
        "cfg-scale",
        "seed",
        "sampler",
        "sampling-method",
        "model",
        "diffusion-model",
        "format",
        "output",
        "out",
        "output-begin-idx",
        "output-end-idx",
        "preview",
        "preview-path",
        "preview-interval",
        "preview-noisy",
        "mode",
        "batch-count",
        "device",
        "o",
        "p",
        "n",
        "w",
        "h",
        "m",
        "s",
        "b",
    }
)
_INPUT_FILE_FLAGS = frozenset(
    {
        "--vae",
        "--llm",
        "--llm-vision",
        "--clip-l",
        "--clip-g",
        "--clip-vision",
        "--t5xxl",
        "--qwen2vl",
        "--qwen2vl-vision",
        "--taesd",
        "--control-net",
        "--control-image",
        "--upscale-model",
        "--photo-maker",
        "--pm-id-embed-path",
        "-i",
        "--init-img",
        "-r",
        "--ref-image",
        "--mask",
        "--high-noise-diffusion-model",
        "--end-img",
        "--control-video",
    }
)
_INPUT_DIR_FLAGS = frozenset(
    {
        "--lora-model-dir",
        "--embd-dir",
        "--stacked-id-embd-dir",
        "--input-id-images-dir",
        "--pm-id-images-dir",
    }
)
_INPUT_SHORT_PREFIXES = ("-i", "-r")


class StableDiffusionCppAdapter:
    name = "stable_diffusion_cpp"
    supported_formats = {"png", "jpg", "webp"}

    def __init__(self) -> None:
        self._config = get_image_generation_config()

    def generate(self, request: ImageGenRequest) -> ImageGenResult:
        started = time.monotonic()
        width = request.width if request.width is not None else 512
        height = request.height if request.height is not None else 512
        steps = (
            request.steps if request.steps is not None else (self._config.sd_cpp_default_steps or DEFAULT_SD_CPP_STEPS)
        )
        output_format = str(request.format or "").lower()
        logger.info(
            "stable-diffusion.cpp: generation started (width={}, height={}, steps={}, format={})",
            width,
            height,
            steps,
            output_format,
        )
        try:
            result = self._generate(request)
        except ImageGenerationError as exc:
            duration_ms = int((time.monotonic() - started) * 1000)
            logger.warning(
                "stable-diffusion.cpp: generation failed ({}, duration_ms={})",
                type(exc).__name__,
                duration_ms,
            )
            raise
        except OSError:
            duration_ms = int((time.monotonic() - started) * 1000)
            logger.warning("stable-diffusion.cpp: generation failed (I/O error, duration_ms={})", duration_ms)
            raise ImageGenerationError("stable-diffusion.cpp I/O error") from None
        except Exception as exc:  # noqa: BLE001 -- wrap unexpected adapter errors to prevent leaking prompt or path details
            duration_ms = int((time.monotonic() - started) * 1000)
            logger.warning(
                "stable-diffusion.cpp: generation failed ({}, duration_ms={})",
                type(exc).__name__,
                duration_ms,
            )
            raise ImageGenerationError("stable-diffusion.cpp unexpected error") from None
        duration_ms = int((time.monotonic() - started) * 1000)
        logger.info(
            "stable-diffusion.cpp: generation completed (width={}, height={}, steps={}, format={}, bytes={}, duration_ms={})",
            width,
            height,
            steps,
            output_format,
            result.bytes_len,
            duration_ms,
        )
        return result

    def _generate(self, request: ImageGenRequest) -> ImageGenResult:
        binary_path = self._resolve_path(self._config.sd_cpp_binary_path, "sd_cpp_binary_path")
        if not os.access(binary_path, os.X_OK):
            raise ImageBackendUnavailableError("sd_cpp_binary_path is not executable")
        if self._config.sd_cpp_diffusion_model_path:
            configured_model_path = self._resolve_path(
                self._config.sd_cpp_diffusion_model_path,
                "sd_cpp_diffusion_model_path",
            )
            model_flag = "--diffusion-model"
        else:
            configured_model_path = self._resolve_path(
                self._config.sd_cpp_model_path,
                "sd_cpp_model_path",
            )
            model_flag = "--model"

        if request.model is not None and (not isinstance(request.model, str) or request.model.strip()):
            resolved_model_path = self._resolve_user_path(
                request.model,
                (configured_model_path.parent,),
                error_message="invalid model path",
            )
        else:
            resolved_model_path = configured_model_path

        vae_path = None
        if self._config.sd_cpp_vae_path:
            vae_path = self._resolve_path(self._config.sd_cpp_vae_path, "sd_cpp_vae_path")
        llm_path = None
        if self._config.sd_cpp_llm_path:
            llm_path = self._resolve_path(self._config.sd_cpp_llm_path, "sd_cpp_llm_path")
        lora_paths = [
            self._resolve_path(path, "sd_cpp_lora_paths", directory=True)
            for path in self._config.sd_cpp_lora_paths
            if str(path).strip()
        ]
        output_format = str(request.format or "").lower()
        if output_format not in self.supported_formats:
            raise ImageGenerationError("unsupported output format")

        width = request.width if request.width is not None else 512
        height = request.height if request.height is not None else 512
        steps = (
            request.steps if request.steps is not None else (self._config.sd_cpp_default_steps or DEFAULT_SD_CPP_STEPS)
        )
        cfg_scale = (
            request.cfg_scale
            if request.cfg_scale is not None
            else (self._config.sd_cpp_default_cfg_scale or DEFAULT_SD_CPP_CFG_SCALE)
        )
        sampler = request.sampler or self._config.sd_cpp_default_sampler or DEFAULT_SD_CPP_SAMPLER
        if request.extra_params is not None and not isinstance(request.extra_params, dict):
            raise ImageGenerationError("extra_params must be an object")
        extra_params = dict(request.extra_params or {})
        allowed_extra_params = allowed_extra_params_for_backend(self.name, self._config)
        allowed_file_roots = tuple(
            dict.fromkeys(p.parent for p in (configured_model_path, vae_path, llm_path) if p is not None)
        )
        allowed_dir_roots = tuple(dict.fromkeys([*lora_paths, *allowed_file_roots]))

        with tempfile.TemporaryDirectory(prefix="sd_cpp_") as tmp_dir:
            output_path = Path(tmp_dir).resolve() / f"image.{output_format}"
            cmd = self._build_command(
                binary_path=binary_path,
                model_flag=model_flag,
                model_path=resolved_model_path,
                output_path=output_path,
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=request.seed,
                sampler=sampler,
                vae_path=vae_path,
                llm_path=llm_path,
                lora_paths=lora_paths,
                extra_params=extra_params,
                allowed_extra_params=allowed_extra_params,
                allowed_file_roots=allowed_file_roots,
                allowed_dir_roots=allowed_dir_roots,
                device=self._config.sd_cpp_device,
            )
            try:
                result = subprocess.run(  # nosec B603 # cmd is an argv list for a configured local binary; shell=False.
                    cmd,
                    cwd=str(binary_path.parent),
                    stdin=subprocess.DEVNULL,
                    # The CLI may echo the entire prompt and local arguments.
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=self._config.sd_cpp_timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                # TimeoutExpired includes argv in its text.
                raise ImageGenerationError("stable-diffusion.cpp timed out") from None
            except (OSError, ValueError):
                raise ImageGenerationError("stable-diffusion.cpp could not start") from None

            if result.returncode != 0:
                raise ImageGenerationError(f"stable-diffusion.cpp failed (exit code {result.returncode})")

            if not output_path.exists():
                raise ImageGenerationError("stable-diffusion.cpp did not produce output")

            content = output_path.read_bytes()

        content_type = _content_type_for_format(output_format)
        content, content_type = validate_and_convert_image_output(
            content,
            content_type,
            output_format,
            max_bytes=effective_inline_max_bytes(self._config),
        )
        return ImageGenResult(content=content, content_type=content_type, bytes_len=len(content))

    @staticmethod
    def _resolve_path(raw_path: str | None, label: str, *, directory: bool = False) -> Path:
        """Resolve server-configured paths from the server cwd before launching in the executable's directory."""
        if not raw_path:
            raise ImageBackendUnavailableError(f"{label} is not configured")
        try:
            path = Path(raw_path).expanduser().resolve(strict=True)
            valid = path.is_dir() if directory else path.is_file()
            if valid:
                return path
        except (OSError, RuntimeError, ValueError, TypeError):
            raise ImageBackendUnavailableError(f"{label} is unavailable") from None
        expected = "directory" if directory else "file"
        raise ImageBackendUnavailableError(f"{label} must be a {expected}")

    @staticmethod
    def _resolve_user_path(
        raw_path: Any,
        allowed_roots: tuple[Path, ...],
        *,
        directory: bool = False,
        error_message: str,
    ) -> Path:
        """Resolve a caller-supplied path and confine it to configured roots with a uniform error."""
        if not isinstance(raw_path, str) or not raw_path.strip() or not allowed_roots:
            raise ImageGenerationError(error_message)
        stripped = raw_path.strip()
        if stripped.startswith("~") or "\x00" in stripped:
            raise ImageGenerationError(error_message)
        try:
            path = Path(stripped).resolve(strict=True)
        except (OSError, RuntimeError, ValueError, TypeError):
            raise ImageGenerationError(error_message) from None
        valid = path.is_dir() if directory else path.is_file()
        if not valid or not any(path.is_relative_to(root) for root in allowed_roots):
            raise ImageGenerationError(error_message)
        return path

    @staticmethod
    def _normalize_flag(flag: str) -> str:
        if flag.startswith("--"):
            return flag.lower().replace("_", "-")
        return flag

    @staticmethod
    def _normalize_extra_key(key: str) -> str:
        return key.strip().lstrip("-").lower().replace("_", "-")

    @classmethod
    def _validate_cli_args(
        cls,
        raw_args: list[Any] | tuple[Any, ...],
        *,
        allowed_file_roots: tuple[Path, ...],
        allowed_dir_roots: tuple[Path, ...],
    ) -> tuple[list[str], bool]:
        """Validate allowlisted cli_args tokens, blocking control/output flags and confining input paths."""
        tokens_list: list[str] = []
        for item in raw_args:
            if not isinstance(item, str) or not item or "\x00" in item:
                raise ImageGenerationError("invalid cli_args token")
            tokens_list.append(item)

        resolved: list[str] = []
        has_llm = False
        tokens = iter(tokens_list)
        for token in tokens:
            if token.startswith("-") and not token.startswith("--") and len(token) > 2:
                short_flag = token[:2]
                if short_flag in _BLOCKED_SHORT_PREFIXES:
                    raise ImageGenerationError("disallowed cli_args flag")
                if short_flag in _INPUT_SHORT_PREFIXES:
                    short_raw_path = token[3:] if token[2] == "=" else token[2:]
                    path = cls._resolve_user_path(
                        short_raw_path,
                        allowed_file_roots,
                        directory=False,
                        error_message="invalid extra input path",
                    )
                    resolved.extend([short_flag, str(path)])
                    continue
            flag, separator, value = token.partition("=")
            norm_flag = cls._normalize_flag(flag)
            if flag in _BLOCKED_CLI_FLAGS or norm_flag in _BLOCKED_LONG_FLAGS:
                raise ImageGenerationError("disallowed cli_args flag")
            if norm_flag in _INPUT_FILE_FLAGS or norm_flag in _INPUT_DIR_FLAGS:
                is_dir = norm_flag in _INPUT_DIR_FLAGS
                roots = allowed_dir_roots if is_dir else allowed_file_roots
                raw_path = value if separator else next(tokens, None)
                path = cls._resolve_user_path(
                    raw_path,
                    roots,
                    directory=is_dir,
                    error_message="invalid extra input path",
                )
                if norm_flag == "--llm":
                    has_llm = True
                if separator:
                    resolved.append(f"{flag}={path}")
                else:
                    resolved.extend([flag, str(path)])
                continue
            resolved.append(token)
        return resolved, has_llm

    @classmethod
    def _build_command(
        cls,
        *,
        binary_path: Path,
        model_flag: str,
        model_path: Path,
        output_path: Path,
        prompt: str,
        negative_prompt: str | None,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        seed: int | None,
        sampler: str,
        vae_path: Path | None,
        llm_path: Path | None = None,
        lora_paths: list[Path],
        extra_params: dict[str, Any],
        allowed_extra_params: set[str] | None = None,
        allowed_file_roots: tuple[Path, ...] = (),
        allowed_dir_roots: tuple[Path, ...] = (),
        device: str | None,
    ) -> list[str]:
        cmd = [str(binary_path), model_flag, str(model_path), "-o", str(output_path), "-p", prompt]
        if negative_prompt:
            cmd += ["-n", negative_prompt]
        cmd += ["-W", str(width), "-H", str(height)]
        cmd += ["--steps", str(steps)]
        cmd += ["--cfg-scale", str(cfg_scale)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        if sampler:
            cmd += ["--sampling-method", sampler]
        if vae_path:
            cmd += ["--vae", str(vae_path)]
        for lora in lora_paths:
            cmd += ["--lora-model-dir", str(lora)]
        if device:
            cmd += ["--device", device]

        allowlist = allowed_extra_params if allowed_extra_params is not None else set()
        extra_args: list[str] = []
        has_explicit_llm = False
        if isinstance(extra_params, dict):
            for key, value in extra_params.items():
                if not isinstance(key, str):
                    raise ImageGenerationError("invalid extra_params key")
                raw_key = key.strip()
                if not raw_key or "\x00" in raw_key or "=" in raw_key or any(ch.isspace() for ch in raw_key):
                    raise ImageGenerationError("invalid extra_params key")
                normalized = cls._normalize_extra_key(raw_key)
                if (
                    not normalized
                    or normalized in _RESERVED_EXTRA_KEYS
                    or f"--{normalized}" in _BLOCKED_LONG_FLAGS
                    or f"-{raw_key.lstrip('-')}" in _BLOCKED_CLI_FLAGS
                ):
                    raise ImageGenerationError("extra_params key is not allowed")
                if raw_key not in allowlist:
                    raise ImageGenerationError("extra_params key not allowlisted")
                if raw_key == "cli_args":
                    if not isinstance(value, (list, tuple)):
                        raise ImageGenerationError("cli_args must be a list")
                    validated_cli, cli_has_llm = cls._validate_cli_args(
                        value,
                        allowed_file_roots=allowed_file_roots,
                        allowed_dir_roots=allowed_dir_roots,
                    )
                    extra_args.extend(validated_cli)
                    has_explicit_llm = has_explicit_llm or cli_has_llm
                    continue

                flag = f"--{normalized}"
                if flag in _INPUT_FILE_FLAGS or flag in _INPUT_DIR_FLAGS:
                    is_dir = flag in _INPUT_DIR_FLAGS
                    roots = allowed_dir_roots if is_dir else allowed_file_roots
                    if isinstance(value, (list, tuple)):
                        if not value:
                            raise ImageGenerationError("invalid extra input path")
                        for item in value:
                            resolved_path = cls._resolve_user_path(
                                item,
                                roots,
                                directory=is_dir,
                                error_message="invalid extra input path",
                            )
                            extra_args.extend([flag, str(resolved_path)])
                    else:
                        resolved_path = cls._resolve_user_path(
                            value,
                            roots,
                            directory=is_dir,
                            error_message="invalid extra input path",
                        )
                        extra_args.extend([flag, str(resolved_path)])
                    if flag == "--llm":
                        has_explicit_llm = True
                    continue

                if value is None:
                    continue
                if isinstance(value, bool):
                    if value:
                        extra_args.append(flag)
                    continue
                if isinstance(value, (list, tuple)):
                    for item in value:
                        extra_args.extend([flag, cls._serialize_scalar_extra_value(item)])
                    continue
                extra_args.extend([flag, cls._serialize_scalar_extra_value(value)])

        if llm_path is not None and not has_explicit_llm:
            cmd += ["--llm", str(llm_path)]
        cmd.extend(extra_args)
        return cmd

    @staticmethod
    def _serialize_scalar_extra_value(value: Any) -> str:
        """Validate a structured non-path scalar value and block CLI flag injection."""
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            raise ImageGenerationError("invalid extra_params value")
        if isinstance(value, float) and not math.isfinite(value):
            raise ImageGenerationError("invalid extra_params value")
        text = str(value)
        if not text or "\x00" in text:
            raise ImageGenerationError("invalid extra_params value")
        if text.startswith("-"):
            try:
                parsed = float(text)
            except ValueError:
                raise ImageGenerationError("invalid extra_params value") from None
            if not math.isfinite(parsed):
                raise ImageGenerationError("invalid extra_params value")
        return text


def _content_type_for_format(fmt: str) -> str:
    if fmt == "png":
        return "image/png"
    if fmt == "jpg":
        return "image/jpeg"
    if fmt == "webp":
        return "image/webp"
    return "application/octet-stream"
