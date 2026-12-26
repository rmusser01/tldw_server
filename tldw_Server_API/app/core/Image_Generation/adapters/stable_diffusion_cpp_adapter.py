"""stable-diffusion.cpp backend adapter."""

from __future__ import annotations

import os
import subprocess  # nosec B404 # Required for configured local stable-diffusion.cpp binary invocation.
import tempfile
from pathlib import Path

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

# Input flags mapped by the stable-diffusion.cpp setup guide.
_INPUT_FLAGS = {"-m", "--model", "--diffusion-model", "--vae", "--llm", "--lora-model-dir"}


class StableDiffusionCppAdapter:
    name = "stable_diffusion_cpp"
    supported_formats = {"png", "jpg", "webp"}

    def __init__(self) -> None:
        self._config = get_image_generation_config()

    def generate(self, request: ImageGenRequest) -> ImageGenResult:
        logger.info("stable-diffusion.cpp: generation started")
        try:
            result = self._generate(request)
        except ImageGenerationError as exc:
            logger.warning("stable-diffusion.cpp: generation failed ({})", type(exc).__name__)
            raise
        except OSError:
            logger.warning("stable-diffusion.cpp: generation failed (I/O error)")
            raise ImageGenerationError("stable-diffusion.cpp I/O error") from None
        logger.info("stable-diffusion.cpp: generation completed")
        return result

    def _generate(self, request: ImageGenRequest) -> ImageGenResult:
        binary_path = self._resolve_path(self._config.sd_cpp_binary_path, "sd_cpp_binary_path")
        if not os.access(binary_path, os.X_OK):
            raise ImageBackendUnavailableError("sd_cpp_binary_path is not executable")
        if self._config.sd_cpp_diffusion_model_path:
            diffusion_model_path = request.model or self._config.sd_cpp_diffusion_model_path
            resolved_model_path = self._resolve_path(diffusion_model_path, "sd_cpp_diffusion_model_path")
            model_flag = "--diffusion-model"
        else:
            model_path = request.model or self._config.sd_cpp_model_path
            resolved_model_path = self._resolve_path(model_path, "sd_cpp_model_path")
            model_flag = "--model"
        vae_path = None
        if self._config.sd_cpp_vae_path:
            vae_path = self._resolve_path(self._config.sd_cpp_vae_path, "sd_cpp_vae_path")
        lora_paths = [
            self._resolve_path(path, "sd_cpp_lora_paths", directory=True)
            for path in self._config.sd_cpp_lora_paths
            if str(path).strip()
        ]
        output_format = request.format.lower()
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
        extra_params = dict(request.extra_params or {})
        if "llm" not in extra_params and self._config.sd_cpp_llm_path:
            extra_params["llm"] = self._config.sd_cpp_llm_path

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
                lora_paths=lora_paths,
                extra_params=extra_params,
                device=self._config.sd_cpp_device,
            )
            try:
                result = subprocess.run(  # nosec B603 # cmd is an argv list for a configured local binary; shell=False.
                    cmd,
                    cwd=str(binary_path.parent),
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

            with output_path.open("rb") as output:
                content = output.read(self._config.acquisition_max_bytes + 1)

        content_type = _content_type_for_format(output_format)
        content, content_type = validate_and_convert_image_output(
            content,
            content_type,
            output_format,
            max_pixels=self._config.max_pixels,
            max_bytes=self._config.acquisition_max_bytes,
        )
        return ImageGenResult(content=content, content_type=content_type, bytes_len=len(content))

    @staticmethod
    def _resolve_path(raw_path: str | None, label: str, *, directory: bool = False) -> Path:
        """Resolve from the server cwd before launching in the executable's directory."""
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

    @classmethod
    def _resolve_extra_paths(cls, args: list[str]) -> list[str]:
        """Normalize documented input flags, including raw --flag=value arguments."""
        resolved = []
        tokens = iter(args)
        for token in tokens:
            flag, separator, value = token.partition("=")
            if flag not in _INPUT_FLAGS:
                resolved.append(token)
                continue
            raw_path = value if separator else next(tokens, None)
            path = cls._resolve_path(raw_path, flag, directory=flag == "--lora-model-dir")
            if separator:
                resolved.append(f"{flag}={path}")
            else:
                resolved.extend([flag, str(path)])
        return resolved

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
        lora_paths: list[Path],
        extra_params: dict,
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

        extra_args = []
        if isinstance(extra_params, dict):
            reserved = {
                "prompt",
                "negative_prompt",
                "width",
                "height",
                "steps",
                "cfg_scale",
                "seed",
                "sampler",
                "model",
                "format",
            }
            for key, value in extra_params.items():
                if key in reserved:
                    continue
                if key == "cli_args" and isinstance(value, (list, tuple)):
                    extra_args.extend([str(v) for v in value])
                    continue
                flag = f"--{str(key).replace('_', '-')}"
                if isinstance(value, bool):
                    if value:
                        extra_args.append(flag)
                    continue
                if isinstance(value, (list, tuple)):
                    for item in value:
                        extra_args.extend([flag, str(item)])
                    continue
                extra_args.extend([flag, str(value)])
        cmd.extend(cls._resolve_extra_paths(extra_args))
        return cmd


def _content_type_for_format(fmt: str) -> str:
    if fmt == "png":
        return "image/png"
    if fmt == "jpg":
        return "image/jpeg"
    if fmt == "webp":
        return "image/webp"
    return "application/octet-stream"
