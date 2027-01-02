# Hugging_FaceHandler.py
# Description:
#
# Imports
import asyncio
from pathlib import Path
from threading import Event
from typing import Any, Optional

from tldw_Server_API.app.core.Local_LLM import handler_utils
from tldw_Server_API.app.core.Local_LLM.huggingface_model_store import (
    canonicalize_destination,
    default_directory,
    installed_model,
    publish_model,
)
from tldw_Server_API.app.core.Local_LLM.LLM_Base_Handler import BaseLLMHandler
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import (
    InferenceError,
    ModelDownloadError,
    ModelNotFoundError,
)
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import HuggingFaceConfig
from tldw_Server_API.app.core.Utils.torch_import_guard import (
    can_import_torch_safely,
    safe_import_torch,
)

torch = None
AutoModelForCausalLM = None
AutoTokenizer = None
BitsAndBytesConfig = None
pipeline = None
_TRANSFORMERS_IMPORT_ERROR: Exception | None = None
#
########################################################################################################################
#
# Functions:


class HuggingFaceHandler(BaseLLMHandler):
    def __init__(self, config: HuggingFaceConfig, global_app_config: dict[str, Any]):
        super().__init__(config, global_app_config)
        self.config: HuggingFaceConfig # For type hinting
        self.models_dir = Path(self.config.models_dir)
        if not self.models_dir.exists():
            self.models_dir.mkdir(parents=True, exist_ok=True)
        self.loaded_models: dict[tuple, tuple[Any, Any]] = {}
        self._loading_models: dict[tuple, asyncio.Task[tuple[Any, Any]]] = {}

    @staticmethod
    def _ensure_hf_dependencies() -> tuple[Any, Any, Any, Any, Any]:
        """Load optional Hugging Face deps lazily so app startup doesn't hard-fail."""
        global torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline, _TRANSFORMERS_IMPORT_ERROR

        torch_ok, torch_reason = can_import_torch_safely()
        if not torch_ok:
            raise InferenceError(
                "HuggingFace backend unavailable: torch import preflight failed. "
                "Install/repair torch for this runtime."
            ) from ImportError(torch_reason)

        if any(dep is None for dep in (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline)):
            if _TRANSFORMERS_IMPORT_ERROR is not None:
                raise InferenceError(
                    "HuggingFace backend unavailable: failed to import transformers dependencies. "
                    "Install/repair: transformers accelerate bitsandbytes."
                ) from _TRANSFORMERS_IMPORT_ERROR
            try:
                from transformers import AutoModelForCausalLM as _AutoModelForCausalLM
                from transformers import AutoTokenizer as _AutoTokenizer
                from transformers import BitsAndBytesConfig as _BitsAndBytesConfig
                from transformers import pipeline as _pipeline
            except Exception as exc:  # pragma: no cover - optional dependency failure path
                raise InferenceError(
                    "HuggingFace backend unavailable: failed to import transformers dependencies. "
                    "Install/repair: transformers accelerate bitsandbytes."
                ) from exc
            AutoModelForCausalLM = _AutoModelForCausalLM
            AutoTokenizer = _AutoTokenizer
            BitsAndBytesConfig = _BitsAndBytesConfig
            pipeline = _pipeline
            _TRANSFORMERS_IMPORT_ERROR = None

        if torch is None:
            try:
                _torch = safe_import_torch()
            except Exception as exc:  # pragma: no cover - optional dependency failure path
                raise InferenceError(
                    "HuggingFace backend unavailable: failed to import torch. "
                    "Install/repair: torch torchvision torchaudio."
                ) from exc
            torch = _torch

        return torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

    def _is_path_allowed(self, p: Path) -> bool:
        base_dirs = handler_utils.build_allowed_paths(
            self.models_dir,
            getattr(self.config, "allowed_paths", None),
        )
        return handler_utils.is_path_allowed(p, base_dirs)

    def _freeze_config(self, value: Any) -> Any:
        if isinstance(value, dict):
            return tuple((k, self._freeze_config(v)) for k, v in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(self._freeze_config(v) for v in value)
        return value

    def _quantization_options(self, config: Optional[dict], torch_module: Any) -> dict[str, Any]:
        """Use the same effective settings for the cache key and BitsAndBytesConfig."""
        if config and config.get("load_in_4bit"):
            return {
                "load_in_4bit": True,
                "bnb_4bit_use_double_quant": config.get("bnb_4bit_use_double_quant", True),
                "bnb_4bit_quant_type": config.get("bnb_4bit_quant_type", "nf4"),
                "bnb_4bit_compute_dtype": self._get_torch_dtype(
                    config.get("bnb_4bit_compute_dtype", "torch.bfloat16"), torch_module
                )
                or torch_module.bfloat16,
            }
        if config and config.get("load_in_8bit"):
            return {"load_in_8bit": True}
        return {}

    def _legacy_tokenizer_available(self, directory: Path) -> bool:
        """Recognize unusual legacy vocabularies with the same offline tokenizer used for inference."""
        try:
            _, _, tokenizer, _, _ = self._ensure_hf_dependencies()
            tokenizer.from_pretrained(directory, local_files_only=True)
        except (OSError, ValueError, RuntimeError, TypeError, ImportError, InferenceError):
            return False
        return True

    def _resolve_model_dir(self, model_name_or_path: str | Path) -> Path | None:
        model_name_or_path = str(model_name_or_path)
        candidate = Path(model_name_or_path).expanduser()
        explicit_path = candidate.is_absolute() or model_name_or_path.startswith(("./", "../", "~/"))
        if not explicit_path:
            managed = default_directory(self.models_dir, model_name_or_path)
            if self._is_path_allowed(managed) and installed_model(managed) == (True, model_name_or_path):
                return managed.resolve()
        directory = candidate if candidate.is_absolute() or candidate.is_dir() else self.models_dir / candidate
        if self._is_path_allowed(directory):
            resolved = directory.resolve()
            ready, source = installed_model(resolved, self._legacy_tokenizer_available)
            qualified_name = not explicit_path and model_name_or_path.count("/") == 1
            if ready and (not qualified_name or source == model_name_or_path):
                return resolved
        return None

    def _enforce_cache_limit(self) -> None:
        try:
            max_loaded = int(getattr(self.config, "max_loaded_models", 1) or 1)
        except (TypeError, ValueError):
            max_loaded = 1
        max_loaded = max(1, max_loaded)
        while len(self.loaded_models) > max_loaded:
            oldest_key = next(iter(self.loaded_models))
            del self.loaded_models[oldest_key]

    async def list_models(self) -> list[str]:
        """Lists locally available Hugging Face models (directories in models_dir)."""
        def _list() -> list[str]:
            sources = set()
            local = []
            for directory in self.models_dir.iterdir():
                if not directory.is_dir() or not self._is_path_allowed(directory):
                    continue
                ready, source = installed_model(directory.resolve(), self._legacy_tokenizer_available)
                if ready and source and directory == default_directory(self.models_dir, source):
                    sources.add(source)
                elif ready:
                    local.append(directory)
            names = [str(directory.resolve()) if directory.name in sources else directory.name for directory in local]
            return sorted([*sources, *names])

        return await asyncio.to_thread(_list) if self.models_dir.exists() else []

    async def is_model_available(self, model_name: str) -> bool:
        """Check for a complete local installation through its source or allowed path."""
        return await asyncio.to_thread(self._resolve_model_dir, model_name) is not None

    async def download_model(self, model_identifier: str, save_directory: Optional[str] = None) -> str:
        """Install a complete model and tokenizer, preserving pre-existing destination content."""
        if not model_identifier.strip():
            raise ModelDownloadError("A Hugging Face model identifier is required.")
        destination = (
            self.models_dir / Path(save_directory).expanduser()
            if save_directory else default_directory(self.models_dir, model_identifier)
        )
        destination = canonicalize_destination(destination)
        if not self._is_path_allowed(destination) or not self._is_path_allowed(destination.parent):
            raise ModelDownloadError("Model save path must resolve under allowed directories.")
        cancelled = Event()
        task = asyncio.create_task(asyncio.to_thread(
            publish_model, model_identifier, destination, cancelled, self._ensure_hf_dependencies
        ))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled.set()
            # Native provider calls cannot be interrupted. The worker owns its stage and lock until it drains.
            drained = asyncio.gather(task, return_exceptions=True)
            while not drained.done():
                try:
                    await asyncio.shield(drained)
                except asyncio.CancelledError:
                    continue
            raise
        except (ModelDownloadError, InferenceError):
            raise
        except Exception as exc:
            self.logger.warning("Local Hugging Face model installation failed ({})", type(exc).__name__)
            raise ModelDownloadError(f"Failed to download model '{model_identifier}'.") from exc

    def _get_torch_dtype(self, dtype_str: Optional[str], torch_module: Any = None):
        if torch_module is None:
            torch_module, _, _, _, _ = self._ensure_hf_dependencies()
        if not dtype_str:
            return None
        if dtype_str == "torch.bfloat16":
            return torch_module.bfloat16
        elif dtype_str == "torch.float16":
            return torch_module.float16
        elif dtype_str == "torch.float32":
            return torch_module.float32
        # Add more dtypes if needed
        self.logger.warning(f"Unsupported torch_dtype string: {dtype_str}. Returning None.")
        return None

    async def _load_model_and_tokenizer(
        self, model_name_or_path: str, quantization_config: Optional[dict] = None
    ) -> tuple[Any, Any]:
        """Share one load per resolved installation and quantization on this handler's loop."""
        actual_path = await asyncio.to_thread(self._resolve_model_dir, model_name_or_path)
        if actual_path is None:
            raise ModelNotFoundError("Model directory was not found under allowed HuggingFace model paths.")

        torch_module, auto_model_cls, auto_tokenizer_cls, bits_and_bytes_config_cls, _ = self._ensure_hf_dependencies()
        options = self._quantization_options(quantization_config, torch_module)
        cache_key = (actual_path, self._freeze_config(options))
        if cache_key in self.loaded_models:
            return self.loaded_models[cache_key]
        pending = self._loading_models.get(cache_key)
        if pending is not None:
            return await asyncio.shield(pending)

        self.logger.info(f"Loading model and tokenizer from: {actual_path}")
        bnb_config = bits_and_bytes_config_cls(**options) if options else None

        def load_weights() -> tuple[Any, Any]:
            tokenizer = auto_tokenizer_cls.from_pretrained(actual_path)
            model = auto_model_cls.from_pretrained(
                actual_path,
                device_map=self.config.default_device_map,
                torch_dtype=self._get_torch_dtype(
                    self.config.default_torch_dtype,
                    torch_module=torch_module,
                ),
                quantization_config=bnb_config,
                # low_cpu_mem_usage=True # Can be useful for large models
            )
            return model, tokenizer

        async def load() -> tuple[Any, Any]:
            try:
                return await asyncio.to_thread(load_weights)
            except Exception as exc:
                self.logger.exception(f"Error loading model '{model_name_or_path}': {exc}")
                raise InferenceError(f"Error loading model '{model_name_or_path}': {exc}") from exc

        def finish(task: asyncio.Task[tuple[Any, Any]]) -> None:
            # Observe failures even when all callers have cancelled. An unload may
            # have detached this task and started a replacement for the same key.
            succeeded = not task.cancelled() and task.exception() is None
            if self._loading_models.get(cache_key) is task:
                del self._loading_models[cache_key]
                if succeeded:
                    self.loaded_models[cache_key] = task.result()
                    self._enforce_cache_limit()

        # Register before yielding so simultaneous requests can only join this task.
        pending = asyncio.create_task(load())
        self._loading_models[cache_key] = pending
        pending.add_done_callback(finish)
        return await asyncio.shield(pending)

    async def unload_model(self, model_name_or_path: str) -> None:
        """Evict all quantizations without interrupting callers already loading this model."""

        def cache_paths() -> set[Path]:
            directory = self._resolve_model_dir(model_name_or_path)
            if directory is not None:
                return {directory}
            # Files may have been moved since loading. Only use these fallback
            # paths for eviction, never to open an unverified installation.
            candidate = Path(model_name_or_path).expanduser()
            local = self.models_dir / candidate
            return {
                candidate.resolve(),
                local.resolve(),
                default_directory(self.models_dir, str(model_name_or_path)).resolve(),
            }

        paths = await asyncio.to_thread(cache_paths)
        for key in list(self._loading_models):
            if key[0] in paths:
                del self._loading_models[key]
        keys_to_remove = [key for key in self.loaded_models if key[0] in paths]
        if keys_to_remove:
            for key in keys_to_remove:
                del self.loaded_models[key]
            # Python's garbage collector should handle freeing GPU memory if model/tokenizer are no longer referenced.
            # For more explicit control, especially with CUDA:
            try:
                torch_module, _, _, _, _ = self._ensure_hf_dependencies()
            except InferenceError:
                torch_module = None
            if torch_module is not None and torch_module.cuda.is_available():
                await asyncio.to_thread(torch_module.cuda.empty_cache)
            self.logger.info(f"Model '{model_name_or_path}' unloaded from cache.")
        else:
            self.logger.info(f"Model '{model_name_or_path}' not found in loaded cache, no action taken.")


    async def chat_completion(self,
                              model_name_or_path: str,
                              messages: list[dict[str, str]], # e.g., [{"role": "user", "content": "Hello"}]
                              max_new_tokens: int = 100,
                              temperature: float = 0.7,
                              top_p: float = 0.9,
                              quantization_config: Optional[dict] = None, # e.g. {"load_in_4bit": True}
                              **generation_kwargs) -> str:
        """
        Generates a chat completion using a Hugging Face model.
        Assumes model_name_or_path is a local path or a name of a model in self.models_dir.
        """
        if not messages:
            raise InferenceError("messages must be a non-empty list for chat_completion.")
        model, tokenizer = await self._load_model_and_tokenizer(model_name_or_path, quantization_config)

        def _generate():
            # Apply chat template
            try:
                formatted_chat = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception as e:
                self.logger.warning(f"Could not apply chat template for {model_name_or_path} (possibly missing in tokenizer_config.json or not a chat model): {e}. Using raw concatenation.")
                # Fallback for models without a proper chat template (less ideal)
                formatted_chat = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
                # Add a generic instruction prompt if system message is present
                if messages[0]['role'] == 'system':
                     formatted_chat += "\nassistant:" # Basic prompt for generation

            inputs = tokenizer(formatted_chat, return_tensors="pt", add_special_tokens=False)
            inputs = {key: tensor.to(model.device) for key, tensor in inputs.items()}

            # Generate
            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature if temperature > 0 else None, # Temp 0 can be problematic
                "top_p": top_p if temperature > 0 else None, # top_p ignored if temp is 0
                "do_sample": temperature > 0,
                **generation_kwargs # Allow overriding defaults
            }
            # Filter out None values from gen_kwargs
            gen_kwargs = {k:v for k,v in gen_kwargs.items() if v is not None}


            outputs = model.generate(**inputs, **gen_kwargs)
            decoded_output = tokenizer.decode(outputs[0][inputs['input_ids'].size(1):], skip_special_tokens=True)
            return decoded_output

        try:
            response_text = await asyncio.to_thread(_generate)
            self.logger.debug(f"Hugging Face chat completion successful for {model_name_or_path}.")
            return response_text
        except Exception as e:
            self.logger.error(f"Error during Hugging Face chat completion for '{model_name_or_path}': {e}", exc_info=True)
            raise InferenceError(f"Error during Hugging Face chat completion for '{model_name_or_path}': {e}") from e

    async def text_generation_pipeline(self,
                                  model_name_or_path: str,
                                  prompt: str,
                                  max_length: int = 100,
                                  quantization_config: Optional[dict] = None,
                                  **pipeline_kwargs) -> str:
        """
        Uses the Hugging Face text-generation pipeline. Simpler for basic text generation.
        """
        model, tokenizer = await self._load_model_and_tokenizer(model_name_or_path, quantization_config)

        _, _, _, _, pipeline_fn = self._ensure_hf_dependencies()

        def _generate_with_pipeline():
            # Determine device for pipeline
            device = model.device # Get device from the loaded model

            text_gen_pipeline = pipeline_fn(
                "text-generation",
                model=model, # Use pre-loaded model
                tokenizer=tokenizer, # Use pre-loaded tokenizer
                device=device # Specify device
            )
            # Default pipeline kwargs that can be overridden
            pipe_args = {
                "max_length": max_length,
                "num_return_sequences": 1,
                **pipeline_kwargs
            }
            result = text_gen_pipeline(prompt, **pipe_args)
            return result[0]['generated_text']

        try:
            generated_text = await asyncio.to_thread(_generate_with_pipeline)
            self.logger.debug(f"Hugging Face pipeline generation successful for {model_name_or_path}.")
            return generated_text
        except Exception as e:
            self.logger.error(f"Error during Hugging Face pipeline generation for '{model_name_or_path}': {e}", exc_info=True)
            raise InferenceError(f"Error during Hugging Face pipeline generation for '{model_name_or_path}': {e}") from e

#
# End of Hugging_FaceHandler.py
########################################################################################################################
