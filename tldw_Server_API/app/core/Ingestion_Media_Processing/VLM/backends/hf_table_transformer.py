from __future__ import annotations

import io
import os
from typing import Any

from ..base import VLMBackend, VLMDetection, VLMResult
from ..resource_cache import use_resource


class HFTableTransformerBackend(VLMBackend):
    """
    Hugging Face Table Transformer detector backend.

    Uses microsoft/table-transformer-detection (DETR) via transformers to detect tables.

    Environment variables:
      - VLM_TABLE_MODEL_NAME: HF model id or local path (default: 'microsoft/table-transformer-detection')
      - VLM_TABLE_REVISION: Optional git revision/sha
    """

    name = "hf_table_transformer"
    provider_modules = ("transformers", "PIL.Image")

    def __init__(self, model_name: str | None = None, revision: str | None = None) -> None:
        model_name = model_name or os.getenv("VLM_TABLE_MODEL_NAME")
        self._model_name = model_name if model_name is not None else "microsoft/table-transformer-detection"
        self._revision = revision or os.getenv("VLM_TABLE_REVISION")
        # Detection threshold: docs often use 0.9 for high precision
        try:
            self._threshold = float(os.getenv("VLM_TABLE_THRESHOLD", "0.9"))
        except (TypeError, ValueError):
            self._threshold = 0.9

    @classmethod
    def available(cls) -> bool:
        try:
            import transformers  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            return False
        return True

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self._model_name,
            "revision": self._revision,
            "available": self.available(),
            "threshold": self._threshold,
        }

    def process_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> VLMResult:
        key = (self.name, self._model_name, self._revision, self._threshold)
        with use_resource(key, lambda: _Detector(self._model_name, self._revision, self._threshold)) as detector:
            return detector.detect(image_bytes, context)


class _Detector:
    """Own a fully initialized model and processor for serialized inference."""

    def __init__(self, model_name: str, revision: str | None, threshold: float) -> None:
        self._threshold = threshold
        self._id2label: dict[int, str] = {}
        from transformers import AutoImageProcessor

        # As before, the operator selects the revision for the processor and both model loaders.
        self._processor = AutoImageProcessor.from_pretrained(model_name, revision=revision)  # nosec B615

        # Prefer the specific TableTransformerForObjectDetection class when available
        try:
            from transformers import TableTransformerForObjectDetection

            self._model = TableTransformerForObjectDetection.from_pretrained(model_name, revision=revision)  # nosec B615
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            from transformers import AutoModelForObjectDetection  # fallback

            self._model = AutoModelForObjectDetection.from_pretrained(model_name, revision=revision)  # nosec B615

        try:
            # Populate id2label mapping when present
            cfg = getattr(self._model, "config", None)
            if cfg and getattr(cfg, "id2label", None):
                # Normalize to int keys -> str labels
                self._id2label = {int(k): str(v) for k, v in cfg.id2label.items()}
        except (AttributeError, TypeError, ValueError):
            self._id2label = {}

    def detect(self, image_bytes: bytes, context: dict[str, Any] | None) -> VLMResult:
        # Load PIL image
        from PIL import Image

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt")
        outputs = self._model(**inputs)

        # Post-process
        target_sizes = [image.size[::-1]]  # (height, width)
        results = self._processor.post_process_object_detection(
            outputs, threshold=self._threshold, target_sizes=target_sizes
        )[0]

        detections: list[VLMDetection] = []
        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            # Convert tensors
            s = float(score.detach().cpu().item())
            lbl = int(label_id.detach().cpu().item())
            bbox = [float(x) for x in box.detach().cpu().tolist()]  # [x0,y0,x1,y1]
            # Use model-provided labels when available; default to 'table'
            label_text = self._id2label.get(lbl, "table")

            md = {"page": (context or {}).get("page"), "label_id": lbl}
            detections.append(VLMDetection(label=label_text, score=s, bbox=bbox, metadata=md))

        return VLMResult(detections=detections, texts=None, extra={"page": (context or {}).get("page")})
