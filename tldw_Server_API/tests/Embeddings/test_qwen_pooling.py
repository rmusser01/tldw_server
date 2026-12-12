"""Qwen last-token selection must be invariant to padding and the precision retry."""

from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as embeddings

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("padding", ["left", "right"])
def test_qwen_final_token_is_independent_of_batch_composition(tmp_path, retry, padding):
    config = embeddings.HFModelCfg(model_name_or_path="Qwen/Qwen3-Embedding-0.6B", unload_timeout_seconds=0)
    embedder = embeddings.HuggingFaceEmbedder("test-qwen", config, str(tmp_path))
    embedder.device = torch.device("cpu")

    def tokenize(texts, **kwargs):
        rows = [[4, 9] if text.endswith("short") else [3, 6, 8, 11, 14] for text in texts]
        width = max(map(len, rows))
        padded = []
        for row in rows:
            extra = [0] * (width - len(row))
            padded.append(extra + row if padding == "left" else row + extra)
        ids = torch.tensor(padded)
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

    class PositionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            ids = torch.arange(15).float()
            self.table = torch.nn.Embedding.from_pretrained(torch.stack([ids, ids + 1], dim=-1))

        @property
        def dtype(self):
            return self.table.weight.dtype

        def forward(self, input_ids, attention_mask):
            if self.dtype == torch.bfloat16:
                raise RuntimeError("Got unsupported ScalarType BFloat16")
            return SimpleNamespace(last_hidden_state=self.table(input_ids))

    model = PositionModel()
    if retry:
        model.bfloat16()
    embedder.tokenizer = tokenize
    embedder.model = model
    batch = embedder.create_embeddings(["short", "long"])
    assert model.table.weight.dtype == torch.float32
    np.testing.assert_array_equal(batch, [[9, 10], [14, 15]])
    np.testing.assert_array_equal(batch[:1], embedder.create_embeddings(["short"]))


def test_last_token_pool_handles_mixed_masks_and_unpadded_inputs():
    hidden = torch.arange(24).reshape(3, 4, 2).float()
    mask = torch.tensor([[False, True, True, True], [True, True, False, False], [True, False, True, False]])
    pooled = embeddings._last_token_pool(hidden, mask)
    torch.testing.assert_close(pooled, hidden[[0, 1, 2], [3, 1, 2]])
    torch.testing.assert_close(embeddings._last_token_pool(hidden, None), hidden[:, -1, :])
    torch.testing.assert_close(embeddings._last_token_pool(hidden, torch.zeros_like(mask)), torch.zeros_like(pooled))
