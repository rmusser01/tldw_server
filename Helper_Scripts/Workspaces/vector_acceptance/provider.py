"""Opt-in real CPU embeddings for the synthetic vector acceptance run only."""

import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from Helper_Scripts.Workspaces.vector_acceptance.seed import QUERY
from pydantic import BaseModel, Field, ValidationError

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Batch(BaseModel):
    """Local API wire format used by indexing and query embedding."""

    model: str
    texts: list[str] = Field(min_length=1, max_length=32)


def create_app(root: Path, encoder: Any) -> FastAPI:
    """Record each arrival and its outcome, never the request content."""
    app = FastAPI(docs_url=None, redoc_url=None)

    def record(entry: str) -> None:
        with (root / "calls").open("a", encoding="ascii") as ledger:
            ledger.write(entry + "\n")

    @app.get("/health")
    def health() -> dict[str, bool]:
        return {"ready": True}

    @app.post("/v1/embeddings")
    async def embed(request: Request) -> dict[str, object]:
        # Parse here, not in FastAPI, so an unusable request is still an arrival.
        record("start")
        kind, outcome = "index", "rejected"
        try:
            batch = Batch.model_validate_json(await request.body())
            if batch.texts == [QUERY]:
                kind = "query"
            if (root / "unavailable").exists():
                outcome = "unavailable"
                raise HTTPException(503, "Acceptance outage")
            if batch.model.removeprefix("local_api:") != MODEL:
                raise HTTPException(400, "Unexpected model")
            outcome = "error"
            rows = await run_in_threadpool(
                encoder.encode, batch.texts, normalize_embeddings=True, show_progress_bar=False
            )
            vectors = rows.tolist()
            outcome = "ok"
            return {"model": MODEL, "embeddings": vectors}
        except ValidationError:
            raise HTTPException(422, "Invalid batch") from None
        finally:
            record(f"{kind}:{outcome}")

    return app


def main() -> None:
    """Load only cached weights and serve on the coordinator's loopback port."""
    import uvicorn
    from sentence_transformers import SentenceTransformer

    root = Path(os.environ["TLDW_VECTOR_UAT_DIR"])
    if not (root / ".vector-uat").is_file():
        raise RuntimeError("Use the isolated vector acceptance runner")
    endpoint = urlsplit(os.environ["TLDW_VECTOR_UAT_EMBED"])
    encoder = SentenceTransformer(MODEL, device="cpu", local_files_only=True)
    uvicorn.run(create_app(root, encoder), host="127.0.0.1", port=endpoint.port, access_log=False)


if __name__ == "__main__":
    main()
