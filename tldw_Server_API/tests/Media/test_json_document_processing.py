import json

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("chunking", [False, True])
def test_process_documents_accepts_json(client_with_single_user, chunking):

    client, _ = client_with_single_user

    payload = {"project  name": "two  spaces", "project name": [{"label": " 新  年\t "}, None, True, 3]}
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    files = [("files", ("example.json", data, "application/json"))]

    resp = client.post(
        "/api/v1/media/process-documents",
        files=files,
        data={
            "perform_analysis": "false",
            "perform_chunking": str(chunking).lower(),
            "chunk_method": "paragraphs",
            "chunk_size": "500",
            "chunk_overlap": "0",
        },
    )

    assert resp.status_code in (200, 207), resp.text
    out = resp.json()
    assert isinstance(out.get("results"), list) and out["results"], out
    item = out["results"][0]
    assert item.get("status") in ("Success", "Warning"), item
    assert item.get("media_type") == "document", item
    # Ensure content is pretty-printed JSON or at least non-empty
    content = item.get("content")
    assert isinstance(content, str) and content.strip().startswith("{")
    assert json.loads(content) == payload  # nosec B101 -- Assert semantic equality after conversion.
    assert content == json.dumps(payload, ensure_ascii=False, indent=2)  # nosec B101 -- Established pretty output.
    assert [json.loads(chunk["text"]) for chunk in item["chunks"]] == [payload]  # nosec B101 -- One complete chunk.
    # Ensure metadata carries JSON summary when available
    meta = item.get("metadata") or {}
    raw = (meta.get("raw") or {}) if isinstance(meta, dict) else {}
    # json_top_type may be present when JSON parsed successfully
    if isinstance(raw, dict):
        assert raw.get("json_top_type") in (None, "object", "array")
