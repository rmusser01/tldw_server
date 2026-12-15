# audio_tokenizer.py
# Description: Audio tokenizer encode/decode endpoints.
import io
from typing import Any, Optional

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.datastructures import UploadFile

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit, get_request_user, TokenScopeGuard, User

from tldw_Server_API.app.api.v1.schemas.audio_schemas import (
    AudioTokenizerDecodeRequest,
    AudioTokenizerEncodeRequest,
    AudioTokenizerEncodeResponse,
)
from tldw_Server_API.app.core.Audio.error_payloads import _http_error_detail
from tldw_Server_API.app.core.Audio.tokenizer_service import (
    _decode_base64_payload,
    _enforce_payload_limit,
    _enforce_payload_size,
    _first_adapter_value,
    _normalize_tokens,
    _read_audio_from_bytes,
    _resolve_tokenizer_frame_rate,
    _resolve_tokenizer_sample_rate,
    _serialize_audio_output,
    _serialize_tokens,
)
from tldw_Server_API.app.core.Logging.log_context import ensure_request_id
import tldw_Server_API.app.core.Audio.tokenizer_service as _tokenizer_service

router = APIRouter(
    tags=["Audio"],
    responses={
        404: {"description": "Not found"},
        401: {"description": "Unauthorized"},
        429: {"description": "Rate limit exceeded"},
    },
)


@router.post(
    "/tokenizer/encode",
    summary="Encode audio into Qwen3-TTS tokens",
    responses={503: {"description": "Audio tokenizer is busy"}},
    dependencies=[
        Depends(check_rate_limit),
        Depends(
            TokenScopeGuard(
                "audio.tokenizer",
                require_if_present=True,
                endpoint_id="audio.tokenizer.encode",
                count_as="call",
            )
        ),
    ],
)
async def encode_audio_tokenizer(
    request: Request,
    current_user: User = Depends(get_request_user),
):
    request_id = ensure_request_id(request)
    settings = _tokenizer_service._get_qwen3_tokenizer_settings()
    tokenizer_model = settings["tokenizer_model"]
    # Response format label, not a credential.
    token_format = "list"  # nosec B105
    sample_rate_hint: Optional[int] = None
    audio_input: bytes | str

    content_type = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in content_type:
        async with request.form() as form:
            upload = form.get("file") or form.get("audio")
            if not isinstance(upload, UploadFile):
                raise HTTPException(
                    status_code=400,
                    detail=_http_error_detail("Missing audio file in multipart form", request_id),
                )
            limit_mb = settings["tokenizer_max_payload_mb"]
            if upload.size is not None:
                _enforce_payload_size(upload.size, limit_mb, request_id)
            # A parser or alternate transport can omit the size.
            audio_input = await upload.read(limit_mb * 1024 * 1024 + 1 if limit_mb > 0 else -1)
            tokenizer_model = str(form.get("tokenizer_model") or tokenizer_model)
            token_format = str(form.get("token_format") or token_format)
            try:
                if form.get("sample_rate") is not None:
                    sample_rate_hint = int(form["sample_rate"])
            except (TypeError, ValueError):
                sample_rate_hint = None
    else:
        try:
            payload = AudioTokenizerEncodeRequest(**(await request.json()))
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=_http_error_detail("Invalid JSON payload", request_id, exc=exc),
            ) from exc
        audio_input = payload.audio_base64
        tokenizer_model = payload.tokenizer_model or tokenizer_model
        token_format = payload.token_format or token_format
        sample_rate_hint = payload.sample_rate

    return await _tokenizer_service.run_tokenizer_work(
        _encode_audio,
        audio_input,
        tokenizer_model,
        token_format,
        sample_rate_hint,
        settings,
        request_id=request_id,
    )


def _encode_audio(
    request_id: str,
    audio_input: bytes | str,
    tokenizer_model: str,
    token_format: str,
    sample_rate_hint: Optional[int],
    settings: dict[str, Any],
) -> JSONResponse:
    """Decode the input, run the adapter and render its response on the inference worker."""
    audio_bytes = (
        _decode_base64_payload(audio_input, request_id=request_id)
        if isinstance(audio_input, str)
        else audio_input
    )
    if token_format not in {"list", "base64"}:
        raise HTTPException(
            status_code=400,
            detail=_http_error_detail("token_format must be 'list' or 'base64'", request_id),
        )

    _enforce_payload_limit(audio_bytes, settings["tokenizer_max_payload_mb"], request_id)
    audio_data, sample_rate, duration_seconds = _read_audio_from_bytes(
        audio_bytes, sample_rate_hint, request_id
    )

    max_audio_seconds = settings["tokenizer_max_audio_seconds"]
    if max_audio_seconds > 0 and duration_seconds > max_audio_seconds:
        raise HTTPException(
            status_code=413,
            detail=_http_error_detail(
                f"Audio too long ({duration_seconds:.2f}s, max {max_audio_seconds}s)",
                request_id,
            ),
        )

    tokenizer = _tokenizer_service._cached_qwen3_tokenizer(tokenizer_model, settings["auto_download"])
    encode_fn = getattr(tokenizer, "encode", None)
    if not callable(encode_fn):
        raise HTTPException(
            status_code=501,
            detail="Tokenizer backend does not expose encode()",
        )

    try:
        tokens_raw = encode_fn(audio_data, sample_rate=sample_rate)
    except TypeError:
        try:
            tokens_raw = encode_fn(audio_data, sample_rate)
        except TypeError:
            tokens_raw = encode_fn(audio_data)

    tokens, frame_rate = _normalize_tokens(tokens_raw)
    max_tokens = settings["tokenizer_max_tokens"]
    if max_tokens > 0 and len(tokens) > max_tokens:
        raise HTTPException(
            status_code=413,
            detail=_http_error_detail(
                f"Token payload too large ({len(tokens)} tokens, max {max_tokens})",
                request_id,
            ),
        )

    if frame_rate is None:
        frame_rate = _resolve_tokenizer_frame_rate(tokenizer)

    payload_tokens = _serialize_tokens(tokens, token_format)
    response = AudioTokenizerEncodeResponse(
        tokens=payload_tokens,
        token_format=token_format,
        sample_rate=sample_rate,
        frame_rate=frame_rate,
        tokenizer_model=tokenizer_model,
        duration_seconds=duration_seconds,
    )
    return JSONResponse(content=response.model_dump(), headers={"X-Request-Id": request_id})


@router.post(
    "/tokenizer/decode",
    summary="Decode Qwen3-TTS tokens into audio",
    response_class=Response,
    responses={
        503: {"description": "Audio tokenizer is busy"},
        200: {
            "description": "Decoded audio bytes from tokenizer tokens.",
            "content": {
                "audio/wav": {},
                "application/octet-stream": {},
            },
        },
    },
    dependencies=[
        Depends(check_rate_limit),
        Depends(
            TokenScopeGuard(
                "audio.tokenizer",
                require_if_present=True,
                endpoint_id="audio.tokenizer.decode",
                count_as="call",
            )
        ),
    ],
)
async def decode_audio_tokenizer(
    payload: AudioTokenizerDecodeRequest,
    request: Request,
    current_user: User = Depends(get_request_user),
):
    request_id = ensure_request_id(request)
    settings = _tokenizer_service._get_qwen3_tokenizer_settings()
    tokenizer_model = payload.tokenizer_model or settings["tokenizer_model"]

    return await _tokenizer_service.run_tokenizer_work(
        _decode_audio, payload, tokenizer_model, settings, request_id=request_id,
    )


def _decode_audio(
    request_id: str,
    payload: AudioTokenizerDecodeRequest,
    tokenizer_model: str,
    settings: dict[str, Any],
) -> Response:
    """Convert tokens, run the adapter and serialize audio on the inference worker."""
    if isinstance(payload.tokens, str):
        token_bytes = _decode_base64_payload(payload.tokens, request_id=request_id)
        _enforce_payload_limit(token_bytes, settings["tokenizer_max_payload_mb"], request_id)
        tokens = np.frombuffer(token_bytes, dtype=np.int32).tolist()
    elif isinstance(payload.tokens, list):
        token_bytes_len = len(payload.tokens) * 4
        _enforce_payload_size(token_bytes_len, settings["tokenizer_max_payload_mb"], request_id)
        tokens = [int(tok) for tok in payload.tokens]
    else:
        raise HTTPException(
            status_code=400,
            detail=_http_error_detail("tokens must be list[int] or base64 string", request_id),
        )

    max_tokens = settings["tokenizer_max_tokens"]
    if max_tokens > 0 and len(tokens) > max_tokens:
        raise HTTPException(
            status_code=413,
            detail=_http_error_detail(
                f"Token payload too large ({len(tokens)} tokens, max {max_tokens})",
                request_id,
            ),
        )

    tokenizer = _tokenizer_service._cached_qwen3_tokenizer(tokenizer_model, settings["auto_download"])
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        raise HTTPException(
            status_code=501,
            detail="Tokenizer backend does not expose decode()",
        )

    try:
        decoded = decode_fn(tokens)
    except TypeError:
        decoded = decode_fn(tokens=tokens)

    sample_rate = _resolve_tokenizer_sample_rate(tokenizer, 24000)
    audio = decoded
    if isinstance(decoded, tuple) and len(decoded) == 2:
        audio, sample_rate = decoded
    elif isinstance(decoded, dict):
        audio = _first_adapter_value(decoded, "audio", "samples", "pcm")
        sample_rate = int(decoded.get("sample_rate") or sample_rate)

    audio_bytes = _serialize_audio_output(audio, sample_rate, payload.response_format)
    duration_seconds = 0.0
    try:
        if payload.response_format == "pcm":
            duration_seconds = len(audio_bytes) / 2.0 / float(sample_rate or 24000)
        else:
            with sf.SoundFile(io.BytesIO(audio_bytes)) as info:
                duration_seconds = float(len(info)) / float(info.samplerate or sample_rate)
    except Exception:
        duration_seconds = 0.0

    media_type = "audio/wav" if payload.response_format == "wav" else "application/octet-stream"
    headers = {
        "X-Request-Id": request_id,
        "X-Audio-Sample-Rate": str(sample_rate),
        "X-Audio-Duration-Seconds": str(duration_seconds),
        "X-Tokenizer-Model": tokenizer_model,
    }
    return Response(content=audio_bytes, media_type=media_type, headers=headers)
