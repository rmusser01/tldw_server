"""Credential selection for a server-reserved bearer-only ingress path."""

from base64 import b64decode, urlsafe_b64encode
from binascii import Error as Base64Error

from starlette.requests import Request

from tldw_Server_API.app.core.Security.ingress_path import (
    bearer_only_ingress_path as bearer_only_ingress_path,
)
from tldw_Server_API.app.core.Security.ingress_path import (
    classify_bearer_only_ingress as classify_bearer_only_ingress,
)


def select_bearer_jwt(request: Request) -> str | None:
    """Select one compact JWT in canonical base64url form, without ambient credentials."""
    from tldw_Server_API.app.core.AuthNZ.auth_principal_resolver import bearer_credential

    headers = request.headers.getlist("authorization")
    if len(headers) != 1 or "x-api-key" in request.headers:
        return None
    token = bearer_credential(headers[0])
    segments = token.split(".") if token is not None else []
    if len(segments) != 3 or not all(segments):
        return None
    try:
        for segment in segments:
            encoded = segment.encode("ascii")
            decoded = b64decode(encoded + b"=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
            if urlsafe_b64encode(decoded).rstrip(b"=") != encoded:
                return None
    except (Base64Error, UnicodeEncodeError):
        return None
    return token
