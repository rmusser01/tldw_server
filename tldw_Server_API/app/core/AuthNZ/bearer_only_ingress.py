"""Credential selection for a server-reserved bearer-only ingress path."""

from base64 import b64decode, urlsafe_b64encode
from binascii import Error as Base64Error
from typing import NamedTuple

from starlette.requests import Request

_SCOPE_KEY = "_tldw_bearer_only_ingress"


class _Selection(NamedTuple):
    app: object
    incoming_path: str
    canonical_path: str


def classify_bearer_only_ingress(request: Request) -> None:
    """Freeze the outer app's choice at drain admission, before credential resolution."""
    scope = request.scope
    if _SCOPE_KEY in scope:
        return
    scope[_SCOPE_KEY] = None  # A mounted child must not reclassify ordinary ingress.
    app = scope.get("app")
    app_state = getattr(app, "state", None)
    reserved = getattr(app_state, "_tldw_bearer_only_ingress_path", None)
    if not isinstance(reserved, str) or not reserved.startswith("/") or reserved.endswith("/"):
        return
    path = scope["path"]
    root_path = scope.get("root_path", "")
    if root_path and (path == root_path or path.startswith(root_path + "/")):
        path = path[len(root_path):]
    if path.rstrip("/") == reserved:
        scope[_SCOPE_KEY] = _Selection(app, scope["path"], reserved)


def bearer_only_ingress_path(request: Request) -> str | None:
    """Return the selected policy path only for the same app and incoming request path."""
    scope = request.scope
    selection = scope.get(_SCOPE_KEY)
    if isinstance(selection, _Selection) and selection.app is scope.get("app") and selection.incoming_path == scope.get("path"):
        return selection.canonical_path
    return None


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
