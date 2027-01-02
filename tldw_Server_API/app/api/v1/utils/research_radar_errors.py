"""Shared errors for Radar operations on both Watchlists routers."""

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException
from pydantic import ValidationError


@contextmanager
def radar_errors() -> Iterator[None]:
    """Translate known service failures without disclosing query or provider data."""
    try:
        yield
    except KeyError:
        raise HTTPException(404, "radar_not_found") from None
    except ValueError as exc:
        code = (
            str(exc.errors(include_input=False)[0].get("ctx", {}).get("error"))
            if isinstance(exc, ValidationError)
            else str(exc)
        )
        if code not in {
            "openalex_unsupported_filter",
            "arxiv_unsupported_filter",
            "invalid_orcid",
            "invalid_issn",
            "confirm_exact_identities",
            "missing_topic",
            "analysis_target_changed",
        }:
            code = "invalid_radar_request"
        raise HTTPException(422, code) from None
    except RuntimeError:
        raise HTTPException(409, "radar_conflict") from None
