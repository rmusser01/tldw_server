"""Translate personal collection errors for native and sync requests."""

from contextlib import contextmanager

from fastapi import HTTPException

from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bindings


@contextmanager
def collection_errors():
    try:
        yield
    except bindings.BookmarkEpochError:
        raise HTTPException(412, "The Collections database has changed.") from None
    except bindings.BookmarkSelectionError:
        raise HTTPException(403, "Personal collection exchange is unavailable for this binding.") from None
    except bindings.BookmarkConflict:
        raise HTTPException(409, "The collection has changed. Review its current revision.") from None
    except KeyError:
        raise HTTPException(404, "Personal collection not found.") from None
    except ValueError:
        raise HTTPException(422, "Invalid personal collection request.") from None
