"""HTTP conflict and replay metadata shared by the three keyed Evaluations creates."""

import sqlite3

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.api.v1.utils.evaluation_errors import create_error_response
from tldw_Server_API.app.core.DB_Management.backends.base import ConnectionUnavailableError, DatabaseError
from tldw_Server_API.app.core.DB_Management.evaluation_creation import CreateConflict
from tldw_Server_API.app.core.Evaluations.keyed_creation import create_resource


async def keyed_create(service, entity, key, owner, payload, response, **options):
    try:
        result = await create_resource(service, entity, key, owner, payload, **options)
    except CreateConflict:
        raise HTTPException(status_code=409, detail="Idempotency key conflicts with this request.") from None
    except ConnectionUnavailableError:
        raise  # the app answers 503
    except (sqlite3.DatabaseError, DatabaseError):
        logger.error("Failed to persist keyed evaluation creation")
        raise create_error_response(
            message="Evaluation idempotency storage unavailable",
            status_code=500,
            error_type="server_error",
        ) from None
    if result.replay and response is not None:
        try:
            response.headers["X-Idempotent-Replay"] = "true"
            response.headers["Idempotency-Key"] = key
        except (AttributeError, TypeError, ValueError):
            logger.debug("Failed to set evaluation creation replay headers")
    return result.row
