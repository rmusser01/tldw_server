from __future__ import annotations

import asyncio
import os

from loguru import logger

from tldw_Server_API.app.core.Jobs.manager import JobManager


async def run_jobs_crypto_rotate(stop_event: asyncio.Event) -> None:
    """Periodic background rotation of encrypted JSON envelopes in Jobs.

    Controlled by env:
      - JOBS_CRYPTO_ROTATE_SERVICE_ENABLED (true/false)
      - JOBS_CRYPTO_ROTATE_INTERVAL_SEC (default 60)
      - JOBS_CRYPTO_ROTATE_BATCH (default 200)
      - JOBS_CRYPTO_ROTATE_OLD_KEY, JOBS_CRYPTO_ROTATE_NEW_KEY (base64 keys)
      - JOBS_CRYPTO_ROTATE_DOMAIN/QUEUE/JOB_TYPE filters
      - JOBS_CRYPTO_ROTATE_FIELDS (comma: payload,result)
    """
    interval = float(os.getenv("JOBS_CRYPTO_ROTATE_INTERVAL_SEC", "60") or "60")
    batch = int(os.getenv("JOBS_CRYPTO_ROTATE_BATCH", "200") or "200")
    db_url = os.getenv("JOBS_DB_URL", "")
    backend = "postgres" if db_url.startswith("postgres") else None
    old_key = os.getenv("JOBS_CRYPTO_ROTATE_OLD_KEY", "").strip()
    new_key = os.getenv("JOBS_CRYPTO_ROTATE_NEW_KEY", "").strip()
    domain = os.getenv("JOBS_CRYPTO_ROTATE_DOMAIN", "").strip() or None
    queue = os.getenv("JOBS_CRYPTO_ROTATE_QUEUE", "").strip() or None
    job_type = os.getenv("JOBS_CRYPTO_ROTATE_JOB_TYPE", "").strip() or None
    fields_env = os.getenv("JOBS_CRYPTO_ROTATE_FIELDS", "").strip() or "payload,result"
    fields: list[str] = [f.strip() for f in fields_env.split(",") if f.strip() in {"payload", "result"}]
    if not fields:
        logger.warning("Jobs Crypto Rotate Service requires a payload or result field")
        return
    jm = await asyncio.to_thread(JobManager, backend=backend, db_url=db_url)

    def rotate_page(after_id: int | None) -> tuple[int, int | None]:
        with jm.scoped_rls_context(is_admin=True, domain_allowlist=domain, owner_user_id="system"):
            return jm.rotate_encryption_keys_page(
                domain=domain,
                queue=queue,
                job_type=job_type,
                old_key_b64=old_key,
                new_key_b64=new_key,
                fields=fields,
                limit=batch,
                after_id=after_id,
            )

    logger.info("Jobs Crypto Rotate Service: started (interval={}s, batch={})", interval, batch)
    after_id = None
    try:
        while not stop_event.is_set():
            try:
                if old_key and new_key:
                    affected, after_id = await asyncio.to_thread(rotate_page, after_id)
                    if affected:
                        logger.info("Jobs Crypto Rotate Service: re-encrypted {} rows", affected)
            except Exception as e:
                logger.bind(error_type=type(e).__name__).warning("Jobs Crypto Rotate Service page failed")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue
    except Exception as e:
        logger.bind(error_type=type(e).__name__).warning("Jobs Crypto Rotate Service stopped with an error")
    finally:
        logger.info("Jobs Crypto Rotate Service: stopped")
