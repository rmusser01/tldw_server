"""Generate and deliver compliance reports from durable admin schedules."""

import asyncio
import html
import json
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ import compliance_stats, email_service
from tldw_Server_API.app.services import admin_system_ops_service as store


def build_compliance_html_report(posture: dict[str, Any]) -> str:
    """Build a simple HTML compliance report from posture data."""
    score = posture.get("overall_score")
    score_text = f"{score:.0f}/100" if score is not None else "Incomplete"
    mfa = posture.get("mfa_adoption_pct")
    mfa_text = (f"{mfa:.0f}% ({posture['mfa_enabled_count']}/{posture['total_users']} users)"
                if mfa is not None else "Unavailable")
    rotation = posture.get("key_rotation_compliance_pct")
    rotation_text = (f"{rotation:.0f}% ({posture['keys_needing_rotation']} of {posture['keys_total']} need rotation)"
                     if rotation is not None else "Unavailable")
    audit = posture.get("audit_logging_enabled")
    audit_text = "Unverified (20-point audit baseline assumed)" if audit is None else ("Enabled" if audit else "Disabled")

    return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Compliance Report</title></head>
<body style="font-family:sans-serif;max-width:600px;margin:0 auto;padding:20px;">
<h1 style="color:#333;">Compliance Report</h1>
<p>Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p>
<table style="width:100%;border-collapse:collapse;">
<tr><td style="padding:8px;border-bottom:1px solid #eee;font-weight:bold;">Overall Score</td>
<td style="padding:8px;border-bottom:1px solid #eee;">{score_text}</td></tr>
<tr><td style="padding:8px;border-bottom:1px solid #eee;font-weight:bold;">MFA Adoption</td>
<td style="padding:8px;border-bottom:1px solid #eee;">{mfa_text}</td></tr>
<tr><td style="padding:8px;border-bottom:1px solid #eee;font-weight:bold;">Key Rotation</td>
<td style="padding:8px;border-bottom:1px solid #eee;">{rotation_text}</td></tr>
<tr><td style="padding:8px;border-bottom:1px solid #eee;font-weight:bold;">Audit Logging</td>
<td style="padding:8px;border-bottom:1px solid #eee;">{audit_text}</td></tr>
</table>
</body>
</html>"""


async def _deliver_report(schedule_id: str, attempt: dict[str, Any]) -> dict[str, Any]:
    """Send only the reserved recipients and retain the exact body for future retries."""
    claim = attempt["claim"]
    recipients = attempt["recipients"]
    report_format = attempt["format"]
    body = attempt["body"]
    mail = None
    try:
        if body is None:
            posture = await compliance_stats.read_posture()
            body = json.dumps(posture, indent=2) if report_format == "json" else build_compliance_html_report(posture)
            if not await asyncio.to_thread(store.save_report_body, schedule_id, claim, body):
                raise ValueError("delivery_claim_expired")
        mail = email_service.get_email_service()
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Compliance report preparation failed ({})", type(exc).__name__)

    sent = 0
    simulated = 0
    errors = []
    for recipient in recipients:
        if not await asyncio.to_thread(store.record_report_recipient, schedule_id, claim, recipient, "sending"):
            errors.append(f"{recipient}: skipped")
            continue
        status = "failed"
        if mail is not None:
            try:
                accepted = await mail.send_email(
                    to_email=recipient,
                    subject="Compliance Report",
                    html_body=body if report_format == "html" else f"<pre>{html.escape(body)}</pre>",
                    text_body=body if report_format == "json" else None,
                    raise_on_uncertain_delivery=True,
                    _template="compliance_report",
                )
                if accepted:
                    status = "simulated" if mail.provider == "mock" else "sent"
            except Exception as exc:  # noqa: BLE001 - transport plugins raise provider-specific errors after handoff
                # Only the local mock provider rules out a handoff before an exception.
                status = "failed" if getattr(mail, "provider", None) == "mock" else "unconfirmed"
                logger.warning("Compliance report transport outcome {} ({})", status, type(exc).__name__)
        recorded = await asyncio.to_thread(store.record_report_recipient, schedule_id, claim, recipient, status)
        if status == "sent" and recorded:
            sent += 1
        elif status == "simulated" and recorded:
            simulated += 1
        else:
            errors.append(f"{recipient}: {status if recorded else 'unconfirmed'}")
    return {"sent_count": sent, "simulated_count": simulated, "total_recipients": len(recipients), "errors": errors}


async def send_compliance_report(schedule_id: str, *, retry_failed: bool = False) -> dict[str, Any]:
    """Send a manual report or retry only confirmed failures for its last report."""
    attempt = await asyncio.to_thread(store.claim_report_delivery, schedule_id, "retry" if retry_failed else "manual")
    if attempt is None:
        raise ValueError("delivery_in_progress")
    return await _deliver_report(schedule_id, attempt)


async def dispatch_due_reports() -> None:
    """Run enabled, due schedules. Each interval and recipient claim survives a restart."""
    for schedule_id in await asyncio.to_thread(store.list_due_report_schedule_ids):
        try:
            attempt = await asyncio.to_thread(store.claim_report_delivery, schedule_id, "scheduled")
            if attempt:
                await _deliver_report(schedule_id, attempt)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Compliance report schedule {} could not run ({})", schedule_id, type(exc).__name__)
