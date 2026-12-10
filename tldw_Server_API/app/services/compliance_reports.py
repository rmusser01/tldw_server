"""Render compliance reports using the same posture data as the dashboard."""

from datetime import datetime, timezone
from typing import Any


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
