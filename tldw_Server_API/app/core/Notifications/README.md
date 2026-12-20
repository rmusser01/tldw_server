# Notifications

The Notifications core package contains delivery helpers for user-facing
events and generated outputs. It handles bounded email delivery through AuthNZ
and Chatbook persistence. Endpoint, scheduler, reminder, SSE, and Jobs worker
packages own the broader notification control plane.

## Start Here

- Core services: `service.py` and `email_delivery.py`.
- API endpoint: `app/api/v1/endpoints/notifications.py`.
- Related reminder endpoint/services: `app/api/v1/endpoints/reminders.py`,
  `app/services/reminders_scheduler.py`, and
  `app/services/reminder_jobs_worker.py`.
- Tests: `tests/Notifications/`.

## Responsibilities

- Send bounded email through the AuthNZ email service and report masked
  per-recipient status.
- Store generated content as Chatbook documents when requested by Watchlists or
  other workflows.
- Provide formatting helpers for notification email content.
- Keep delivery failures structured rather than raising raw provider exceptions
  into callers.

## Module Map

- `service.py` defines `NotificationsService` and `NotificationResult` for email
  and Chatbook delivery.
- `email_delivery.py` contains email formatting and a compatibility
  `send_notification_email()` helper that delegates to AuthNZ email delivery.

## How It Connects

- Watchlists uses Notifications to deliver report outputs by email or Chatbook.
- Reminders enqueue notification work through scheduler and worker services
  outside this core package.
- AuthNZ owns email provider configuration and message sending.
- Chat document generation and ChaChaNotes DB persistence are used for Chatbook
  delivery.

The Jobs notifications bridge reads completed and failed Jobs events in event-ID order and applies the recipient’s notification preferences. Each lease token includes `JOBS_NOTIFICATIONS_LEASE_OWNER_ID` (or its default PID label), a unique service instance ID, and the current poll generation. Long batches renew the live lease and checkpoint their completed prefix. A poll that loses its lease reports `checkpointed=false` and the stored cursor. A replacement can replay an uncheckpointed event using its existing notification deduplication key.

During an upgrade, drain bridge processes from the previous version before starting the new ones. The previous checkpoint writer can replace a live lease without checking its identity.

## Inbox delivery and snoozes

The event stream reopens Collections after recoverable polling failures and retries from its last emitted notification ID. A terminal producer failure ends the response so clients can reconnect with `Last-Event-ID`. Disconnecting cancels and joins the producer.

The snoozed inbox counts and pages active one-time links inside one read snapshot, ordered by notification creation time and ID descending. The earliest explicit link reserves a task even before dismissal. Archived dismissed owners remain eligible. Only unlinked historical snooze reminders use the legacy signature and nearest-time matching rules across pages.

## Extension Points

- Add a new core delivery channel by adding a focused method returning
  `NotificationResult`, then wire it from endpoint/service code.
- Keep channel-specific provider credentials outside this module; use the owning
  integration or AuthNZ provider.

## Testing

- Core delivery: `tests/Notifications/test_notifications_service.py` and
  `tests/Notifications/test_email_delivery.py`.
- API/SSE/lifecycle: `tests/Notifications/test_notifications_api.py`,
  `tests/Notifications/test_notifications_sse.py`, and
  `tests/Notifications/test_notifications_service_lifecycle.py`.
- Reminder and bridge flows: `tests/Notifications/test_reminders_api.py`,
  `tests/Notifications/test_reminder_jobs_worker.py`, and
  `tests/Notifications/test_companion_reflection_notifications.py`.

## Gotchas

- Email delivery is often partially successful. Preserve masked per-recipient
  details when aggregating status.
- Keep fanout and attachment limits at this service boundary so new callers
  inherit safe defaults.
- Chatbook delivery writes to the per-user ChaChaNotes DB; use temp DB fixtures
  in tests.
