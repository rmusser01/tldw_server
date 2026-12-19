# Scheduled task overview

`GET /api/v1/scheduled-tasks` returns the signed-in owner’s reminder tasks, Watchlist jobs and automation definitions, in that order. Each source retains its own ordering. The server reads jobs and definitions in batches, so the overview includes records beyond the first 500. No page parameters are required.

`total` counts the entries in `items`. If `partial` is true, the response includes any readable pages and lists affected sources in `errors`. Refresh before treating a missing task as deleted.

| Error | Meaning |
| --- | --- |
| `reminder_tasks_unavailable`, `watchlist_jobs_unavailable`, `automation_definitions_unavailable` | The server could not read or normalize the source. |
| `watchlist_jobs_truncated`, `automation_definitions_truncated` | The source ended early, repeated an ID or reported inconsistent totals during the read. |

Use an entry’s full `id` with `GET /api/v1/scheduled-tasks/{task_id}` to read a single task. A missing task or a task owned by another user returns HTTP 404.
