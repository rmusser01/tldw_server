# ADR-116: Watchlists feeds pause after repeated failed checks

**Status:** Proposed
**Date:** 2026-11-29
**Decision owner:** Repository maintainer
**Related task:** TASK-15721
**Related plan:** None; stages are recorded in TASK-15721

## Decision

A feed that cannot be reached `COLLECTIONS_FEED_MAX_CONSEC_ERRORS` times in a row (10 by default) is paused: `active` becomes false and `status` becomes `paused:<code>`, or `paused` when there is no HTTP code. The run that pauses it says so in that feed's result.

Only a check that cannot reach the feed counts toward pausing. A check that reaches it, including one with nothing new or with some unreadable articles, sets `last_success_at` and resets the count.

Switching any inactive feed back on clears its error count, its wait and its status. Resetting a feed's wait also clears the count.

A run lists the paused feeds in its scope without counting them as problems, so one paused feed does not make every later run `partial`. A run whose feeds are all paused is `failed`, since nothing was checked. This extends ADR-109.

Feeds switched off by this rule before the status existed are relabelled once, when the database is opened.

## Context

The limit already existed but only set `active` to false and wrote a log line, so a feed went quiet and looked as if the user had switched it off. A check that found nothing new did not reset the count, so ten failures spread over months paused a working feed. Switching it back on kept the count, so one more failure paused it again.

## Alternatives considered

| Option | Reason |
| --- | --- |
| Count every paused feed as a run problem | Every run stays `partial` until the user acts, which hides new problems. |
| Retry paused feeds slowly forever | Keeps requesting addresses that are gone, and never asks the user to fix them. |
| A separate pause table or column | `status` already carries the last result and is free-form, so clients need no new field to see it. |

## Consequences

Paused feeds appear in Needs attention and can be resumed from the Feeds table or Feed health. API clients see `paused` statuses on inactive sources. `Source` gains `last_success_at`, `consec_errors`, `consec_not_modified` and `defer_until`.
