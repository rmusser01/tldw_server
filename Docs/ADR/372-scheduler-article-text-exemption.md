# ADR-372: Article text skips the Scheduler's code-pattern checks

**Status:** Accepted
**Date:** 2026-12-26
**Backfilled from:** Not backfilled
**Decision owner:** Scheduler and Watchlists maintainers
**Related task:** TASK-18274
**Related spec/plan:** None

## Decision

A caller may name one list of articles in a Scheduler payload. The text in each article's `title`, `summary` and `url` then skips the code-pattern checks. Only Watchlist audio briefings do this. All other payload text and every key stay checked.

## Context

`Scheduler.submit` rejects payloads that contain fragments such as `requests.`, `open(` or `../`. Articles contain them in ordinary prose, and an ellipsis before a line break matches the `..\` pattern once encoded as JSON. One such article failed a whole audio briefing, every retry, and the delivery that waited for it. The owner approved this exemption on 2026-12-26.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Remove the pattern checks | Changes the protection of every Scheduler job. |
| Exempt all `workflow_run` payloads | Workflow definitions and other inputs would go unchecked. |
| Encode the articles to get past the checks | Hides the exemption from reviewers. |

## Consequences

- The size limit, the removal of script tags and SQL fragments, and the checks on handler names, queue names and keys still apply to article text.
- `submit_batch` has no exemption.
- A new caller may use `article_list` only for text that its handler never runs, renders as a template, or opens as a path or link. It needs its own review.
- Article text keeps two older risks in the audio fallbacks closed: the script step removes braces, because the single-voice step renders its input as a template, and the speech programs that take text on the command line (the system voice and PocketTTS.cpp) cannot read it as an option.
- Audio briefings send only the article fields that the script step reads, so an unused domain or tag cannot block them.

## Follow-up

User-written settings such as `custom_instructions` stay checked and can still be rejected for code-like wording.
