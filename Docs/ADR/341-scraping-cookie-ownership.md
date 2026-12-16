# ADR-341: Scope persisted scraping cookies to their owner

**Status:** Proposed
**Date:** 2026-12-16
**Backfilled from:** not backfilled
**Decision owner:** Web scraping maintainers, pending review
**Related task:** TASK-15721.2697 and TASK-15721.2706
**Related spec/plan:** [Web scraping](../Design/WebScraping.md#stored-scraping-cookies)

## Decision

In multi-user mode, select a persisted scraping cookie profile only by the verified request owner's ID and use it only for matching destinations.

## Context

The enhanced scraper serves concurrent requests through one service. A single
file can carry credentials across unrelated requests, including requests for
sitemaps and links. Restricting edits alone leaves this behavior unchanged.
The queue already receives a server-assigned owner and snapshots each page's
private execution inputs. [ADR-105](105-web-scraping-crawl-and-process-local-job-ownership.md)
describes that ownership boundary.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Share one administrator-managed jar across owners | An edit by one owner would silently change the identity of other requests. |
| Assign the existing file to the first administrator | The file has no trustworthy ownership record. |
| Disable persisted cookies in every deployment | Single-user installations already have one intended owner. |

## Consequences

- Single-user installations retain the existing shared file. Multi-user
  deployments keep one file per owner and ignore the unassigned file. Missing
  identity means no persisted cookies. Caller-supplied values remain request-local.
- Administrators manage their own profile. Exact registration reads expose
  names and counts only. There is no cross-user profile selector.
- A job carries only cookies selected for its destination. HTTP and Playwright
  share the same selection rules. Owner identity never overrides URL scope.
- The files remain sensitive local state. The owner ID digest is a filename
  component and provides no encryption. Upgrades require deliberate registration
  of the appropriate profile as described in the operator guide.
