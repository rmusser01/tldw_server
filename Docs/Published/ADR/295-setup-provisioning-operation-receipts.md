# ADR-295: Identify setup provisioning runs throughout polling

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** Not backfilled
**Decision owner:** Setup maintainers
**Related tasks:** TASK-15721.1471 and TASK-15721.1472
**Related design:** [First-time model readiness setup](https://github.com/rmusser01/tldw_server/blob/dev/Docs/superpowers/specs/2026-05-18-first-time-model-readiness-setup-design.md)

## Decision

First-run and admin setup persist a receipt for each accepted provisioning operation before dispatch. The installer publishes progress against that ID. The HTTP acceptance response includes a URL for that operation, which remains usable while other operations run.

## Context

Two simultaneous requests can select the same plan. Matching on plan contents allowed an older completion to satisfy a new request. Updating the global readiness file during polling also let a delayed response overwrite another operation.

## Alternatives considered

| Option | Tradeoff |
| --- | --- |
| Keep a single latest installer snapshot | A faster run can hide the result of an overlapping run. |
| Move setup provisioning to the Jobs service | This would change how first-run setup bootstraps workers and storage. The existing setup design runs accepted work as a local background task. |

## Consequences

The qualified status URL reads its own receipt. The unqualified URL continues to report the latest readiness selection. Setup keeps the existing first-run and admin access checks. [ADR-019](019-security-request-edge-middleware.md)

The store writes receipts beside the existing readiness JSON and serializes changes to each receipt. A completed or failed operation keeps its terminal result. Each provision creates one receipt file. An interrupted background run carries instructions for an explicit retry. If persistence fails temporarily after acceptance, the publishing process can continue serving the latest progress and retry the write. Other processes can see that progress once persistence succeeds.
