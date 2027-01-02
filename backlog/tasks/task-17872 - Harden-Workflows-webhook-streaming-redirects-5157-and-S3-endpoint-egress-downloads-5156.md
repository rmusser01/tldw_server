---
id: TASK-17872
title: Harden Workflows webhook streaming/redirects (#5157) and S3 endpoint egress/downloads
  (#5156)
status: Done
labels:
- backend
- security
- workflows
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retroactive code review of #5157 and #5156 found Critical security issues in Workflows integration adapters: (1) webhook.py uses httpx response.iter_bytes() without Accept-Encoding: identity or bounded decompression, allowing single-chunk decompression bombs to bypass max_bytes; plus unconditional tldw_bounded_response=True disabling 2KB error-body cap when max_bytes=None, uncaught httpx.HTTPError, collapsed encoding/decode dropping body & mislabeling JSON null, fail-open invalid max_bytes, and redirect cross-origin header/downgrade/max_redirects=0 leaks; (2) storage.py accepts unvalidated config.endpoint_url allowing SSRF and AWS credential exfiltration via env/ambient fallback, lacks percent-decoding on file_uri, lacks botocore timeouts/bounded download streaming/dedicated executor, lacks S_ISREG check, and passes mutable context into asyncio.to_thread. ADR required: no (enforces existing SSRF/egress and bounded-response contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Bound webhook response decompression via Accept-Encoding: identity + iter_raw/bounded zlib decompression, gate tldw_bounded_response on max_bytes, catch httpx.HTTPError, fix encoding fallback/JSON flag, fail closed on invalid max_bytes, and harden redirects (cross-origin header strip, scheme downgrade, POST->GET cleanup, max_redirects=0)
- [x] #2 Enforce egress policy and reject env/ambient AWS credential fallback on custom S3 endpoint_url in storage.py, percent-decode file_uri, enforce S_ISREG, add botocore timeouts + bounded streaming download + dedicated executor, and snapshot template inputs before to_thread
- [x] #3 Add deterministic regression tests for decompression bomb, error-body cap, httpx errors, invalid max_bytes, redirect hardening, S3 SSRF/cred exfil, percent-encoded file_uri, non-regular files, and bounded download
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #6011 review fixes: hoisted webhook template/JSON/policy helpers out of run_webhook_adapter (<=447 ceiling), deduplicated HTTP_MAX_REDIRECTS read with safe int parse, routed WORKFLOWS_S3_* reads through config_sections/workflows.py (keeping storage.py=4<=8, webhook.py=11<=11), documented the 4 WORKFLOWS_S3_* vars in Docs/Operations/Env_Vars.md, enforced decompressor.eof + raw-deflate prefix buffering in _decompress_stream_bounded, and guarded template/prev handling in run_s3_upload_adapter.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Hardened workflows webhook and S3 storage adapters (#5157, #5156): bounded decompression via iter_raw + Accept-Encoding: identity, strict max_bytes validation, redirect downgrade and cross-origin header stripping, S3 endpoint egress policy enforcement, blocked ambient credential fallback, percent-decoded file URI regular-file checks, bounded S3 streaming reads and dedicated executor with event-loop template snapshotting. Verified 140/140 tests passed, 0 new ruff/mypy/guard/bandit findings. ADR required: no.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
