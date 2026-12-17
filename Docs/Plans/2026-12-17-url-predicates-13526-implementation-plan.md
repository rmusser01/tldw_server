# Implementation Plan: URL predicates out of the page parsers (TASK-13526)

Branch: `codex/13526-url-predicates` (stacked on `codex/13526-client-overlap-c1`, PR #5849)
ADR check: **ADR required: no.** A dependency move inside `packages/ui/src/parser`; sets no rule.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- Five URL predicates (`isTweet`, `isTwitterTimeline`, `isTwitterProfile`, `isAmazonURL`,
  `isWikipedia`) are defined in the parser modules that need cheerio or turndown. The only
  non-test users are `libs/get-html.ts` and `libs/get-tab-contents.ts`, which already load those
  parsers lazily and keep a private host regex in front of each lazy import to avoid loading
  cheerio for ordinary pages.
- So each site has two descriptions of the same thing: the private regex and the predicate.
  The private ones are looser (`/twitter\.com|x\.com/`), so a `twitter.com` profile loads the
  Twitter parser and then uses none of it.
- Two findings, recorded on TASK-13526 and deliberately left alone here because each is a
  behavior decision: `isTwitterProfile` tests two identical `x.com` patterns, so a `twitter.com`
  profile never matches; and `https://x.com/home` matches the profile check, which
  `get-tab-contents.ts` asks first.

## Stage 1 — Tests first
**Goal**: Characterize today's dispatch, and state the one intended change.
**Changes**:
1. `parser/__tests__/url-predicates.test.ts`: table-driven cases for the five predicates. Red
   until the module exists.
2. `libs/__tests__/get-tab-contents.dispatch.test.ts` and `libs/__tests__/get-html.dispatch.test.ts`:
   which parser runs for which URL, and which parser modules load. They pass on today's code for
   every output. One case per file is red today and is the point of the slice: a `twitter.com`
   profile no longer loads the Twitter parser.
**Status**: Complete. The harness took three tries to assert "not loaded". Counting factory calls
fails because a factory runs once per registry, and a throwing factory fails for the same reason
once the module is cached. What works: `vi.resetModules()` then `vi.doMock` with a factory that
throws. Against the unmodified code the predicate suite is red (no module) and each dispatch suite
is red on exactly its "not loaded" case.

The characterization cases found behavior the plan had not predicted, and they record it:
in `get-tab-contents.ts` the profile check matches every `x.com` path and is asked first, so an
`x.com` tweet and the `x.com` home timeline both go to `parseTweetProfile`, and only
`twitter.com/home` reaches the timeline parser. `get-html.ts` asks the timeline check first.

## Stage 2 — One home for the predicates
**Goal**: New `parser/url-predicates.ts` with the five functions moved verbatim and no imports.
The three parser modules re-export theirs. The two libs import the predicates statically, decide
with them, and lazy-import only the parse function they need.
**Success Criteria**: every Stage 1 case green; no output changes for any URL; first-load JS of the
WebUI unchanged (the predicates have no imports).
**Status**: Complete. 22 lines added and 44 removed across five files, plus the new module.

## Stage 3 — Verification
**Goal**: Evidence the change is safe to merge.
**Success Criteria**: six static gates pass; the three new suites pass; the existing parser tests
pass.
**Status**: Complete (9b08523eeea).

- `bunx vitest run` on the three new suites and `parser/__tests__/default.test.ts`: 4 files, 36 tests, all pass.
- The three suites that mention these libraries (`service-prompts`, `useMessage.service-prompts`,
  `useMessage.history-selection`): 3 files, 374 tests, all pass.
- Six static gates pass. Import ratchet: 6,817 files, 4 cycles against 4 baselined; boundaries 2 entries,
  0 violations. Shared-UI lint: 6,988 files, 0 failures. WebUI lint: 0 errors, 198 warnings, unchanged.

## Out of scope
- The two findings above: changing either changes what users get for a URL.
