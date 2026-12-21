# Offline Radar paper search comparison

Run from the repository root in the project environment. The sample contains **simulated data only**. The CLI reads one file and writes JSON to stdout. It makes no provider requests and cannot change a monitor or checkpoint.

```sh
python -m Helper_Scripts.research_radar_coverage \
    tldw_Server_API/tests/Research/fixtures/radar_coverage_simulated.json.example
```

## Preparing a captured comparison

1. Freeze the topic, inclusive publication dates, known works and capture cutoff before examining results. Give this exact selection a stable `corpus` label shared by all three captures. Include independently identified biomedical preprints. Keep credentials, queries, abstracts and full text outside the bundle.
2. Copy the [sample format](../../tldw_Server_API/tests/Research/fixtures/radar_coverage_simulated.json.example). Use `captured` for provenance only after replacing every simulated input. Assign one label per known work and supply all verified aliases. Use scalar `doi`, `arxiv`, `pmid` or `pmcid` identifiers. Record UTC calendar dates as YYYY-MM-DD. Only mark preprints in the biomedical cohort.
3. Enter one normalized paper search capture each for OpenAlex, arXiv and Firecrawl. Preserve all returned rows including duplicates, starting with page 1. Use the expected page count from provider evidence. Record a verified empty response as one empty page. For an unknown end, set `truncated` to true. Supply the total rank limit for ranked searches. Keep creation and update days separate from publication, omitting unknown dates. Set `date_basis` to the date used for filtering, or `unknown`.

## Reading the report

The baseline is the union of OpenAlex and arXiv matches. Incremental recall counts known works seen only in Firecrawl divided by the full known set, repeated separately for biomedical preprints. A null biomedical result means the bundle lacked that cohort. Membership is based on identifiers. A date conflict warns about timing even when identity is clear.

In the simulation, the baseline finds two of four works and Firecrawl adds one biomedical preprint. The missing second arXiv page could change that difference. Firecrawl hits its rank limit and uses update dates. These counts demonstrate the calculation only. Treat unique results as observed differences, especially when captures are incomplete. Resolve gaps and review representative captures and costs before making any provider decision under [ADR-346](../ADR/346-research-radar-citation-watches.md).

## Journal coverage and DOAJ

Use the [Phase 5E decision](../Design/Research_Radar_Journal_Coverage.md) and the [journal example](../../tldw_Server_API/tests/Research/fixtures/radar_journals_simulated.json.example). The CLI accepts a local, normalized JSON file and emits a JSON report. It makes no requests, writes no database records and cannot register a provider.

```sh
python -m Helper_Scripts.research_radar_journal_coverage \
    tldw_Server_API/tests/Research/fixtures/radar_journals_simulated.json.example
```

### Prepare local evidence

1. Obtain opt-in and freeze the pilot before inspecting the results. Record at least 30 consecutive UTC dates in the inclusive `start` and `end` period. Use one opaque `corpus` label for the exact topic, filters, disciplines, date windows, indexing allowance and cutoff shared across providers. Match search semantics manually, including arXiv submission dates and OpenAlex publication dates. Keep the query, credentials, owner identifiers, provider responses, abstracts and full text outside the bundle.
2. Curate `works` independently for at least two disciplines. Use local labels, one per paper. Enter the verified journal publication date, discipline, stable scalar aliases (`doi`, `arxiv`, `pmid`, `pmcid`) and all confirmed journal ISSNs. Use the same primary ISSN first for every paper in one journal. Verify any preprint connection before recording it. Keep references without a DOI in the denominator using another verified alias. If no stable identifier exists, resolve it before interpreting the pilot.
3. Start with `openalex` and `arxiv` captures. Omit `doaj` and `doaj_budget` for a baseline-only report. In `committed`, list only labels actually committed by Radar from the matching baseline runs. A baseline hit that failed collection goes into `pipeline_losses`. Investigate these separately from `baseline_misses`. Reconcile any committed work absent from both captures before comparison.
4. If evaluating DOAJ, agree on the additional request and cost limits in advance. Use the same currency for all costs. Enter integer millionths in `cost_micros`, including failed requests and retries. Record each provider's maximum processing age in whole hours rounded up. Omit the budget if unknown. Never carry over the example limits.
5. For each provider use one `searches` entry per UTC capture day. Preserve the reported result count as `total` and fixed requested page capacity as `page_size`. Record all attempts in order with one-based page numbers, HTTP statuses and every original result row, including repeats. Use empty rows for failures. An observed zero requires one successful empty first page. When the total is unavailable, use the observed row count as a lower bound and set `truncated` to true. Also flag result caps, incomplete windows or other unresolved paging limits. A failed attempt, including HTTP 429, blocks review even when a retry succeeds. Recheck current provider rules before any future acquisition.
6. Retain only normalized article identifiers and ISSNs for each hit. For DOAJ use the article DOI and confirmed journal ISSNs, never the record URL, title or journal name as a paper identifier. Use an empty `ids` object if no supported identifier is available. Missing or inconsistent identifiers make the evidence inconclusive. Use `captured` only for actual observations. Keep the report and bundle local and discard both when the review ends.

### Read the decision

The example contains just one simulated search day. Two of four known works appear in the baseline. Work `b` was lost during collection. DOAJ overlaps on `a` and adds `c` once despite repeated records. Work `d` remains unseen. The observed 25 percentage point gain is a test of the arithmetic only. The example returns `ready_for_review: false`.

Read `blockers` before interpreting the counts. With no DOAJ evidence, combined and incremental recall are null. For partial inputs the differences are provisional. A positive review result only invites inspection of the evidence. The tool cannot verify provenance, search equivalence, completeness of the curated reference list, provider terms or the budget agreement. Inspect those records, outstanding judgments and the per-journal denominators before proposing any integration. No runtime switch is present.

If `unverified_alias` appears, a matched paper also has an identifier missing from the frozen references. Another provider may have returned only that identifier. Check the original evidence, independently verify the alias and repeat the comparison on the corrected reference set before claiming incremental coverage.
