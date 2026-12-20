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
