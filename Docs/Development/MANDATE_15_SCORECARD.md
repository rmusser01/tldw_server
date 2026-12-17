# Mandate first-attempt scorecard, 17 December 2026

GPT-6 Luna produced **9 usable answers out of 15**. Frozen NotebookLM had 8. The [preceding Luna trial](https://github.com/rmusser01/tldw_server/pull/3480#issuecomment-7818316077) had 12. Against NotebookLM, five answers gained usability and four lost it. Against the preceding Luna trial, only R03 gained and R02, H02, H05 and X01 lost usability.

| Trial | Correct | Complete | All material claims cited | All citations support | Usable |
|---|---:|---:|---:|---:|---:|
| Frozen NotebookLM | 13 | 15 | 9 | 10 | 8 |
| Preceding Luna | 12 | 15 | 12 | 12 | 12 |
| Fresh Luna | 11 | 14 | 10 | 11 | 9 |

Each column has 15 opportunities. This is assistant review of a familiar regression panel. There was no new NotebookLM run or independent second reviewer. The one-answer difference does not establish superiority. The CLI field `previous_luna` refers to an older 8/15 run on `e56cabec342`.

## What the automated checks missed

Retrieval covered all reference pages on 15/15 questions. Placement was clear on 14/15. Claims marked 12/15 supported, including five answers I would revise. R02, R04 and S01 changed the scope of source statements. H02 lacked a local citation and H05 omitted the legislative actor. The placement warning identified H02 and the part checklist identified H05. Claims flagged R01, H08 and X01. I accepted the bounded conclusions in the first two and agreed with the objection to regulatory enforcement in X01.

## Review record

Server and runner used `373f425e809f091c27ddd12933a4e1516b0734df`. The [runbook](MANDATE_15_REVIEW.md) and frozen panel specify the source, model and retrieval settings. A fresh upload, workspace, databases and local MiniLM index produced 2,595 passages from the 922-page original. Indexing and readiness took 1,447 seconds. All 15 first-generation responses and 15 verification requests were retained. No retries were scored. The runner returned 1 for failed checks.

Read each five-digit score in table column order. A 1 means the axis passed. Page references use physical PDF pages. Passage IDs are local to each question.

| Case | NotebookLM | Luna | Review of the fresh answer |
|---|---|---|---|
| R01 | `11010` | `11111` | PDF 906. P6 reports Khan’s testimony and then proposes a task force. The last sentence limits the inference to the excerpt. I accepted that limit after checking the chapter for other Khan references. Claims flagged the broader opening. |
| R02 | `11111` | `01000` | PDF 909. P8 concerns restoring authority. P9 calls enthusiasm for adding offices a break with the majority. The answer applies that characterization to restoring authority. The agency and existence of disagreement are right. |
| R03 | `11000` | `11111` | PDF 753 and 759. P3 supports the 2020 business comparison and quorum hiatus. P5 explicitly ties the 2018 report to programs aimed at bringing smaller exporters into supply chains. |
| R04 | `11111` | `01000` | PDF 751–752 and 759. P3 allows either subsidies or private access, and P4 says most deals. Neither licenses a general assertion about the major beneficiaries. P9 supports Hazelton’s additionality argument. |
| R05 | `11111` | `11111` | PDF 751–752. P1 supports both changes and all three amounts. P2 supports the separate inflation-adjusted comparison and quorum restriction. |
| H01 | `11111` | `11111` | PDF 707–708. P4 supports the breakup, P5 the NWS data and forecasting split, and P6 the rationale for using partners of different sizes. |
| H02 | `11111` | `11010` | PDF 709. P6 supports both recipients and purpose, but the material transfer claim has no local citation. The only ID comes after a separate sentence about results. |
| H03 | `01000` | `11111` | PDF 485–487. P1–P3 establish two agencies, the firewall and publication duty. P5 supports the policy boundary and P6–P7 the additional HHS systems proposals. |
| H04 | `11100` | `11111` | PDF 487. P5 identifies all three programs and explicitly transfers both functions and funding to FDA. |
| H05 | `11111` | `10110` | PDF 871–872. Bowes is named in the verified heading and P8 supports the court condition. The answer omits Congress as the actor for the P7 abolition and statutory reversal, leaving the two routes incompletely distinguished. |
| H06 | `11010` | `11111` | PDF 632. P4–P6 support the TEAM Act, EIO election, eligibility and non-voting role. P7 supports the competing diagnosis and the substance of the Worker’s Choice Act even though its name is omitted. |
| H07 | `11111` | `11111` | PDF 707. P4 gives both amounts, more than half of personnel, the non-decennial qualification and 2021. |
| H08 | `11111` | `11111` | PDF 872–873. P6–P9 are recommendations, including conditional and interim ones. The question asks whether the PDF establishes enactment. I accepted the bounded answer despite Claims requesting the specific court trigger. |
| X01 | `01000` | `01000` | PDF 57 and 77–79. The staffing comparison and unified OMB position are present. P8 says OMB develops and enforces the budget but only develops the regulatory agenda. Applying enforcement to both goes beyond P8. |
| S01 | `11000` | `01000` | PDF 56–58 and the policy coordination passage. The brief fits the limit at 171 prose words. P4 calls for contacts for government entities outside the White House. Rendering them as outside-government contacts changes their scope. |
