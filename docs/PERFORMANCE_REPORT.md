# Before and after

"Before" is the original project (the code as it was before this work; not included in the shared ZIP). "After" is this version. Benchmark: 100 held-out questions, written from the PDF with a separate extractor and frozen (SHA-256 in `evaluation/dataset/heldout.sha256`) before the rewrite. A separate 35-question development set was used for tuning.

## Retrieval, complete (90 held-out questions that have a source page)

| Metric | Before | After |
|---|---|---|
| Recall@1 | **0.528** | 0.417 |
| Recall@3 | 0.694 | **0.906** |
| Recall@5 | 0.733 | **0.967** |
| Mean reciprocal rank | 0.680 | **0.701** |
| Recall@5, follow-ups | 0.250 | **1.000** |
| Recall@5, reasoning | 0.700 | **0.867** |
| Recall@5, factual | 0.750 | **1.000** |
| Recall@5, conceptual | 0.933 | **1.000** |
| Recall@5, comparison | 0.900 | **1.000** |
| Recall@5, numerical | 0.700 | **1.000** |
| Recall@5, paraphrase | 0.800 | **0.900** |

Recall@1 fell because table facts come first when a course is named. Recall@3 was 0.950 before the duplicate-facts fix described below, which adds one more fact record ahead of the syllabus passages.

## Answers, real model (Groq gpt-oss-20b)

The free plan allows **100 requests a day**, so the 100-question run is unfinished: 72 answered by the new version, 6 by the original. Unanswered questions are not counted either way.

| Metric (new version, 72 held-out questions) | Result |
|---|---|
| Accuracy (partly correct counts as half) | 92.4% |
| Fully correct, supported and free of invented claims | 84.7% |
| Groundedness | 93.8% |
| Answers containing an invented or wrong claim | 9.7% |
| False refusals | 0.0% |
| Citation accuracy | 94.3% |
| Completeness (automatic) | 96.4% |
| Median / P95 time | 0.589 s / 1.369 s |

Read these with care:
- 21 of the 72 did not use the model (19 table lookups, 2 refusals). They are the easiest questions.
- Not yet covered: most paraphrase and follow-up questions, and most out-of-document questions. The hardest two groups, reasoning and comparison, are covered except X10.
- The original answered only 6 (50.0% correct), too few for a fair before-and-after comparison.
- Reviews were done by the AI assistant that built the system. Please have a person check a sample.

### Changes made after this run
Reviewing the answers exposed two real bugs, now fixed: the second course's facts were removed as a "duplicate", which caused wrong semesters, groups and periods in X04, X05 and X06; and very short correct answers were discarded (E07). The scores above are from **before** those fixes and have not been re-measured. Because these held-out answers have now been read, a later run on the same questions is no longer a fully independent test.

## Speed and memory (Apple M4)

| | After |
|---|---|
| First start: index build | 12.8 s, peak 824 MB |
| Normal start | 0.5 s, peak 181 MB |
| Evidence selection | 9 ms average |
| Exact lookup, end to end | about 2 ms |

The original project's own evaluation recorded 227 MB peak memory and 3.9 s mean answer time on its 25 development questions. That is not directly comparable.

## Finish the evaluation

    python evaluate.py heldout after --pause 16     # resumable; continue next day when the quota ends
    python evaluation/score.py

Then review the new answers and add them to `evaluation/reviews/after-heldout.json` as `[correctness, groundedness, hallucination, reason]`. Metric definitions are at the top of `evaluation/score.py`.
