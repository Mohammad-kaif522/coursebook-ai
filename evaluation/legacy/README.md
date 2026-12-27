# Coursebook evaluation

Open results.csv for side-by-side review by question ID (two rows per question). Raw JSON retains the exact quoted passages. PDF page numbers count from the first PDF page. Printed numbers sometimes differ.

Four runs use the same questions, MiniLM index and Groq openai/gpt-oss-20b at temperature zero for generation. Structured answers bypass generation. Baseline uses the earlier hybrid retriever. Updated retrieval groups unit headings and preserves complete semester tables on curriculum pages 5–8 and prioritizes them for catalog questions. A course detail page can corroborate the reference even if its page number differs. These 25 English questions are a development benchmark, not an independent holdout. They focus on core courses and academic rules, not every elective.

A pass requires the requested facts, including all parts of a comparison, and supporting PDF evidence. An absent item passes only on abstention. A missed answer scores zero but is not a hallucination. Unsupported counts responses containing an invented or contradictory factual claim. A wrong refusal is distinguished from an unsupported claim. Scores are manually reviewed.

Each run uses a separate Python process, a prebuilt local index and empty answer cache. Timings cover the Flask test client through the real Groq response, including rate-limit waits, excluding startup and browser rendering. Peak RSS is the Python process high-water mark, excluding Groq and the browser. Free-tier throttling and available quota affect timings.

To reproduce from the project directory run python evaluate.py baseline then python evaluate.py release. Use a copy of the project because this overwrites JSON. Review every new answer against its passages and the PDF, update the corresponding review files with [pass, unsupported, note] per ID, then run python report.py. Do not reuse old grades for new answers.

## Three failures and fixes

1. The first table-aware run read semester III as 18 credits. That is the lecture column. The credit parser reads the fifth value in the total row, 26. It also computes differences and totals from the same parsed values.
2. The first table-aware run returned four credits for the Deep Learning Lab. Four is the practical period count. The course credit parser now reads the final field, two, and returns the source row.
3. The baseline attached the NCC exclusion rule to a nonexistent semester V Machine Learning lab. The retriever now prefers the matching NCC level, and the prompt limits extraneous details. For future work, verify each sentence against its evidence before displaying it.

The baseline and updated runs isolate the retrieval change. The credit-parser run adds structured numeric answers, tighter table context and prompt guidance. Release adds exact code and lab filtering. The two intermediate JSON files preserve observed runs. The runnable comparisons are baseline and release. Numbers include cooldowns from consecutive API calls. Do not infer production throughput from these timings.

The table parser is specific to this PDF. Unexpected wording falls back to retrieval and may miss or misinterpret a fact. Next validation should use unseen questions from electives, multilingual paraphrases, and questions requiring multiple pages. IDs returned by the model are checked for range but are not a guarantee of factual support.

| Version | Easy | Hard | Absent | Pass | Unsupported | Mean seconds | Median seconds | Peak MiB |
|---|---|---|---|---|---|---|---|---|
| Baseline | 8 | 6 | 5 | 19/25 | 1 | 5.916 | 0.563 | 215.0 |
| Table retrieval | 9 | 5 | 5 | 19/25 | 3 | 5.901 | 0.513 | 227.5 |
| Credit parser | 9 | 9 | 5 | 23/25 | 0 | 5.775 | 0.530 | 233.2 |
| Release | 10 | 10 | 5 | 25/25 | 0 | 3.877 | 0.432 | 227.2 |
