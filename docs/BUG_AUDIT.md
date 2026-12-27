# Bug audit

| # | Problem found | Root cause | Fix | How it was checked |
|---|---|---|---|---|
| 1 | "Doesn't exist" for facts that are in the PDF (OBT353, CCS359, "What does AD3391 cover?") | Only pages 5-8 were parsed as tables, and any uncited or odd model reply became "I couldn't find that" | All curriculum tables parsed; refusal is now a separate, explicit model status | Held-out E01, E02, E04 |
| 2 | Text attributed to the wrong course | Header pattern missed titles with digits, apostrophes or lower case, so the previous course name carried over | Structural parser keyed on course codes | Credits on all course pages match the tables |
| 3 | Units and tables cut across chunks | Fixed token windows ignored structure | One passage per syllabus section with small child windows | Unit-boundary test |
| 4 | Comparisons outside a fixed pattern got evidence for one side only | A single search for the whole sentence | Separate retrieval for each side | Test with two unrelated courses |
| 5 | Comparison fallback was a raw list of objectives | `course_comparison` returned the objectives block | Removed; the model writes a table, or the topics are shown with a notice | Prompt and tests |
| 6 | No conversation memory | Each question was independent | Bounded sessions and standalone rewriting | Five-turn and leak tests |
| 7 | API failures hidden behind generic errors, no retries | Single request, no quota handling | Retries within a 12 second limit, `retry-after` honoured, clear message, evidence shown | Fake Groq server tests |
| 8 | Valid answers discarded | Any uncited reply counted as missing | Citation repair, one corrective retry, then evidence | Tests |
| 9 | Citation numbers only range-checked | No support check | Citations moved or dropped by overlap; codes, numbers and named terms must exist in the evidence | Tests |
| 10 | One slow answer blocked everyone | Global lock around the whole request | Per-question lock | Six-thread test |
| 11 | Answers cached for ever by raw text | `lru_cache` | Expiring, versioned keys | Tests |
| 12 | Vocabulary tuned to earlier test questions | Hand-made word lists for each lookup | Lookups work for every course and decline when any word is unknown | Tests with trap questions |
| 13 | Large raw PDF text shown by default; no new chat, copy or mobile layout | Early interface | Rebuilt interface | Browser, desktop and 375 px |

## Bugs in the new code, found and fixed during this work
- "LSTM" was spell-corrected to "list". Capitalised terms are no longer corrected.
- "Semester mein" (Hinglish) was read as Semester I.
- BM25 at equal weight lowered paraphrase ranking.
- A pronoun after a named course was replaced with the previous course.
- "Its lab" answered for the theory course.
- With the real model: outside knowledge was presented as syllabus content (sorting complexity, greedy trade-offs). Every sentence and table cell is now compared with the evidence and unsupported ones are removed.
- With the real model: Deep Learning was placed in Semester IV. The duplicate filter had removed the second course's fact record. Fixed, and semester, credit and period rows are now filled from the parsed tables.
- With the real model: comparisons came back without a table, and one valid question was refused. Both now trigger one corrective retry.
- First-run indexing used 1.6 GB; it now peaks at about 0.8 GB, and normal starts at about 0.2 GB.

## Printing quirks in the source PDF
Page 151 prints "UINT III". CCS334 is printed twice (pages 95 and 119) with Units III and IV numbered differently. CCS355 is listed on page 13 but has no syllabus anywhere.
