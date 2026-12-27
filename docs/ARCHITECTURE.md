# Architecture

    question
      -> spelling, acronym and Hinglish clean-up
      -> follow-up rewritten as a standalone question (per-browser session)
      -> answer cache (standalone question + model + prompt version + index key)
      -> exact lookup from parsed tables, only if every word is understood
      -> evidence selection: named courses, or hybrid search
      -> early refusal when nothing is close
      -> Groq gpt-oss-20b, JSON schema output
      -> checks: citations, codes, numbers, names, semester/credits against the tables, wording against the evidence
      -> one corrective retry -> remove unsupported lines -> or show the evidence itself

## Ingestion (`curriculum.py`)
Curriculum tables on pages 5-22 are read by cell geometry, so lecture, practical and credit columns cannot be swapped. Pages 23-406 are split into 259 syllabi and then objectives, units, practicals, outcomes and books, with the page of every line. Three integrity checks must hold: each semester table equals the programme summary, category credits add up to 163, and the credits on every course page equal the table. The result is 273 table rows, 2,112 passages and no mismatches.

Left out on purpose: outcome-mapping number grids, and Tamil-language copies of two courses that also appear in English.

## Retrieval (`retrieval.py`, `semantic.py`)
- Parent-child: 200-token windows are embedded; the whole section is returned. Windows end at item boundaries and overlap by 40 tokens.
- Dense cosine similarity and BM25 are merged by reciprocal rank fusion, then reranked with similarity, term coverage and course-level similarity.
- Named courses bypass search. Comparisons gather evidence for each side separately and interleave it, so the size limit cannot starve one side.
- 2,223 vectors fit in 3.4 MB and are searched exactly in a few milliseconds. A vector database would add complexity and no accuracy.

### Why MiniLM stayed
Course-level results on 40 paraphrased development queries:

| Model | R@1 | R@3 | R@5 | MRR |
|---|---|---|---|---|
| MiniLM (current) | 0.825 | 0.950 | 0.975 | 0.897 |
| bge-small | 0.850 | 0.950 | 0.975 | 0.901 |
| e5-small | 0.825 | 0.900 | 0.950 | 0.871 |
| gte-small | 0.850 | 0.975 | 0.975 | 0.911 |

One query is 0.025, so these differences are not meaningful. On the same set, equal-weight fusion with BM25 scored R@1 0.725; the current weights score 0.850 with R@5 1.000.

## Caches

| Cache | Key | Limit |
|---|---|---|
| Parsed PDF (disk) | PDF bytes, parser code | newest only |
| Vectors (disk) | PDF bytes, passages, model, chunk settings | newest only |
| Query embeddings, searches | text | 512 each |
| Answers | standalone question, model, prompt version, index | 256, 24 hours |
| Sessions | random browser id | 500 sessions, 6 turns, 2 hours |

API failures, evidence-only answers, answers that needed repair, and refusals despite strong evidence are not cached. Identical simultaneous questions share one API call.

## Safety
Local host only; input limited to 600 characters; model text is inserted as text nodes, never HTML; a content security policy is set; errors shown to users contain no internals; keys come from the environment or `.env`.
