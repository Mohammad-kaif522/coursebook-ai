# Evaluation

- `dataset/heldout.jsonl` 100 frozen questions; `evaluate.py` refuses to run if the file changes
- `dataset/dev.jsonl` 35 development questions, including the 20 known problem questions
- `dataset/retrieval_dev.tsv` 40 paraphrases used to choose search weights
- `runs/` raw answers and retrieval scores; `reviews/` scores with reasons; `results-*.csv` the evaluation sheets
- `legacy/` the original project's evaluation, unchanged. Its scripts need the original code

UNANSWERED rows in a results sheet mean the API gave no answer. They are never counted as passes. In `reviews/`, 1 is correct, 0.5 partly correct and 0 wrong.
