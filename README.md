# Coursebook

A question-answering assistant for the Anna University Regulations 2021 curriculum of B.Tech Artificial Intelligence and Data Science (406 pages). Every answer cites the PDF pages it came from, and a cited page opens inside the app.

## Setup

This package contains no API key. You need to create your own free one. Setup takes about ten minutes.

### 1. Install Python 3.12

Download it from https://www.python.org/downloads/. On Windows, tick **Add python.exe to PATH** in the installer.

### 2. Unzip the project

Unzip `Coursebook.zip` and open a terminal in the `Coursebook` folder.

- **macOS:** type `cd ` (with a space) in Terminal, drag the folder in, press Return.
- **Windows:** open the folder, click the address bar, type `cmd`, press Enter.

### 3. Create a Groq API key

1. Go to https://console.groq.com/keys and sign in. The free plan is enough.
2. Select **Create API Key**, give it any name, and copy the key. It starts with `gsk_` and is shown only once.

### 4. Put the key in `.env`

Create the file from the template and open it:

**macOS**

    cp .env.example .env
    open -e .env

**Windows**

    copy .env.example .env
    notepad .env

Paste your key straight after the equals sign, with no spaces or quotes, then save:

    GROQ_API_KEY=gsk_your_key_here

The file name must be exactly `.env`, not `.env.txt`. Files starting with a dot are hidden in Finder; press Cmd+Shift+. to see them.

### 5. Start the app

**macOS:** run `bash Start.command`
**Windows:** double-click `Start.bat`

The first start installs the packages, downloads a small search model (about 23 MB) and builds the index, so it needs internet and a few minutes. Later starts take seconds. Your browser opens http://127.0.0.1:8765. On Windows, refresh the page if it opens before the app is ready.

To stop the app, press Ctrl+C in its window. After changing `.env`, stop and start it again.

To start it by hand instead:

    python3 -m venv .venv                      # Windows: py -3.12 -m venv .venv
    source .venv/bin/activate                  # Windows: .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python app.py

### 6. Check that it works

| Ask | You should see |
|---|---|
| How many credits does Machine Learning carry? | 3 credits, PDF page 6 (works without a key) |
| Compare Machine Learning and Deep Learning | A short explanation and a table (needs the key) |
| Which semester is it taught in? (after asking "What is Machine Learning?") | Semester IV |
| What is the admission fee for 2027? | A polite "not enough information" |

You can also run the automated tests, which use no quota: `python -m unittest test_app` (with the environment activated).

### If something goes wrong

| Problem | What to do |
|---|---|
| "No Groq key is set" at the bottom of the page | Check the file name `.env` and the `GROQ_API_KEY=` line, then restart |
| "The Groq API key was rejected" | Create a new key and paste it again, without spaces |
| "The free Groq quota is used up" | Wait and try again. The plan used during development allowed 100 requests a day; yours is shown in the Groq console. Credit, semester, unit and course-list questions still work |
| Address or port already in use | The app is already running. Stop the other window, or add `PORT=8770` to `.env` and open that port |
| macOS will not open `Start.command` | Use `bash Start.command` in Terminal |
| Package installation fails | Check `python --version`; use Python 3.12 |

**Keep the key private.** Do not send `.env`, commit it, or paste the key into chats. It is listed in `.gitignore`. To share the project again, run `python evaluation/tools/make_zip.py`, which leaves `.env` out.

## What it does

- Answers factual, conceptual, comparison, numerical, recommendation and multi-part questions
- Understands follow-ups ("Which semester is it in?", "Compare it with Deep Learning"), common misspellings, acronyms and simple Hinglish
- Says so when the document does not contain the answer, and never presents an API problem as missing information
- Reads credits and semester totals from the parsed tables instead of asking the model to do it

## Assignment compliance: please read

The internship brief asks for **fully local inference with an open-source model under 4B parameters. This version does not meet that requirement.** Parsing, embeddings and search run locally, but written answers come from `openai/gpt-oss-20b` (about 20B parameters) on Groq's cloud. The question and the matching syllabus passages are sent to Groq. This is a deliberate development choice.

## Files

| File | Purpose |
|---|---|
| `app.py` | Web server and endpoints |
| `answering.py` | Conversation context, evidence selection, prompt, answer checks, caching |
| `lookups.py` | Exact answers from the parsed tables |
| `retrieval.py` | Query understanding and hybrid search |
| `semantic.py` | Embeddings and the saved vector index |
| `curriculum.py` | PDF parser |
| `llm.py` | Groq client |
| `index.html` | Interface |
| `test_app.py` | Regression tests (`python -m unittest test_app`; no key needed) |
| `evaluate.py`, `evaluation/` | Benchmark, runs, reviews and scoring |
| `docs/` | Architecture, bug audit, performance report, limitations |

## Evaluate

    python evaluation/retrieval_eval.py new heldout    # retrieval only, no key
    python evaluate.py heldout after                   # full answers from the running app; resumable
    python evaluation/score.py                         # CSVs and summary from runs plus reviews

The free Groq plan used here allows 100 requests a day. Credit, semester, unit and list questions, and repeated questions, use none. If the quota runs out, run the same command later; it continues where it stopped.
