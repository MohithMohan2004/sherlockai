# Sherlock AI

Multi-agent evidence analysis for human investigators. Create a case, upload documents, images,
video and audio, and a team of agents produces an **Investigation Report** in which every
statement carries a confidence score (with the reasons behind it), its source, and a clickable link
to the exact page, character range, video timestamp, image region or metadata field.

Sherlock presents findings, evidence and uncertainty. It does **not** issue verdicts, infer intent or
identify people.

## Architecture

```mermaid
flowchart LR
    O["Orchestrator<br/>(LangGraph)"] --> E[Evidence]
    O --> D[Document]
    O --> M[Video / Image]
    E --> F[Forensic]
    D --> T[Timeline]
    D --> R[Relationship]
    M --> R
    F --> C[Critic]
    T --> C
    R --> C
    C --> REP[Report]
```

The Orchestrator starts Evidence, Document and Video/Image in parallel. Forensic waits for
Evidence, Timeline for Document, and Relationship for both Document and Video/Image. The Critic
runs once Forensic, Timeline and Relationship have finished, and the Report is built last.
All agents read from and write to one shared store: SQLite holding findings, entities,
relationships, events, citations and text segments, with an FTS5 keyword index and vector
embeddings.

| Agent | What it does | Code |
|---|---|---|
| Orchestrator | Plans the run, runs agents in parallel branches, retries with backoff, isolates failures, tracks progress, writes the audit log | `sherlock/agents/orchestrator.py` |
| Evidence | Re-verifies SHA-256, checks content type vs. extension, extracts metadata (EXIF/GPS, PDF info, DOCX properties, ffprobe, email headers) | `sherlock/agents/evidence.py` |
| Document | Text from PDF (OCR for scanned and mostly-image pages), DOCX, TXT/MD/LOG, HTML and EML; CSV and JSON as one record per row/object with field names; then entities, claims, dated events (bare times such as "at 22:30" are anchored to the file's date) and relations | `sherlock/agents/document.py`, `textanalysis.py`, `extractors.py` |
| Video/Image | Vision analysis of images and video frames sampled at regular intervals **and at scene changes** (objects, people as boxes with **no identification**, text in the image, on-screen clocks), local OCR (Tesseract or RapidOCR), audio transcription | `sherlock/agents/media.py` |
| Forensic | Exact and near duplicates (perceptual hash, text shingles), editing-software tags, modified-after-capture, inconsistent or future dates, PDF incremental saves **with earlier revisions recovered and diffed** against the final version, embedded JavaScript, re-encoded video | `sherlock/agents/forensic.py` |
| Timeline | Normalises and orders events, groups corroborating events, flags date/time conflicts between independent sources | `sherlock/agents/timeline.py` |
| Relationship | Merges short/initialled names into the one full name they can refer to ("V. Desai" → "Vikram Desai", only when unambiguous), merges explicit relations and builds co-occurrence edges (same passage, image or frame), labelled as co-occurrence | `sherlock/agents/relationship.py` |
| Critic | Re-checks every finding: the source exists, the quote is found verbatim, the location is precise, flags on the source file, corroboration from independent files. Assigns "supported" or "unverified" | `sherlock/agents/critic.py` |
| Report | Builds a versioned report with citations; exports to PDF, DOCX, HTML, Markdown and JSON with links preserved | `sherlock/report.py`, `exports.py` |

### Agent contract (`sherlock/schemas.py`)

Every agent returns an `AgentOutput` (`findings`, `entities`, `relations`, `events`, `segments`,
`warnings`, `metrics`). Each item has one or more `SourceRef`s, each made of an `evidence_id`, a
`Location` (`page`, `char_start`/`char_end`, `segment_seq`, `paragraph`, `timestamp_s`, `frame`,
`bbox`, `field`) and an optional verbatim `quote`. Each item also has a `base` prior and a list of
`Factor(name, multiplier, reason)`. The orchestrator persists the output, writing one `Citation`
row per source with the agent name, confidence and created-at time.

### Confidence

`confidence = base prior (how the observation was made) × named factors`, clamped to 0.01–0.99.

The base prior depends on the method: hash 0.99, metadata read 0.9, grounded LLM extraction 0.75,
vision 0.6, rule-based 0.55, co-occurrence 0.4. Factors include hedged language, attributed or
reported statements, OCR or speech-recognition text, ambiguous dates, quote not found (×0.3),
missing location, a flagged source file, and corroboration by independent files. Byte-identical
copies don't count as independent, and neither do near-identical revisions of one document,
near-identical images, or an email and its attachments (`sherlock/provenance.py`). When two
revisions of one document disagree, that is reported as a revision conflict.

These numbers are **heuristic estimates, not calibrated probabilities**. Every reviewer
approve/reject is stored together with the confidence the finding had at review time.
`GET /api/calibration` compares predicted confidence with the observed approval rate, so the priors
can be re-tuned once real reviews exist.

### Guardrails

* **Evidence integrity.** Uploads are streamed to disk and hashed (SHA-256), then stored
  content-addressed at `var/objects/aa/bb/<sha256>` with mode 0444. Client filenames are never
  used as paths. Analysis reads originals and writes only to `var/derived/`. The Evidence agent
  re-verifies hashes on every run, and the "Verify hash" button and `cli verify-storage` do the
  same on demand.
* **Audit log.** Every action is logged in an append-only, hash-chained log: login, upload,
  rejection, view, download, search, analysis, each agent run, review, report and export.
  `GET /api/audit/verify` detects edits or deletions.
* **No unsupported claims.** Findings without a valid citation are rejected. LLM quotes must be
  found verbatim in the source: ungrounded entities, events and relations are dropped, and
  ungrounded claims become "unverified" and are listed separately. Summary sentences without a
  valid finding reference are dropped.
* **Prompt injection.** Evidence is always wrapped in `<untrusted_evidence>` (attempts to close
  the tag are escaped). A security policy that is prepended in the LLM base class, so every
  backend gets it, declares that content to be data only. Instruction-like text is reported as a
  `security` finding and never turned into a claim. All outputs are validated after the fact.
* **Web safety.** Evidence is served with `nosniff` and a sandbox CSP; HTML and email evidence is
  served as `text/plain`. The UI inserts all evidence text with `textContent`. Cookies are
  HttpOnly and SameSite=Strict, writes require a CSRF header, logins are throttled, and every
  case is checked against role-based access.

## Quick start

```bash
python3 -m venv --clear .venv          # --clear replaces the old, non-portable .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                    # defaults to local Ollama (free); see "LLM backends"
python -m sherlock.cli serve            # http://127.0.0.1:8000
```

### LLM backends

| Provider | Cost | Set in `.env` |
|---|---|---|
| **Ollama** (default) | Free, local, nothing leaves the machine | `SHERLOCK_LLM_PROVIDER=ollama`, `SHERLOCK_OLLAMA_MODEL=llama3.2:3b`, optionally `SHERLOCK_OLLAMA_VISION_MODEL=gemma3:4b` |
| OpenAI-compatible API (Gemini, Groq, Cerebras, OpenRouter, Mistral, …) | Free tiers exist; evidence is sent to the provider | `SHERLOCK_LLM_PROVIDER=openai_compat`, `SHERLOCK_OPENAI_PRESET=gemini`, `SHERLOCK_OPENAI_API_KEY=...`, `SHERLOCK_OPENAI_MODEL=...` |
| Anthropic Claude | Paid per token | `SHERLOCK_LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...` |
| None | Free | `SHERLOCK_LLM=off` (rule-based only) |

For a hosted API: `python -m sherlock.cli llm-models` lists the model ids your key can use, and
`python -m sherlock.cli llm-test` sends one small request (with an injection line) and prints the
result and latency. Rate limits (HTTP 429) are retried with backoff. If the provider rejects
JSON-schema output, the backend falls back to JSON mode. The report records which external host
received evidence.

For Ollama, `ollama pull llama3.2:3b` (text) and optionally `ollama pull gemma3:4b` (vision, for
images and video frames). Set `SHERLOCK_EMBEDDINGS=ollama` with `bge-m3` for real semantic search.
If Ollama is not running or a model is missing, Sherlock logs a warning and falls back to
rule-based mode; the report's "Limitations" section states which model, if any, was used.
Small local models are much weaker than Claude at extraction. Every model output is still
accepted only where its quotes are found verbatim in the evidence. On a CPU-only machine,
expect several minutes per document.

Open the site. The first account you create becomes the administrator. Then: **New case** →
**Evidence** (drag and drop) → **Analysis** → **Run analysis** (progress updates live) →
**Findings**, **Timeline**, **Graph**, **Search** and **Report**.

System tools: `ffmpeg`/`ffprobe` for video. Optional: `tesseract` for OCR and `clamd` for
malware scanning. Optional Python packages are listed in `requirements-optional.txt`.

### Command line

```bash
python scripts/make_sample_case.py data/synthetic/case_002     # build the multi-format sample case
python -m sherlock.cli run data/synthetic/case_002 --question "What happened at the north gate?"
python -m sherlock.cli run data/synthetic/case_002 --format pdf --out report.pdf
python -m sherlock.cli create-user alice@example.org --role reviewer
python -m sherlock.cli verify-audit
python -m sherlock.cli verify-storage
python -m sherlock.cli worker          # separate worker; set SHERLOCK_EMBEDDED_WORKER=false on the API
```

### Tests

```bash
pytest -q
```

The suite covers storage and chain of custody, type sniffing, dates, confidence, tamper detection
in the audit chain, the full pipeline on the sample case (rule-based path), and the LLM path with
an adversarial fake model that hallucinates quotes, relations and summary citations. It also covers
isolation of agent failures, idempotent re-runs that keep reviews, and the HTTP API: auth, CSRF,
case isolation, upload validation, safe serving, the review workflow, report exports with links,
search, and audit.

## Sample data

* `data/synthetic/case_001`: the original text case. `gate_photo.jpg` is actually text (flagged
  as an extension mismatch), and two logs are byte-identical (flagged as a duplicate, and not
  counted as corroboration).
* `data/synthetic/case_002`, generated by `scripts/make_sample_case.py`: a PDF incident report
  with an embedded prompt-injection line; a DOCX witness statement that contradicts the PDF's
  date and has inconsistent metadata dates; a JPEG with Photoshop EXIF and a modified time after
  capture, plus a resized near-duplicate; a 6-second MP4 with audio; and an email.

* `data/synthetic/case_003`, generated by `scripts/make_case_003.py`: a **fictional** death
  investigation (all names invented) with an FIR, a post-mortem summary, two witness statements,
  call records, a vehicle GPS log, a chat export with an injection line, an email, two CCTV stills
  (one edited copy) and a clip. The key contradiction is semantic: the driver denies going to the
  godown, but GPS, CCTV and the guard place his van there. It needs the LLM conflict check or a
  human reviewer to catch.
* `data/synthetic/case_004`, generated by `scripts/make_case_004.py`: a **fictional** warehouse
  fire and insurance claim. It covers formats the other cases don't: WAV/MP3 voicemail, PNG chat
  screenshot, HTML news article, JSON sensor telemetry, a door-access log, Markdown notes, a
  scanned (image-only) PDF that needs OCR, and a claim form with an incremental update, embedded
  JavaScript and an editor Producer tag. Planted conditions: the owner says he left at 19:00, but
  the door log shows his badge at 22:58 and the compressor was shut off manually at 23:04; the
  claim form's appended revision raises the claimed stock from INR 18,00,000 to INR 82,00,000
  while the ledger totals INR 17,95,000.

All sample cases are invented; none of it is real evidence.

## Project layout

```
sherlock/
  agents/        orchestrator and the specialist agents (evidence, document, media, forensic,
                 timeline, relationship, critic)
  api/app.py     FastAPI app (auth, cases, evidence, jobs, findings, reports, audit)
  web/           single-page UI (vanilla JS, no build step)
  cli.py         command line: serve, run, worker, create-user, verify-*, llm-*
  llm.py         LLM backends (Ollama, OpenAI-compatible, Anthropic) with the shared security policy
  schemas.py     agent contract (AgentOutput, SourceRef, Location, Factor)
  confidence.py  confidence priors and factors
  provenance.py  independence of sources (duplicates, revisions, attachments)
  report.py, exports.py   report building and PDF/DOCX/HTML/Markdown/JSON export
  storage.py, db.py, audit.py   content-addressed storage, SQLite, hash-chained audit log
scripts/         generators for the synthetic sample cases
tests/           pytest suite
data/synthetic/  sample cases
```

## API overview

| Area | Endpoints |
|---|---|
| Auth | `POST /api/auth/register` (first user only, unless open registration), `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`, `POST/GET /api/users` (admin) |
| Cases | `GET/POST /api/cases`, `GET/PATCH /api/cases/{id}`, `POST /api/cases/{id}/members` |
| Evidence | `POST /api/cases/{id}/evidence` (multipart, multiple files), `GET …/evidence`, `GET …/evidence/{eid}`, `GET …/content` (supports Range), `GET …/segments`, `POST …/verify` |
| Jobs | `POST /api/cases/{id}/analyze`, `GET …/jobs`, `GET …/stream` (Server-Sent Events) |
| Results | `GET …/findings`, `POST …/findings/{fid}/review` (approve, reject, edit, reset), `GET …/reviews`, `GET …/timeline`, `GET …/graph`, `GET …/search?q=&mode=hybrid\|keyword\|semantic` |
| Reports | `POST/GET …/reports`, `GET …/reports/{rid}`, `GET …/reports/{rid}/export?format=pdf\|docx\|html\|md\|json` |
| Audit | `GET …/audit`, `GET /api/audit/verify`, `GET /api/calibration`, `GET /api/health` |

### Containers

Email attachments and ZIP members are extracted at upload into evidence items of their own (hashed,
stored read-only, linked to the parent and shown nested under it). ZIP extraction rejects path
tricks, encrypted members, compression ratios above 200 (zip bombs), more than 500 members or 2 GB
in total, and nests at most two levels deep. Skipped members are listed on the parent. Set
`SHERLOCK_EXPAND_CONTAINERS=false` to turn this off (ZIP uploads are then rejected).

## Known limitations

* The Claude backend has only been tested with a fake model (no API key was available). The
  Ollama backend has run against a real local model (`llama3.2:3b`, CPU).
* Without an LLM: extraction is rule-based (sentence statements, capitalised-name entities, date
  patterns), images and video frames aren't visually analysed, and the summary is templated. The
  report says so under "Limitations".
* OCR uses `tesseract` + `pytesseract` if installed, otherwise RapidOCR (`pip install
  rapidocr_onnxruntime`, no system binary), otherwise a vision LLM. Speech recognition needs
  `faster-whisper`. If any is missing, the report lists it.
* Without an LLM, contradictions that need understanding (a denial in a statement vs. a door-access
  record, a claimed amount vs. a ledger total) are not detected; time and date clashes between
  sources are. Bare times are anchored to the latest date earlier in the same file, which can be
  wrong for text such as a news article dated the day after the events (such events carry a
  `date_from_context` factor that lowers their confidence).
* The default vector search uses lexical feature hashing. Install `fastembed` and set
  `SHERLOCK_EMBEDDINGS=fastembed` for real semantic search.
* Storage is SQLite with brute-force vector search, which is suitable for one machine and cases of
  up to roughly 10⁵ text segments. For multi-user production, move to Postgres + pgvector and
  object storage.
* Uploads are single requests (no resumable chunked uploads). Only ZIP archives are expanded
  (not RAR/7z/tar).
* Entity resolution is by normalised name (titles, ranks, trailing job titles and possessives
  removed), plus unambiguous surname/initial matching. Different people with the same full name
  are still merged. Aliases are kept for review.
