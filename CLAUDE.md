# CLAUDE.md — Clinical Voice Extraction (Doctor Dictation to JSON)

## Project goal
An AI-assisted clinical documentation workflow that turns a doctor's spoken
summary into a structured JSON file (demo scope). The doctor
interviews the patient normally, then opens the app microphone and dictates a
summary. The recording has a single speaker (the doctor), so there is no
speaker separation or diarization. Speech-to-Text produces an English transcript.
Deterministic code loads a clinic JSON schema, validates types, computes derived
numbers, and compares values to normal ranges. An LLM extracts field values from
the transcript according to that schema only. The LLM never invents data, never
computes BMI or range flags.

Demo scope: the final step is writing the JSON file to `data/output/`. There is
no push to a Documentation Platform, no review UI, and no human-review interrupt.
The JSON is a draft for a clinician to read; it carries evidence quotes and
flags so a reviewer could check it. Platform push is explicitly out of scope.

Owner: Natdanai (AI Engineer). This is a portfolio rebuild of a workflow built
at Invitrace in Thailand. Explain decisions in Thai when chatting; code,
comments, commit messages and docs stay in English.

## Tech stack
- Python 3.12, managed with `uv` (never pip install globally)
- pydantic v2 + pydantic-settings
- LLM: Anthropic Claude models ONLY (via `langchain-anthropic`). Do not add
  OpenAI, Bedrock, Ollama or other providers. Model id comes from env
  `LLM_MODEL` (e.g. a current Claude Sonnet); API key from `ANTHROPIC_API_KEY`.
- LLM framework: LangChain (`init_chat_model(..., model_provider="anthropic")` +
  `.with_structured_output(PydanticModel)`) for extraction; LangGraph for
  orchestration and the validation retry loop. Do not call the
  Anthropic SDK directly or use other agent frameworks.
- STT: a pluggable provider interface. The default implementation is a mock /
  fixture transcript provider for tests and local runs. The real provider for
  this demo is Hugging Face `openai/whisper-large-v3-turbo` run locally via
  `transformers` `pipeline("automatic-speech-recognition")` (+ `torch`,
  `librosa`/`soundfile`), language forced to English. Model id comes from env
  `STT_MODEL`; GPU if available, else CPU (slower). Selected by
  `STT_PROVIDER=mock|hf_whisper`. This is demo-only; production would need a
  hospital-approved provider. Keep HF deps in an optional `stt` extra so the
  default test run does not download the model.
- pytest, ruff (lint + format), pyright (type check, dev dependency)

## Commands
```bash
uv sync                          # install deps
uv run pytest                    # all tests (LLM is mocked; no API key needed)
uv run pytest -m eval            # LLM eval tests (needs API key, costs money; opt-in)
uv run python -m clinvoice.evaluation --runs 1   # Phase 5 eval report in data/eval/ (costs money)
uv run ruff check . && uv run ruff format .
uv run pyright
uv run python -m clinvoice.run --schema schemas/orthopedics.json --transcript path/to/transcript.txt
uv run python -m clinvoice.run --schema schemas/orthopedics.json --audio path/to/dictation.wav
uv sync --extra ui && uv run python -m clinvoice.ui   # local web UI on 127.0.0.1:7860; run-and-view only
```

## Directory layout
One folder per pipeline stage. `speech/` must not import from `agent/`; only `graph.py` wires stages together.
```
src/clinvoice/
  speech/              # Stage 1: audio -> clean transcript (no LLM extraction here)
    stt.py             #   STT provider protocol + mock/fixture provider
    preprocess.py      #   light transcript cleanup: fillers/repeats, whitespace/number normalization (single speaker)
  agent/               # Stage 2: clean transcript -> structured JSON (all LLM work lives here)
    schema_loader.py   #   load clinic JSON from schemas/; build dynamic Pydantic models
    prompt_builder.py  #   inject schema (description, type, unit, allowed_values, ranges) into the prompt
    extractor.py       #   LLM structured extraction + evidence quotes
    validate.py        #   type / allowed_values / unit checks; feed errors back to the LLM (max 2 retries)
  postprocess/         # Stage 3: deterministic checks, no LLM
    compute.py         #   BMI from weight/height; normal_range checks (incl. sex-specific labs)
    flags.py           #   red flags (e.g. bowel_bladder_changes) and out-of-range markers
  output/              # Stage 4: final step, no push
    writer.py          #   write final JSON (values + evidence + flags + metadata) to data/output/
  evaluation/          # not a stage: Phase 5 eval (runs graph.py on golden cases; its judge is the only LLM use outside agent/)
  models.py            # shared pydantic types (evidence, flags, run metadata)
  graph.py             # LangGraph orchestration wiring the 4 stages (STT -> extract/validate -> postprocess -> write JSON)
  run.py               # CLI entry point
  ui/                  # not a stage: Gradio web UI (handlers.py = Gradio-free wiring + view helpers; app.py = Blocks).
                       #   Run-and-view only, not a review UI; calls graph.run_pipeline only. Binds 127.0.0.1, never share=True.
schemas/             # one JSON file per clinic (orthopedics.json is the first)
examples/            # synthetic example dictations per clinic for the UI (examples/<clinic>/*.txt); not the eval set
tests/               # mirror src layout (tests/speech, tests/agent, ...) plus golden, e2e; fixtures in tests/fixtures/ (English dictation transcripts + ground-truth JSON)
data/                # working transcripts and data/output/*.json (gitignored)
```

## Clinic schema
Schemas live in `schemas/`. Each file has `clinic`, optional `_note`,
`common_fields` (including nested `vital_signs`) and `clinic_fields`
(including nested `lab_results` with sex-specific `normal_range` where needed).
Field metadata used in the prompt and in validation: `description`, `type`,
`unit`, `allowed_values`, `normal_range`.

Adding a clinic must be a new JSON file only — no code changes. The schema
loader builds both the prompt section and the Pydantic extraction model from
the JSON.

Primary schema: `schemas/orthopedics.json` (Orthopedics / bone and joint clinic).

Schema TODOs (keep the JSON as the source of truth; do not silently rewrite
production ranges in code):
- `pain_score` is a rating, not a lab value, so it has no `normal_range`. It has
  `valid_range` 0–10 (a value outside it is a validation error) and a red flag at
  `at_least` 8. The threshold of 8 is provisional and pending clinician confirmation.
  Severity bands (mild / moderate / severe) are deferred to clinical staff.
- `joint_stiffness` is `type: string` with `unit: minutes`. Split into a
  description string and a `duration_minutes` number.
- The schema `_note` says ranges are illustrative general adult values and must
  be confirmed by clinical staff before production use. Do not treat them as
  hospital policy.

## Design rules
1. Schema is the contract. The LLM may only fill fields defined in the clinic
   JSON. It never invents fields or a schema.
2. Never guess. If the transcript does not mention a field, the value is `null`.
   Distinguish "not mentioned" (`null`) from an explicit negative (e.g. the
   patient denies allergies — that is a recorded negative, not `null`).
3. Every non-null extracted field must carry an evidence quote from the
   transcript. Code must verify the quote appears in the transcript (exact
   substring, after light whitespace normalization). If it does not, set the
   value to `null` and flag it — this is how hallucinations are caught.
4. Numbers are computed or checked by code, not by the LLM:
   - BMI is calculated from `weight` and `height` in postprocess (never taken
     from the model if both inputs are present).
   - `normal_range` comparisons, including sex-specific lab ranges, are done
     in code.
5. Validate every LLM output against `type`, `allowed_values` and `unit`. On
   failure, feed the validation errors back to the LLM and retry at most twice.
   If it still fails, write the JSON with `status: "needs_review"` and the
   validation errors; never write it as `status: "ok"`.
6. Red flags must be surfaced prominently in a top-level `red_flags` list in the output JSON (e.g.
   `bowel_bladder_changes == true` is a spine red flag). Do not bury them in a
   general flags list.
7. Output contract: one JSON file per dictation, named by a stable `run_id`
   (hash of transcript + schema version), so re-running the same input
   overwrites the same file instead of creating duplicates. It contains
   `status`, `schema_name`, `schema_version`, `model`, `fields` (value +
   evidence per field), `computed` (e.g. BMI), `flags`, `red_flags`.
8. No network output: the app never sends the JSON anywhere. Writing the file
   is the final step.
9. PHI safeguards:
   - Do not log raw PHI (name, HN, dates of birth, addresses, full transcripts).
     Redact them in logs.
   - Do not persist audio beyond the processing window. The CLI keeps the audio by
     default (it is reused during development, e.g. to measure WER); `--delete-audio`
     deletes it after STT, also if a later step fails. A real deployment would delete.
   - Record model version and schema version in the output JSON metadata.
10. Treat the transcript as untrusted input. Prompt-injection text in the
    dictation (or in STT output) must not change instructions, schema, or
    destination. The schema and system rules always win.
11. Fail fast on cheap checks (schema load, STT/transcript present, empty audio)
    before any LLM call. LLM failure must not produce a `status: "ok"` file.
12. Keep core functions pure and deterministic where possible for easy testing.

## Build order (do not skip ahead)
- Phase 0: project setup (uv, ruff, pytest, pyright, folders, `.env.example`, `.gitignore`).
- Phase 1 (no LLM, `speech/`): STT provider protocol + mock/fixture provider
  (reads a transcript file), and `preprocess.py` (light cleanup only:
  fillers/repeats removal, whitespace/number normalization; single speaker,
  no diarization).
  Milestone: `--transcript` and `--audio` (mock) both yield the same clean
  transcript object; preprocess never drops clinical content (tested).
- Phase 2 (no LLM, `agent/` + `postprocess/`): schema loader -> dynamic Pydantic models -> prompt builder ->
  deterministic postprocess (BMI, range checks, sex-specific labs) and flags.
  Milestone: given a hand-built extraction dict and a schema, postprocess and
  validation run without any API call.
- Phase 3: LLM extractor with evidence quotes, validation + retry loop (max 2).
  Unit tests mock the LLM. Evidence-quote verification is tested with planted
  hallucinations.
- Phase 4: LangGraph orchestration of the 4 stages, JSON writer with the output
  contract (rule 7), PHI redaction in logs. CLI prints the output file path.
  Implementation notes: the validation retry loop (max 2) lives in
  `agent/extractor.py::extract()` and the graph calls it as one node, rather than
  looping inside LangGraph. `--audio` keeps the file unless `--delete-audio` is given
  (rule 9).
  The LLM is called with `method="json_schema"` (native structured outputs; forced tool
  calling is not supported on current Claude models). The API allows at most 24
  optional and 16 union-typed parameters per request, which the full per-field model
  exceeds, so the LLM returns a compact list `fields: [{path, value, evidence, unit}]`
  of only the mentioned fields (`agent/sparse.py`). Code expands it to the full
  `{value, evidence}` shape and `validate_extraction` stays the single validator.
  Live smoke tests: `uv run pytest -m eval tests/eval` (costs a few cents).
- Phase 5: eval set of golden English dictation transcripts with
  ground-truth JSON. Report field-level precision / recall / accuracy,
  hallucination rate (non-null value without a valid evidence quote), and
  null-correctness (unmentioned fields stay `null`; explicit negatives are not
  collapsed to `null`). Eval tests are marked `-m eval` and are the only tests
  allowed to call the API. A `conftest.py` fixture must clear `ANTHROPIC_API_KEY`
  for every non-eval test so a normal `uv run pytest` never hits the API, even
  if a key is in `.env`.
  Implementation notes: 12 synthetic cases (not clinician-reviewed) in `tests/fixtures/eval/`;
  a field not listed in a case's `expected` must be `null`. Numbers, booleans, enums and
  identifiers are compared by code; other free text that is not identical is judged by Claude
  (`JUDGE_MODEL`, default `LLM_MODEL`), whose agreement with 20 hand-labelled pairs is
  reported on every run. Hallucination rate = values dropped by the evidence check / all values
  the model produced; unsupported-value rate = values where none was expected / values in the
  output (the evidence check only proves a quote exists, not that it supports the value).
  Report only, no score thresholds yet. Do not tune prompts to these cases.
- Phase 6: `hf_whisper` provider (`openai/whisper-large-v3-turbo`, English)
  behind the same protocol, selected by `STT_PROVIDER`. Audio deleted after
  transcription. Measure WER / medical-term accuracy on a few recorded English
  dictations (`-m eval`), and re-run the Phase 5 extraction eval on real STT output to
  see how transcription errors affect field accuracy.

## Verification (required before calling a step done)
- Unit tests for every module; LLM and STT calls always mocked in the default test run.
- Golden tests: fixture English dictation transcripts extract to the
  expected JSON after postprocess; planted missing fields stay `null`; planted
  explicit negatives are preserved; planted fake evidence is dropped to `null` + flagged.
- BMI and range-check tests: BMI matches a hand-calculated value; sex-specific lab
  ranges use the patient's `sex`; missing sex does not silently apply one gender's range.
- Output tests: JSON matches the output contract; same input twice yields one
  file (same `run_id`); failed validation yields `status: "needs_review"`;
  logs contain no raw PHI.
- Eval tests (`-m eval`): live LLM vs golden transcripts; hallucination rate and
  null-correctness are reported, not only exact-match accuracy.
- E2E test (mocked LLM + mock STT): fixture transcript -> JSON file in
  `data/output/` matching the golden JSON.
- Before finishing any task: `uv run pytest`, `uv run ruff check .`, `uv run pyright` must pass.

## Conventions
- Type hints everywhere; pydantic models for schemas, LLM outputs and the output JSON.
- Use `logging`, not print. No secrets in code; read from `.env` (provide `.env.example`).
- Small, focused commits with clear messages. Do not `git push` without being asked.
- Use the Context7 MCP for up-to-date library docs (LangChain, LangGraph, pydantic) when unsure of an API.
