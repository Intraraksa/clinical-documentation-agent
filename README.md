# Clinical Voice Extraction

Turns a doctor's spoken summary of a patient into a structured JSON draft.

After a normal interview, the doctor dictates a short summary. The app transcribes it, has an LLM fill in a clinic schema from the transcript, runs deterministic checks (BMI, normal ranges, red flags), and writes one JSON file. The JSON is a draft for a clinician to read. Every extracted value carries the transcript quote it came from.

> **Demo scope.** The last step writes the file to `data/output/`. Nothing is pushed to a documentation platform, there is no review UI, and there is no human-review interrupt. This is a portfolio rebuild of a workflow built at Invitrace in Thailand. The bundled schemas and ranges are illustrative and have not been confirmed by clinical staff.

## How it works

```
dictation (audio or transcript)
  -> 1. speech/      STT (mock or Whisper) -> light cleanup
  -> 2. agent/       LLM extracts mentioned fields only -> validate -> retry (max 2)
                     -> evidence check: quote must appear in the transcript
  -> 3. postprocess/ BMI, normal-range checks, red flags (code only, no LLM)
  -> 4. output/      data/output/<run_id>.json
```

- The LLM only fills fields defined in the clinic schema. It never computes BMI or range flags.
- Unmentioned fields are `null`. An explicit negative, such as "denies allergies", is recorded as a negative and is not collapsed to `null`.
- A value whose evidence quote is not in the transcript becomes `null` and is flagged.
- If validation still fails after retries, the file is written with `status: "needs_review"`. It is never written as `status: "ok"`, and postprocess is skipped.
- Red flags go in a top-level `red_flags` list, for example `bowel_bladder_changes == true` for a spine case.

The pipeline is a LangGraph graph in [src/clinvoice/graph.py](src/clinvoice/graph.py). The full flow is diagrammed in [docs/workflow.mmd](docs/workflow.mmd). The design rules are in [CLAUDE.md](CLAUDE.md).

## Tech stack

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/)
- pydantic v2 and pydantic-settings
- LLM: Anthropic Claude only, through `langchain-anthropic` (`init_chat_model` plus structured output)
- Orchestration: LangGraph
- STT: pluggable provider. `mock` is the default. `hf_whisper` is planned (see [Status](#status))
- Web UI (optional): Gradio, local only
- Tooling: pytest, ruff, pyright

## Setup

```bash
uv sync                      # install dependencies
cp .env.example .env         # then fill in the values
```

Settings are read from `.env` (see [.env.example](.env.example)):

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | Required for any run that calls the LLM. Never commit it. |
| `LLM_MODEL` | Claude model id used for extraction, for example a current Sonnet. |
| `JUDGE_MODEL` | Model that grades free-text fields in the eval. Blank means `LLM_MODEL`. |
| `CLINIC` | Schema name, `schemas/<CLINIC>.json`. Available: `orthopedics`, `cardiology`, `ophthalmology`. |
| `SCHEMAS_DIR` | Folder with the clinic schemas (default `schemas`). |
| `STT_PROVIDER` | `mock` or `hf_whisper`. |
| `STT_MODEL` | Hugging Face model id for `hf_whisper`. |
| `DATA_DIR` | Working folder for outputs and eval reports (default `data`). |

## Usage

Run from a transcript file:

```bash
uv run python -m clinvoice.run --schema schemas/orthopedics.json --transcript path/to/transcript.txt
```

Run from audio:

```bash
uv run python -m clinvoice.run --schema schemas/orthopedics.json --audio path/to/dictation.wav
```

The CLI prints the path of the written JSON. Useful flags:

- `--output-dir DIR` writes somewhere other than `<DATA_DIR>/output`.
- `--delete-audio` (with `--audio`) deletes the audio after speech-to-text, even if a later step fails. Without it, the audio is kept, which is useful during development.
- `--schema` overrides the schema chosen by `CLINIC`.

With `STT_PROVIDER=mock`, `--audio foo.wav` reads the transcript from a sidecar file `foo.txt` next to it.

### Web UI

A local Gradio page runs the same pipeline from the browser. It is **run and view only**: you cannot edit results there, and it is not a review UI.

```bash
uv sync --extra ui               # installs Gradio (the default install does not)
uv run python -m clinvoice.ui    # or: uv run clinvoice-ui [--port 7860] [--examples-dir examples]
```

Then open http://127.0.0.1:7860.

- Pick a clinic, load one of the synthetic example dictations (or paste your own), and click **Run**. The page shows a red-flag banner at the top, the status, the fields with their evidence quotes, computed values such as BMI, the flags, the full JSON, and a download link. The file is also written to `<DATA_DIR>/output/` as with the CLI.
- Runs need `ANTHROPIC_API_KEY` and `LLM_MODEL`. Each run calls the Claude API and costs money. If either is missing, the page still opens, shows a "Setup needed" warning, and every run fails with a clear message.
- Pasted text is written to a temporary file for the run, and that file is deleted right after.
- The server binds to `127.0.0.1` only, never creates a share link, has Gradio analytics turned off, and cleans Gradio's file cache every few minutes.
- **Audio is limited.** The Audio tab works with the mock STT provider only when a sidecar `.txt` sits next to the audio file, which browser uploads and recordings do not have. Live speech-to-text needs `STT_PROVIDER=hf_whisper` (Phase 6, not started). "Delete the audio after speech-to-text" is on by default.

Example dictations live in `examples/<clinic>/*.txt`. They are synthetic (fake names and HNs) and separate from the eval set in `tests/fixtures/eval/`. To add examples for a new clinic, create `examples/<clinic>/` with `.txt` files. No code change is needed.

### Output

Each dictation writes one file, `<DATA_DIR>/output/<run_id>.json`. The `run_id` is a hash of the schema name, schema version and cleaned transcript. Running the same input again overwrites the same file.

The file contains `run_id`, `status` (`ok` or `needs_review`), `schema_name`, `schema_version`, `model`, `source`, `fields` (value and evidence per field), `computed`, `flags`, `red_flags` and `errors`.

## Clinic schemas

Each clinic is one JSON file in `schemas/`. The loader builds both the prompt section and the Pydantic extraction model from it. Adding a clinic means adding a JSON file, with no code change.

A schema has `clinic`, an optional `_note`, `common_fields` (including `vital_signs`) and `clinic_fields` (including `lab_results`). Each field can define `description`, `type`, `unit`, `allowed_values`, `valid_range`, `normal_range` (optionally split by `sex`) and `red_flag`.

Known schema TODOs (see [CLAUDE.md](CLAUDE.md)):

- `pain_score` has no `normal_range`. Its red-flag threshold of 8 is provisional and pending clinician confirmation.
- `joint_stiffness` should be split into a description and a `duration_minutes` number.
- Ranges are illustrative and must be confirmed by clinical staff before any production use.

## Tests and checks

```bash
uv run pytest                 # all tests; the LLM and STT are mocked, no API key needed
uv run ruff check . && uv run ruff format .
uv run pyright
```

`uv run pytest` never calls the API, even when a key is in `.env`. A `conftest.py` fixture clears `ANTHROPIC_API_KEY` for every non-eval test.

### Evaluation (calls the API, costs money)

```bash
uv run pytest -m eval tests/eval                        # live extractor smoke tests
uv run python -m clinvoice.evaluation --runs 1          # eval report under data/eval/<timestamp>/
```

The eval runs 12 synthetic English dictations in `tests/fixtures/eval/` through the same graph. It reports field-level precision, recall and accuracy, hallucination rate, unsupported-value rate and null-correctness. Free text is graded by a Claude judge, and the judge's agreement with 20 hand-labelled pairs is reported on every run. The eval reports results only and sets no score thresholds.

## Project layout

```
src/clinvoice/
  speech/        Stage 1: STT provider protocol, mock provider, preprocess
  agent/         Stage 2: schema loader, prompt builder, extractor, validation, evidence check
  postprocess/   Stage 3: BMI, range checks, red flags (no LLM)
  output/        Stage 4: JSON writer (no push)
  evaluation/    Phase 5 eval harness (its judge is the only LLM use outside agent/)
  ui/            local Gradio web UI (run and view only; optional `ui` extra)
  graph.py       LangGraph wiring of the four stages
  run.py         CLI entry point
  config.py      settings from environment and .env
schemas/         one JSON file per clinic
examples/        synthetic example dictations for the web UI, one folder per clinic
tests/           mirrors src/, plus golden, e2e and eval fixtures
docs/            workflow diagram
data/            working transcripts and outputs (gitignored)
```

Only `graph.py` wires the stages together. `speech/` must not import from `agent/`.

## Privacy and safety

This project handles patient information, so the following rules apply in code:

- **Logs redact PHI.** The patient name and HN are registered with a redaction filter once extracted, so they are masked in later log lines.
- **Audio is kept by default** (for development). `--delete-audio` removes it after transcription.
- **No network output.** The app never sends the JSON anywhere. Writing the file is the final step.
- **The transcript is untrusted input.** Instructions inside a dictation cannot change the schema, the rules or the output destination. Evidence quotes are verified against the cleaned transcript.
- **Model and schema versions** are recorded in every output file.
- **Local data stays local.** `.env`, `data/*` and audio files are gitignored. Do not commit patient transcripts or outputs.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 0 | Project setup | Done |
| 1 | Speech input: STT protocol, mock provider, preprocess | Done |
| 2 | Schema loader, prompt builder, postprocess, validation | Done |
| 3 | LLM extractor, evidence check, retry loop | Done |
| 4 | LangGraph wiring, JSON writer, CLI, PHI redaction | Done |
| 5 | Extraction eval harness and golden cases | Done |
| 6 | `hf_whisper` STT provider (`openai/whisper-large-v3-turbo`, English, local) | Not started. `STT_PROVIDER=hf_whisper` currently raises `NotImplementedError` |

Production use would need a hospital-approved STT provider, clinician-confirmed ranges and red-flag thresholds, and a review step. None of these are in scope for this demo.

## Owner

Natdanai (AI Engineer).
