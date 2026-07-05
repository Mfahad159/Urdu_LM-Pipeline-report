# UrduMMLU Pipeline Analysis Report

This document is a guided, engineering-grade review of the cloned UrduMMLU codebase. It is intended for teammates who want to replicate the useful parts of the pipeline for a larger Urdu NLP/OCR workflow of roughly 30,000 entries.

## How to Read This Report

- If you only need the pipeline shape, start with [1. Repository Map](#1-repository-map).
- If you are designing data ingestion, read [2. Data Collection Methodology](#2-data-collection-methodology) and [3. Data Cleaning & Normalization Pipeline](#3-data-cleaning--normalization-pipeline).
- If you are preparing exports or Hugging Face release artifacts, read [4. Dataset Structuring & Export](#4-dataset-structuring--export).
- If you expected OCR model training details, read [5. Model Feeding & Training Pipeline](#5-model-feeding--training-pipeline) carefully: this repository does not train an OCR model.
- If you want team-level decisions, jump to [7. Comparative Gap Analysis - Their 25k vs. Our 30k](#7-comparative-gap-analysis---their-25k-vs-our-30k) and [8. Actionable Recommendations](#8-actionable-recommendations).

## Key Takeaways

- The final dataset has **26,431** MCQ records, not exactly 25,000.
- This is mainly a **benchmark dataset construction and LLM evaluation repository**, not an OCR model-training repository.
- OCR is used as one ingestion route for scanned/PDF exam material, but OCR extraction is done with **vision-capable LLM APIs** rather than PaddleOCR/Tesseract training.
- The strongest reusable parts are the staged JSON pipeline, Urdu-specific normalization rules, deterministic deduplication, dual annotation workflow, and final export discipline.
- The weakest parts for scaling to 30,000 entries are manual annotation file exchange, lack of automated tests, no DVC-style dataset versioning, and no OCR CER/WER evaluation.

---

## 1. Repository Map

### High-level folder/module structure

| Path | Purpose |
|---|---|
| `data/1-raw` to `data/27-hf` | Numbered data stages from raw collection to Hugging Face release. |
| `src/scrape/` | Source-specific scraping and source merge utilities. |
| `src/ocr/` | PDF/image OCR ingestion utilities using page rendering, page classification, and vision LLM extraction. |
| `src/*_normalization/` | Text cleanup stages such as character, quote, punctuation, blank, RTL, and bidi normalization. |
| `src/*_deduplication/`, `src/deduplicate/` | Exact, fuzzy, and final deduplication stages. |
| `src/subsampling/`, `src/batching/`, `src/assignment/` | Annotation sampling, batch construction, and annotator assignment. |
| `src/annotation_combine/`, `src/final_annotated/` | Combines annotation submissions and resolves final human-verified labels. |
| `src/final_combined/`, `src/anonymize/`, `src/final/`, `src/eval_snapshot/`, `src/hf/` | Final dataset assembly, anonymization, final dedup, evaluation snapshot, and HF export. |
| `web/annotator/` | Static browser-based annotator UI. |
| `web/admin/` | Static local admin dashboard for loading annotator submissions and computing agreement. |
| `web/preview/` | Static preview UI for inspecting pipeline stages. |
| `scripts/` | Site build/deploy helpers and lm-eval JSONL prep. |
| `tasks/` | lm-evaluation-harness task YAML. |
| `output/` | Model predictions and evaluation outputs. |

### Entry points

| Entry Point | Type | What It Does |
|---|---|---|
| `README.md` | Documentation | Describes the 27-stage pipeline and final dataset. |
| `src/ocr/pipeline.py` | OCR pipeline | Runs PDF/image -> classification -> MCQ extraction. |
| `src/ocr/pdf_to_images.py` | OCR helper | Converts PDF pages to images via PyMuPDF. |
| `src/ocr/classify.py` | OCR helper | Uses Anthropic to classify pages as `urdu_mcq`, `urdu_other`, `english`, or `skip`. |
| `src/ocr/ocr.py` | OCR helper | Uses Gemini/OpenAI/Anthropic to extract MCQs from page images. |
| `src/mcqtimes.py` | Scraper | Scrapes MCQ Times using Playwright. |
| `src/pakmcqs.py` | Scraper | Scrapes PakMCQs using requests and BeautifulSoup. |
| `src/scrape/ustad360/scrape.py` | Scraper | Downloads Ustad360 past-paper PDFs. |
| `src/scrape/easymcqs/scrape.py` | Scraper | Scrapes fixed EasyMCQs URLs. |
| `src/subsampling/sample.py` | Pipeline stage | Samples unanswered MCQs for annotation. |
| `src/batching/build.py` | Pipeline stage | Creates subdomain-pure annotation batches. |
| `src/assignment/assign.py` | Pipeline stage | Assigns every batch to two annotators. |
| `src/final_annotated/build.py` | Pipeline stage | Resolves dual annotations into final human-consensus MCQs. |
| `src/final_combined/build.py` | Pipeline stage | Combines annotated and scraped keyed MCQs. |
| `src/deduplicate/build.py` | Pipeline stage | Final Jaccard deduplication sweep. |
| `src/final/build.py` | Pipeline stage | Produces sealed final dataset with contiguous IDs. |
| `src/eval_snapshot/build.py` | Export stage | Produces frozen evaluation-facing snapshot. |
| `src/hf/build.py` | Export stage | Produces sorted and renumbered Hugging Face release. |
| `scripts/prep_lm_eval.py` | Export helper | Converts `data/26-eval/mcqs.json` to lm-eval JSONL. |
| `eval.sh` | Evaluation | Runs lm-evaluation-harness for selected models. |
| `src/run_experiment.py` | Evaluation | Runs zero-shot API/local LLM inference. |
| `src/analysis/eval.py` | Evaluation | Parses model predictions and computes accuracy. |

### Config files and what they control

| Config | Controls |
|---|---|
| `config.yaml` | Zero-shot LLM evaluation: sample limit, API concurrency, prompt language, prompt templates, provider/model configs, token budgets, quantization flags. |
| `tasks/urdu_mmlu.yaml` | lm-eval task: JSON dataset path, split, prompt template, choices, target field, metrics. |
| `eval.sh` | lm-eval runtime: seed, batch size, model list, task list, output directory. |
| `.env.template` | API key placeholders for providers used by OCR/evaluation. |
| `src/assignment/groups.json` | Annotation team roles, specialist subdomain rules, author/general/doctor group membership. |

### Dependency stack

Relevant dependencies from `requirements.txt` and `pyproject.toml`:

| Area | Libraries |
|---|---|
| Scraping | `requests==2.33.0`, `beautifulsoup4==4.14.3`, `bs4==0.0.2`, `playwright==1.58.0` |
| OCR/image handling | `PyMuPDF==1.27.2.2`, `pillow==12.2.0` |
| Vision/API extraction | `anthropic==0.92.0`, `google-genai==1.73.1`, `google-api-python-client==2.194.0`, `httpx==0.28.1` |
| LLM evaluation | `torch>=2.6.0`, `transformers>=5.9.0`, `accelerate>=1.13.0`, `lm-eval` |
| Config/runtime | `pyyaml>=6.0.3`, `python-dotenv==1.2.2`, `pydantic==2.12.5` |

Urdu/OCR-specific libraries not found:

- PaddleOCR: Not found in codebase.
- Tesseract/pytesseract: Not found in codebase.
- fastText: Not found in codebase.
- indic-nlp: Not found in codebase.
- langdetect as direct project dependency: Not found in codebase.

---

## 2. Data Collection Methodology

### Sources used

The README states the benchmark uses native Urdu exam/practice sources plus provincial boards. Final source counts are in `data/26-eval/stats.json`.

| Source | Final Count | Evidence |
|---|---:|---|
| Ustad 360 | 11,116 | `data/26-eval/stats.json` |
| MCQ Times | 5,918 | `data/26-eval/stats.json` |
| TestPoint PK | 3,950 | `data/26-eval/stats.json` |
| eTest | 2,788 | `data/26-eval/stats.json` |
| FBISE | 1,460 | `data/26-eval/stats.json` |
| ExamAunty | 566 | `data/26-eval/stats.json` |
| GoTest | 529 | `data/26-eval/stats.json` |
| PakMCQs | 415 | `data/26-eval/stats.json` |
| BISE Multan 2025 | 232 | `data/26-eval/stats.json` |

Raw files in `data/1-raw`:

| File | Raw Count |
|---|---:|
| `ustad_360_others.json` | 14,014 |
| `ustad_360_stem.json` | 13,903 |
| `native_mcqs.json` | 9,023 |
| `mcqtimes.json` | 6,170 |
| `stem.json` | 3,196 |
| `upsample_mcqs.json` | 523 |
| `pakmcqs_general_knowledge.json` | 459 |

### Scraping/crawling scripts

| Script | Library/Tool | Source Behavior | Rate Limit / Dedup |
|---|---|---|---|
| `src/scrape/ustad360/scrape.py` | `requests`, `BeautifulSoup` | Downloads PDFs from Ustad360 class pages 9-12. | `--delay` default 1.5s; dedups subject/PDF links by URL; extra page safety cap of 10. |
| `src/mcqtimes.py` | Playwright | Iterates 617 pages, clicks "Show/Hide Answers", extracts question/options/correct answer from rendered page. | Saves incrementally after every page; no explicit request delay beyond page waits. |
| `src/pakmcqs.py` | `requests`, `BeautifulSoup` | Scrapes 46 PakMCQs Urdu General Knowledge pages. | Sleeps 1s per page; saves incrementally. |
| `src/scrape/easymcqs/scrape.py` | `requests`, regex | Scrapes a fixed list of EasyMCQs URLs. | No explicit rate limit found. |

### OCR data collection

OCR ingestion is not done with PaddleOCR/Tesseract. It is a vision-LLM extraction pipeline.

| Stage | Code | Behavior |
|---|---|---|
| PDF rendering | `src/ocr/pipeline.py::run_pdf_to_images`, `src/ocr/pdf_to_images.py` | Uses PyMuPDF at 300 DPI. Pipeline uses JPEG quality 92 to stay under API image limits. |
| Page classification | `src/ocr/classify.py` | Anthropic classifies pages into `urdu_mcq`, `urdu_other`, `english`, `skip`. |
| MCQ extraction | `src/ocr/ocr.py` | Gemini/OpenAI/Anthropic extracts JSON arrays of Urdu MCQs from classified page images. |
| Merge OCR outputs | `src/ocr/merge_questions.py` | Recursively merges question JSON files. |
| OCR cleanup | `src/ocr/clean_stem.py` | Drops `has_image=True`, reassigns domain/subdomain, deduplicates by exact question text. |

### Raw Urdu text/image validation

Found:

- `src/ocr/ocr.py::parse_response` validates that OCR model output is a JSON array with expected fields.
- `src/ocr/classify.py::parse_result` normalizes classifier response to valid page labels.
- `src/language_filter/filter.py` drops English-prose FBISE questions using a function-word heuristic.
- `src/structural_cleanup/clean.py` drops structurally broken MCQs.

Not found in codebase:

- Explicit UTF-8 encoding validation stage.
- fastText/langdetect-based language detection.
- General Urdu script percentage filter.
- Corrupted image detection beyond model classifier output.

### Licensing/attribution

Found:

- Code license: GPL-3.0 in `LICENSE` and `README.md`.
- Dataset license: CC BY 4.0 in `README.md`.
- Final exported rows retain source metadata through `src/final/build.py`.

Not found in codebase:

- Per-source license audit.
- Per-source permission records.
- Automated attribution report generation beyond final source field.

### Annotation/labeling process

Found:

- Annotation is manual, browser-based, and dual-review.
- `web/annotator/app.js` stores local progress in browser localStorage.
- Annotators export per-batch JSON files.
- `web/admin/app.js` loads exported submissions and deduplicates by `(annotator, mcq_id)`.
- `src/annotation_combine/build.py` combines only submissions matching assigned annotator-batch pairs.
- `src/final_annotated/build.py` keeps only dual-annotated, non-flagged, non-unsure, agreeing answers.

Not found in codebase:

- Label Studio.
- Crowdsourcing platform integration.
- Server-backed annotation persistence.
- Model-assisted weak supervision for labels.

---

## 3. Data Cleaning & Normalization Pipeline

### Urdu-specific text normalization

| Stage | Script | Rules |
|---|---|---|
| RTL alignment | `src/rtl_alignment/align.py` | Prepends RLM to Urdu strings that start with neutral/LTR chars. |
| Quote normalization | `src/quote_normalization/normalize.py` | Curly quotes to `"`, collapses repeated quotes, prepends quote if count is odd. |
| Schema canonicalization | `src/schema_canonicalization/canonicalize.py` | Converts answer fields to `correct_option` text and `correct_key` letter; removes ambiguous `correct_index`. |
| Character normalization | `src/character_normalization/normalize.py` | Applies NFKC, maps Arabic Yeh/Kaf/Heh variants to Urdu forms, then NFC. |
| Option prefix stripping | `src/option_prefix/strip.py` | Removes redundant option labels such as A/B/C/D and Urdu equivalents only when matching the option key. |
| Punctuation normalization | `src/punctuation_normalization/normalize.py` | Converts punctuation outside math spans: `...`, `?`, comma, and period rules. |
| Blank normalization | `src/blank_normalization/normalize.py` | Collapses blank placeholder runs to `____`, preserving math spans. |
| Bidi isolation | `src/bidi_isolation/isolate.py` | Handles LTR/math fragments inside RTL text. |
| Final bidi cleanup | `src/finalize/build.py`, `src/final_annotated/build.py` | Strips Unicode bidi formatting chars from final clean text. |

Character rules in `src/character_normalization/normalize.py`:

- Unicode normalization: NFKC, then final NFC.
- Arabic to Urdu/Farsi codepoint mapping:
  - Arabic Yeh to Farsi Yeh.
  - Arabic Alef Maksura to Farsi Yeh.
  - Arabic Kaf to Keheh.
  - Arabic Heh to Heh Goal.

Diacritics/i'raab:

- Not globally removed from released text.
- Removed only inside deduplication fingerprints via `src/correlation_deduplication/dedupe.py::normalize_text` and `src/deduplicate/build.py::normalize_text`.

### Noise removal rules

| Noise Type | Code | Behavior |
|---|---|---|
| Empty question | `src/structural_cleanup/clean.py::drop_reason` | Drops row. |
| Bad options schema | `src/structural_cleanup/clean.py::drop_reason` | Drops row if options missing/non-dict after conversion. |
| Wrong option count | `src/structural_cleanup/clean.py` | Keeps only 4 or 5 options. |
| Empty option | `src/structural_cleanup/clean.py` | Drops row. |
| Duplicate options | `src/structural_cleanup/clean.py` | Drops row using squashed values. |
| Correct option mismatch | `src/structural_cleanup/clean.py` | Drops row if `correct_option` no longer matches option values. |
| English prose in FBISE | `src/language_filter/filter.py` | Drops if question has >=2 English function words and source includes FBISE. |
| Image-based OCR rows | `src/ocr/clean_stem.py` | Drops rows with `has_image=True`. |
| Bad annotation records | `src/final_annotated/build.py::classify` | Drops single-annotated, flagged, unsure, invalid, or disagreeing records. |

### Deduplication strategy

| Stage | Script | Strategy |
|---|---|---|
| Stage 9 | `src/comparison_deduplication/dedupe.py` | Exact match on stripped question text. Merges agreeing labels and drops disputed duplicate groups. |
| Stage 13A | `src/correlation_deduplication/dedupe.py::stage_a` | Canonical key exact match using normalized question plus sorted normalized options. |
| Stage 13B | `src/correlation_deduplication/dedupe.py::stage_b` | Word-Jaccard fuzzy match on normalized question with inverted index, stop-token skip, and option-Jaccard check. |
| Stage 24 | `src/deduplicate/build.py` | Final Jaccard sweep; chosen threshold 0.85. |

Important constants:

- `src/correlation_deduplication/dedupe.py`:
  - `JACCARD_THRESHOLD = 0.90`
  - `OPTION_JACCARD_THRESHOLD = 0.50`
  - `MIN_TOKENS_FOR_FUZZY = 4`
  - `STOP_FREQ = 200`
- `src/deduplicate/build.py`:
  - `MIN_THRESHOLD = 0.5`
  - output default `--threshold 0.85`
  - input rows: 28,787
  - output rows: 26,431
  - evidence: `data/24-deduplicated/stats.json`

### Image preprocessing for OCR

Found:

- PDF page rendering using PyMuPDF.
- JPEG output at quality 92 in `src/ocr/pipeline.py`.
- Image compression to stay under 5 MB API limits in `src/ocr/ocr.py::encode_image` and `src/ocr/classify.py::encode_image`.

Not found in codebase:

- Binarization.
- Deskewing.
- Resizing policy for OCR accuracy.
- Contrast normalization.
- Denoising.
- PaddleOCR preprocessing.
- Tesseract preprocessing.

### Manual QA / human-in-the-loop review

Found:

- `data/17-batching/manifest.json`:
  - input rows: 17,565
  - batch count: 361
  - batch size: 50
  - subdomain-pure batches: true
- `src/assignment/assign.py`:
  - every batch assigned to exactly two annotators.
  - specialist assignment rules for chemistry/biology, arts, and mathematics.
  - authors cannot be paired with authors.
- `data/21-final-annotated/stats.json`:
  - input: 17,565
  - included: 14,459
  - flagged: 1,247
  - unsure: 243
  - disagree: 1,611
  - single annotated: 5
  - overall observed agreement: 0.8998
  - simplified Cohen kappa: 0.8663

### Class balance / distribution handling

Found:

- `src/subsampling/sample.py`:
  - per-subdomain cap: 1,200
  - stratifies within subdomain by `(source x length_tier)`
  - `length_tier`: short if question has <=9 words, long otherwise
  - pre-excludes rows with >=2 quality flags
- `src/final/build.py`:
  - shuffles option positions to make correct keys roughly balanced.

Final distribution from `data/25-final/stats.json`:

| Domain | Count |
|---|---:|
| Humanities | 11,010 |
| Social Sciences | 7,968 |
| STEM | 5,113 |
| Other | 1,365 |
| Profession | 975 |

Correct-key distribution:

| Key | Count |
|---|---:|
| A | 6,673 |
| B | 6,486 |
| C | 6,549 |
| D | 6,681 |
| E | 42 |

Font/handwriting-style balancing:

- Not found in codebase.

---

## 4. Dataset Structuring & Export

### Final schema

Evaluation/release schema is defined in `src/eval_snapshot/build.py::KEEP_KEYS`:

```text
id
question
options
correct_key
domain
subdomain
level
length_tier
source
```

Internal final schema in `data/25-final/mcqs.json` also includes:

```text
legacy_id
stage22_id
provenance
annotator_metadata
```

OCR intermediate schema from `src/ocr/ocr.py` includes:

```text
question_number
question
options
has_image
image_bbox
domain
subdomain
correct_option
correct_index
level
page
source_url
source_image
folder
provider
model
```

### File format

| Artifact | Format | Code |
|---|---|---|
| Numbered stages | JSON arrays | Most `src/*/build.py` and `src/*/normalize.py` scripts |
| Annotation batches | JSON arrays plus `manifest.json` | `src/batching/build.py` |
| Annotator submissions | JSON files exported from browser | `web/annotator/app.js` |
| Final eval snapshot | JSON array | `src/eval_snapshot/build.py` |
| lm-eval input | JSONL | `scripts/prep_lm_eval.py` |
| HF release | JSON array | `src/hf/build.py` |
| Stats | JSON objects | Multiple stage scripts |

Reason for JSON/JSONL:

- JSON keeps nested options/source/metadata readable across stages.
- JSONL is required by the lm-evaluation-harness JSON task format.

### Train/val/test split ratio and strategy

Not found in codebase.

What exists instead:

- `data/26-eval/mcqs.json`: frozen evaluation snapshot with original IDs.
- `data/26-eval/mcqs_eval.jsonl`: flattened lm-eval input; 26,389 rows after skipping 42 E-key rows.
- `data/26-eval/mcqs_dev.json`: 130-row few-shot pool exists, but generation code was not found.
- `data/27-hf/urdummlu.json`: sorted and renumbered public release.

### Versioning approach

Found:

- Manual numbered stage folders: `data/1-raw` through `data/27-hf`.
- HF release upload workflow: `.github/workflows/hf-push.yml`.
- `src/hf/build.py` writes `data/26-eval/id_map.json` to map public HF IDs back to eval IDs.

Not found in codebase:

- DVC.
- Dataset content hashes.
- Manifest checksums.
- Automated provenance validation.

### Augmentation strategy

Not found in codebase.

Important distinction:

- `src/final/build.py` shuffles option positions to balance `correct_key`.
- That is label-bias mitigation, not OCR/data augmentation.

---

## 5. Model Feeding & Training Pipeline

### Important clarification

This repository does **not** train an OCR recognizer or an NLP model. It builds a benchmark dataset and evaluates existing models.

### Dataloader/tokenizer implementation

OCR training dataloader:

- Not found in codebase.

LLM evaluation/inference:

- `src/run_experiment.py::_load_hf_model`:
  - `AutoTokenizer.from_pretrained`
  - `AutoModelForCausalLM.from_pretrained`
  - optional 4-bit/8-bit loading flags
  - dtype from config
- `src/run_experiment.py::_query_hf_single`:
  - uses `tokenizer.apply_chat_template`
  - falls back to `System/User/Assistant` text if chat template fails
  - uses `model.generate(..., do_sample=False)`
- `tasks/urdu_mmlu.yaml`:
  - uses multiple-choice A/B/C/D choices for lm-eval.

Urdu tokenization:

- No custom Urdu tokenizer.
- No character-level or BPE vocabulary training.
- Existing model tokenizers are used.

### Model architecture

OCR architecture:

- Not found in codebase.

Evaluation models:

- Existing API and Hugging Face LLMs are configured in `config.yaml`.
- Local HF models are loaded through `AutoModelForCausalLM`.
- lm-eval uses HF model loading in `eval.sh`.

### Batching strategy

| Pipeline | Batching |
|---|---|
| API evaluation | `config.yaml experiment.batch_size`, default 20 concurrent API requests. |
| lm-eval | `eval.sh` uses `BATCH_SIZE=256`. |
| Local HF inference | `src/run_experiment.py::run_hf_pipeline` runs sequentially and flushes every 10 predictions. |
| OCR extraction | `src/ocr/ocr.py` processes page images sequentially with request delay. |
| Page classification | `src/ocr/classify.py` uses async concurrency `CONCURRENCY = 2`. |

### Training loop specifics

Not found in codebase:

- Optimizer.
- LR schedule.
- Loss function.
- Mixed precision training loop.
- Checkpointing.
- Curriculum learning.
- OCR pretraining.
- Transfer learning setup.

### Evaluation metrics

| Metric | Code |
|---|---|
| MCQ accuracy | `src/analysis/eval.py::evaluate` |
| Domain accuracy | `src/analysis/eval.py::evaluate` |
| Level accuracy | `src/analysis/eval.py::evaluate` |
| Subdomain accuracy | `src/analysis/eval.py::evaluate` |
| Length-tier accuracy | `src/analysis/eval.py::evaluate` |
| lm-eval `acc`, `acc_norm` | `tasks/urdu_mmlu.yaml` |

OCR metrics:

- CER: Not found in codebase.
- WER: Not found in codebase.
- OCR exact text accuracy: Not found in codebase.

### Curriculum learning, pretraining, transfer learning

Not found in codebase.

---

## 6. Reproducibility & Engineering Practices

### Logging/experiment tracking

Found:

- Plain stdout logging in pipeline scripts.
- Prediction files written to `output/<lang>/<model>/predictions.json`.
- `src/run_experiment.py::atomic_write_json` prevents partial prediction file corruption.
- `eval.sh` writes lm-eval results under `output/lm_eval`.

Not found in codebase:

- W&B.
- MLflow.
- TensorBoard.
- Central experiment database.

### Config management pattern

Found:

- `config.yaml` for model evaluation.
- `tasks/urdu_mmlu.yaml` for lm-eval task.
- `src/assignment/groups.json` for annotator roles.
- Many pipeline constants are embedded in scripts, for example:
  - `SUBDOMAIN_CAP = 1200` in `src/subsampling/sample.py`
  - `BATCH_SIZE = 50` in `src/batching/build.py`
  - dedup thresholds in `src/correlation_deduplication/dedupe.py`

### Testing

Not found in codebase:

- Unit tests.
- Pytest tests.
- Data validation CI.
- Golden samples for normalization/dedup.

### Known limitations or TODO-like risks

Found in code/comments:

- `src/comparison_deduplication/dedupe.py` notes exact dedup cannot catch near-duplicates and expects later correlation dedup.
- `README.md`, `src/eval_snapshot/build.py`, and `src/hf/build.py` document that eval IDs and HF release IDs differ.
- `scripts/prep_lm_eval.py` skips 42 E-option rows because lm-eval input only handles A-D.
- `src/run_experiment.py` imports `google.generativeai`, but dependency files list `google-genai`; this may require dependency reconciliation.

Not found in codebase:

- Formal issues/TODO list.
- Reproducible environment lock for all API/OCR behavior beyond `uv.lock`.

---

## 7. Comparative Gap Analysis - Their 25k vs. Our 30k

| Pipeline Stage | Their Approach | Strength | Weakness/Risk at Scale | Recommended Adaptation for 30k |
|---|---|---|---|---|
| Data collection | Mixed scraping plus PDF OCR via vision LLMs. | Broad coverage from web and exam boards. | Scrapers are brittle; API OCR cost can grow quickly. | Keep source manifests, retries, incremental saves, and add per-source ingestion logs. |
| Source provenance | Final rows retain source name/url. | Useful for audit and attribution. | No per-source license audit found. | Add source license fields, crawl timestamp, and content hash. |
| OCR ingestion | PyMuPDF page render, Anthropic page classifier, Gemini/OpenAI/Anthropic extractor. | Fast bootstrap with minimal OCR engineering. | No PaddleOCR, no CER/WER, no deterministic OCR model. | Use PaddleOCR as baseline extraction; use vision LLM only for difficult pages or QA. |
| Image preprocessing | Render/compress only. | Simple and resumable. | No deskew/binarize/noise handling. | Add OpenCV preprocessing and record preprocessing version per image. |
| Cleaning/normalization | Strong scripted Urdu normalization stages. | Reusable and deterministic. | No unit tests; constants embedded in code. | Copy rules, externalize configs, add Urdu edge-case tests. |
| Dedup | Exact, canonical, Jaccard, final threshold sweep. | Strong non-ML dedup baseline. | Possible false merges; candidate pairs grow with data. | Keep Jaccard approach but export merge clusters for review. |
| English filtering | FBISE-specific English function-word heuristic. | Conservative for mixed-language Urdu MCQs. | Source-specific rule may miss other sources. | Add source-independent Urdu-script ratio and manual review queue. |
| Subsampling | Cap 1,200 per subdomain, stratify by source and length tier. | Controls annotation balance. | May underrepresent long-tail/rare sources. | Use target quotas per domain/source/level; report discarded rows. |
| Annotation | Static UI, localStorage, manual JSON export, dual annotation. | Lightweight and easy to deploy. | Manual exchange is fragile for 60k judgments. | Replace with FastAPI-backed annotation API and database. |
| Assignment | Role-aware dual annotation. | Good specialist routing. | Hard-coded team assumptions. | Store roles and capacities in DB/YAML; track annotator load live. |
| Final consensus | Keep only dual, non-flagged, non-unsure, agreeing choices. | High precision. | Disagreements are dropped rather than adjudicated. | Add adjudication workflow for disagreements instead of dropping all. |
| Export | JSON, JSONL, HF release, ID map. | Clean release separation. | No train/val/test split. | Add source-stratified train/val/test if training models. |
| Dataloading/tokenization | Existing LLM tokenizer/chat templates only. | Good for LLM benchmark. | Not suitable for OCR model training. | Build OCR JSONL dataloader with image path, normalized text, split, and source. |
| Training compute | No training. | No GPU cost. | Gives no compute estimate. | Estimate PaddleOCR fine-tuning GPU-hours separately. |
| Evaluation | MCQ accuracy by domain/level/subdomain/length. | Good benchmark analytics. | No OCR metrics. | Add CER/WER, exact normalized text match, page extraction recall. |
| Reproducibility | Numbered stages and seeds. | Easy to inspect. | No DVC/hashes/tests. | Add DVC or manifest hashing plus CI validation. |

---

## 8. Actionable Recommendations

### Priority 1 - Copy directly

1. Copy the staged JSON pipeline idea.
   - Use numbered folders like `data/01-raw`, `data/02-processed`, etc.
   - Make every stage read one folder and write the next.
   - Keep stages idempotent.

2. Copy their Urdu normalization rules.
   - `src/character_normalization/normalize.py`
   - `src/punctuation_normalization/normalize.py`
   - `src/blank_normalization/normalize.py`
   - `src/option_prefix/strip.py`
   - `src/finalize/build.py` bidi stripping logic

3. Copy their deterministic dedup baseline.
   - Exact question dedup.
   - Canonical question+options key.
   - Jaccard fuzzy question matching.
   - Drop or adjudicate label-conflicting duplicate groups.

### Priority 2 - Improve for our 30k pipeline

4. Replace manual annotation file exchange with a FastAPI-backed workflow.
   - Keep the same annotation fields: selected key, unsure, flagged, flag note, question edits, option edits, subdomain edits, time spent.
   - Store every submission in a database.
   - Add an adjudication queue for disagreements.

5. Add OCR-specific quality metrics.
   - PaddleOCR CER.
   - PaddleOCR WER.
   - Exact normalized text match.
   - Page-level extraction recall.
   - Human correction rate by source/page type.

6. Add source-stratified train/val/test splits.
   - Their repo only has eval/release snapshots.
   - For our training pipeline, prevent leakage by splitting at source/document/exam-paper level when possible.

7. Add data validation tests.
   - Test Urdu character normalization.
   - Test option prefix stripping.
   - Test dedup cluster behavior.
   - Test JSONL export schema.
   - Test no duplicate IDs and no missing required fields.

### Priority 3 - Avoid or redesign

8. Avoid relying only on vision LLM OCR for 30k entries.
   - It is expensive and less reproducible.
   - Use PaddleOCR as the default extractor.
   - Use vision LLMs for page classification, hard examples, or audit sampling.

9. Avoid dropping all annotation disagreements without adjudication.
   - Their Stage 21 drops disagreements.
   - For 30k entries, disagreements are useful signal.
   - Route them to senior annotators or domain specialists.

10. Avoid embedding every pipeline threshold in code.
   - Move dedup thresholds, subdomain caps, quality flags, batch size, and source rules into YAML.

---

## Suggested File/Artifact Plan for Our Pipeline

For a FastAPI + PaddleOCR + React RTL frontend + JSONL export stack:

```text
data/
  01_raw_sources/
  02_pdf_pages/
  03_paddleocr_raw/
  04_ocr_normalized/
  05_mcq_parsed/
  06_urdu_normalized/
  07_deduplicated/
  08_annotation_batches/
  09_annotated/
  10_adjudicated/
  11_splits/
  12_export_jsonl/

backend/
  FastAPI annotation API
  source registry
  OCR job queue
  validation endpoints

frontend/
  React RTL annotation UI
  review/adjudication UI
  progress dashboard

exports/
  train.jsonl
  val.jsonl
  test.jsonl
  dataset_card.md
  source_manifest.json
  normalization_report.json
```

Recommended JSONL row for our OCR-aware dataset:

```json
{
  "id": "unique_id",
  "source_id": "source_or_document_id",
  "page_image": "relative/path/page_0001.jpg",
  "crop_image": "relative/path/question_crop_0001.jpg",
  "question": "normalized Urdu question text",
  "options": {
    "A": "option text",
    "B": "option text",
    "C": "option text",
    "D": "option text"
  },
  "correct_key": "A",
  "domain": "STEM",
  "subdomain": "biology",
  "level": "SSC-I",
  "split": "train",
  "ocr_engine": "paddleocr",
  "normalization_version": "v1",
  "annotation_status": "adjudicated"
}
```

---

## Final Notes

- Best parts to replicate: staged pipeline, Urdu normalization, deterministic dedup, dual annotation, source metadata, clean JSON/JSONL exports.
- Biggest gaps to fix: OCR metrics, train/val/test split, automated tests, server-backed annotation, dataset versioning, and adjudication.
- Do not treat this repo as an OCR training reference. Treat it as a strong Urdu benchmark engineering reference with an OCR ingestion side path.
