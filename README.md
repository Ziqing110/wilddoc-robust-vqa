WildDoc: Multi-Modal Document Understanding Pipeline
====================================================

Overview
--------

This project implements a multi-modal document understanding pipeline on the WildDoc benchmark. Given noisy, real-world document photos with blur, challenging illumination, and perspective distortions, the system:

- Retrieves the most relevant document region for a textual query using a vision–language encoder.
- Runs a visual question answering (VQA) model on the retrieved region to generate an answer.
- Evaluates question answering performance with Exact Match (EM) and token-level F1.
- Analyzes robustness under blur, illumination changes, and perspective distortions.

The goal is to approximate realistic deployment scenarios such as mobile document capture, invoice processing, and assistive reading tools, rather than assuming clean, perfectly scanned PDFs.

Environment (OpenAI VQA)
------------------------

The VQA component is designed to call the OpenAI API. You must set an environment variable locally:

- `OPENAI_API_KEY`: your OpenAI API key

This repository **does not** include any API keys. Create a local `.env` file (kept out of git by `.gitignore`) or export the variable in your shell before running VQA-related scripts.

Project Structure
-----------------

Planned structure of the repository:

- `src/wilddoc/`
  - `data.py` – WildDoc loading, preprocessing, and synthetic degradations.
  - `retrieval.py` – multi-modal retrieval components and index helpers.
  - `vqa.py` – VQA model wrapper and inference utilities.
  - `metrics.py` – EM/F1 and retrieval metrics.
  - `robustness.py` – robustness experiment helpers under blur/lighting/perspective.
  - `utils.py` – shared utilities (seeding, logging, simple config handling).
- `scripts/`
  - `build_index.py` – build a retrieval index over a WildDoc subset.
  - `run_retrieval_eval.py` – evaluate retrieval performance.
  - `run_vqa_eval.py` – run VQA and compute EM/F1.
  - `run_robustness_eval.py` – measure robustness under different degradations.
- `notebooks/`
  - Original assignment notebook and optional demo notebook that calls into the `wilddoc` library.

Status
------

This repository is being actively converted from an assignment notebook into a reusable library plus CLI scripts. The initial commit sets up the project skeleton; subsequent commits will move the core logic into `src/wilddoc/` and implement the scripts under `scripts/`.

Quick CLI Usage
---------------

Build an index manifest from `questions.csv` and local images:

- `python scripts/build_index.py --questions-csv data/questions.csv --image-dir data/images --output-json data/index_manifest.json`

Evaluate retrieval from a prediction CSV:

- `python scripts/run_retrieval_eval.py --csv data/retrieval_predictions.csv --k 5`

Evaluate VQA from a prediction CSV:

- `python scripts/run_vqa_eval.py --csv data/vqa_predictions.csv`

Evaluate robustness (overall + per condition) from a prediction CSV:

- `python scripts/run_robustness_eval.py --csv data/robustness_predictions.csv --condition-col condition`

