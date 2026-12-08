# COS487 Information Retrieval - Course Project
Code for the course project in COS487 Information Retrieval at the University of Southern Maine:
searching a collection of 34,308 arXiv papers (2,275,574 paragraphs) at the paper and paragraph level.

- **Part 1** (team Search Party): preprocessing, TF-IDF and BM25 retrieval, evaluation, and a search
  interface, in `apps/`. BM25 is the baseline for Part 2.
- **Part 2** (marcelsSearchParty, Grace Kalonji): dense (SciNCL) and sparse neural (SPLADE) retrieval,
  fine-tuned on the Train queries, in `part2/`. See [Part 2: Neural Retrieval](#part-2-neural-retrieval).
- **Part 3** (Grace Kalonji and Jack Bergin): LLM-based retrieval with open-source Qwen3 models
  (question expansion, reranking, paragraph expansion) on top of fine-tuned SPLADE, in `apps/llm/`.
  See [Part 3: LLM-based Retrieval](#part-3-llm-based-retrieval).

## Team Details
Name: Search Party

Members:
- Clayton Durepos (Contact)
- Ella Hawkins
- Jack Bergin
- Grace Kalonji

## Repository Structure
Each part of the project has its own folder under `apps/`.

```text
data/                  Project data (corpus, processed tokens, indexes)
bin/                   Install and run scripts
part2/                 Part 2 neural retrieval (dense and sparse), see part2/README.md
apps/
├── processing/        Scripts for pre-processing data
├── retrieval/         Retrieval systems and index script
├── evaluation/        Evaluation scripts
├── llm/               Part 3 LLM-based retrieval (see apps/llm/README.md)
├── prod/
    ├── backend/           Search service backend
    └── frontend/          Search interface
        └── src/
            ├── api/         Files for API-related functions
            ├── components/  UI components
            └── hooks/       Shared browser-side state, such as recent searches
```

## Use Guide

### Data Setup
Users must download COS487 Information Retrieval course data files. For installation, ~9GB of disk space is required. Arrange data files as specified below.
```text
data/
├── JSON Files/     Unzipped data corpus
├── qrels/          QREL files
├── Study.json
└── Test.json
```

### Quick Run
To launch this application on Linux or MacOS, first set up the data (as outlined above). Then, run the following commands in a bash terminal from the repository root. By default, the backend runs on `localhost:8000` and the frontend runs on `localhost:5173`.

To set up environment and install dependencies:

```bash
bash bin/install.sh
```

`bin/run.sh` takes the mode to run as its first argument. To launch the search interface:

```bash
bash bin/run.sh --prod
```

To run the research pipeline:

```bash
bash bin/run.sh --eval
```

Edit `apps/evaluation/config.yaml` to change query sets, metrics, levels, and stemming.
See `apps/evaluation/README.md` for more details.

### Manual Run
Install Python dependencies once from the repository root:

```bash
pip install -r requirements.txt
```

##### Environment Build
```bash
python -m apps.processing.preprocess
python -m apps.retrieval.index
```

##### Backend
From the repository root:

```bash
uvicorn apps.prod.backend.main:app --reload --port 8000
```

##### Frontend
In a second terminal:

```bash
cd apps/prod/frontend
npm install
npm run dev
```

##### Evaluation
```bash
python -m apps.evaluation.evaluate
```

## Part 2: Neural Retrieval
Part 2 lives in `part2/`; `part2/README.md` lists every command in order with its outputs, run times
and settings. In short, from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
# GPU servers (NVIDIA driver = CUDA 12.6): install this exact torch build first
python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r part2/requirements.txt
python -m unittest discover -s part2/tests -t .

python -m part2.dense_finetune                       # fine-tune SciNCL on Train
python -m part2.dense_retrieve --model data/part2_models/dense_ft --split study   # and --split test
python -m part2.sparse_finetune                      # fine-tune SPLADE on Train
python -m part2.sparse_retrieve --model data/part2_models/sparse_ft --split study --run_tag sparseFinetuned   # and --split test
python -m part2.evaluate_part2                       # metrics + significance vs Part 1 BM25
python -m part2.package_results                      # builds submission/Retrieval Results/
```

Part 2 needs Part 1's BM25 Study runs in `data/part1_runs/` (made by `bash bin/run.sh --eval`) and a
CUDA GPU for encoding the corpus (about 3.5 hours on an RTX A5000 for SciNCL).

## Part 3: LLM-based Retrieval
Part 3 lives in `apps/llm/`; `apps/llm/README.md` lists every stage, the file each one saves,
the settings and the AI disclosure. On the GPU server, from the repository root:

```bash
python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r apps/llm/requirements.txt
python -m unittest discover -s apps/llm/tests -t .
bash bin/run.sh --llm                 # all stages in order; or name stages, or add --dry-run
Rscript apps/llm/reporting/plots.R    # optional: ggplot versions of the figures (needs R)
```

It needs the frozen Part 1 BM25 runs, the Part 2 fine-tuned SPLADE runs, model and index in
`data/` (listed in `apps/llm/README.md`). Results land in `data/runs/` and `data/evaluation/`,
and the submission files in `Retrieval Results/`.

## Course Required Documentation

### Team Member Contributions

#### Clayton Durepos

- Backend System Architecture and Code
- Evaluation Pipeline
- `run.sh` branching for `--prod` and `--eval`
- Post-Integration Frontend Design

#### Ella Hawkins

- Indexer Component
- BM25 System
- `install.sh`, `run.sh`

#### Grace Kalonji

- TF-IDF System
- Frontend Design
- Part 2 (individual): all code in `part2/` (data loading, SciNCL and SPLADE retrieval, fine-tuning, evaluation, Test annotation, packaging)
- Part 3: shared setup and SPLADE candidates, Model 2 (reranking), evaluation and significance testing, Workflow 4, merging the paper

#### Jack Bergin

- Preprocessor System
- Frontend Construction
- Part 3: Model 1 (question expansion), Model 3 (paragraph expansion), the figures (Python and R), and the README

### AI Disclosure

- **Part 3:** we used Claude (Anthropic) to help plan the Part 3 experiments (the choice of the three
  LLM approaches and the Qwen3 models), to draft the first version of the code in `apps/llm/`, the
  READMEs and the paper, and to help organize the Git commits and write the R figure script. We
  reviewed every file and every section by hand, ran all the experiments ourselves on the USM GPU
  server, and revised the writing before submitting. Details are in `apps/llm/README.md`.
- Qwen3-4B and Qwen3-Reranker-4B are part of the Part 3 retrieval models themselves, not tools used
  to write the project.
