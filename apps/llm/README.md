# Part 3: LLM-based Retrieval (`apps/llm/`)

Three retrieval models that each give one step of the search to an open-source LLM (4B parameters
or fewer), plus a fourth workflow that chains all three. Every model starts from our best Part 2
model, fine-tuned SPLADE, and is compared with the frozen Part 1 (BM25) and Part 2 (fine-tuned
SPLADE) runs on the Study queries. Run everything from the repository root.

| Model | LLM step | Hugging Face model |
|---|---|---|
| Model 1: question expansion | writes a short pseudo-answer; SPLADE searches with question + pseudo-answer | `Qwen/Qwen3-4B` |
| Model 2: reranking | scores each (question, paragraph) pair of SPLADE's top 100; score = P("yes") | `Qwen/Qwen3-Reranker-4B` |
| Model 3: paragraph expansion | writes 3 questions each candidate paragraph answers; SPLADE re-scores the expanded paragraphs | `Qwen/Qwen3-4B` |
| Workflow 4: all three | Model 1 retrieval, then Model 3 re-scoring, then Model 2 reranking | both |

## Setup (GPU server)

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r apps/llm/requirements.txt
export HF_HOME=/mnt/netstore1_home/<user>/hf_cache HF_HUB_CACHE=$HF_HOME/hub   # keep models on netstore
python -m unittest discover -s apps/llm/tests -t .                            # 20 tests, no GPU needed
```

When every run is finished, remove the downloaded models from netstore (course server rule):

```bash
rm -rf $HF_HUB_CACHE/models--Qwen--Qwen3-4B $HF_HUB_CACHE/models--Qwen--Qwen3-Reranker-4B
```

Frozen inputs from Parts 1 and 2 (not in git; nothing here retrains or re-encodes them):

```text
data/JSON Files/, data/Study.json, data/Test.json, data/qrels/
data/part1_runs/TheSearchParty_{paper,paragraph}_bm25_study.tsv         Part 1 BM25 (baseline)
data/part2_runs/marcelsSearchParty_{paper,paragraph}_sparseFinetuned_{study,test}.tsv   Part 2 baseline
data/part2_models/sparse_ft/                                              fine-tuned SPLADE model
data/part2_cache/data__part2_models__sparse_ft_top256.npz (+ _ids.json)   its 2.28M-paragraph index
```

## One command

```bash
bash bin/run.sh --llm                          # every stage in order (hours, needs a CUDA GPU)
bash bin/run.sh --llm candidates rerank        # only some stages
bash bin/run.sh --llm --dry-run                # print the commands only
```

Quick checks before the full run: `python -m apps.llm.expansion.query_expansion --split study --limit 20`,
`python -m apps.llm.reranking.rerank --split study --limit 5`, and
`python -m apps.llm.expansion.paragraph_expansion --candidates data/llm/candidates/study_top300.tsv --time_only 1000`
(prints how long expanding every candidate would take, to choose a depth of 100 or 300).

## Checking our results on a laptop (Mac, Linux or WSL)

Scoring the submitted runs again and redrawing the figures needs no GPU and no torch. These steps
were tested from a fresh clone with Python 3.12 and gave the same scores as the paper.

- **Python 3.10 to 3.13.** `ranx` needs `lz4`, which does not install on newer versions yet.
- **Ubuntu or WSL:** run `sudo apt install python3-venv python3-pip` first.
- **WSL:** clone the repository and put `data/` in your WSL home folder (`~`), not under `/mnt/c`.
  Windows folders are very slow from WSL.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install numpy scipy ranx matplotlib
```

Put these files in `data/` (names must match exactly; Linux is case-sensitive):

```text
data/Study.json, data/qrels/                                         course data
data/part1_runs/TheSearchParty_{paper,paragraph}_bm25_study.tsv      Part 1 BM25 runs
data/part2_runs/marcelsSearchParty_{paper,paragraph}_sparseFinetuned_study.tsv   Part 2 runs
data/runs/                     copy every .tsv from our "Retrieval Results" folder here
```

Then, from the repository root:

```bash
python -m unittest discover -s apps/llm/tests -t .   # 20 tests
python -m apps.llm.evaluation.score                  # data/evaluation/results_*.{json,md}
python -m apps.llm.evaluation.significance           # data/evaluation/significance_*
python -m apps.llm.evaluation.by_difficulty          # data/evaluation/mrr_by_difficulty_*.csv
python -m apps.llm.reporting.plot_results            # data/evaluation/figures/
Rscript apps/llm/reporting/plots.R                   # optional, needs R with ggplot2, jsonlite, dplyr, tidyr
```

Run these modules directly: `bash bin/run.sh --llm` checks for torch first, so it stops on a laptop
install.

- **Workflow 4** is left out of "Retrieval Results" by default (see below), so its scores can only
  be checked with its `*_Model4_study.tsv` files from the GPU server in `data/runs/`.
- **Running the LLM steps themselves** needs an NVIDIA GPU with CUDA and takes hours (see Setup).
  WSL2 can use the Windows NVIDIA driver with the same install commands; give WSL enough memory
  in `.wslconfig` to load the Part 2 index. On a Mac with Apple silicon, `pip install torch==2.7.1`
  from PyPI works and the code uses the Apple GPU (MPS), but we did not run the pipeline that way.

## Pipeline: what each step saves

Every step writes its output to disk before the next one starts, so evaluation only reads files
and no LLM output is generated twice. Files appear only once complete (written to a temporary
file, then renamed). LLM steps save one line per item as they go and resume where they stopped.
Each LLM output has a `run_info.json` next to it with the model, prompt, seed, settings and date.

| Stage | Command | Saves | Read by |
|---|---|---|---|
| candidates | `python -m apps.llm.candidates.splade_candidates --split study` (and `test`) | `data/llm/candidates/<split>_top300.tsv` | Models 2, 3 |
| expand_queries | `python -m apps.llm.expansion.query_expansion --split study` | `data/llm/expansions/queries_<split>.jsonl` | Model 1, Workflow 4 |
| model1 | `python -m apps.llm.retrieval.model1_search --split study` | `data/runs/*_Model1_<split>.tsv` | evaluation |
| rerank | `python -m apps.llm.reranking.rerank --split study --depth 100` | `data/llm/rerank/scores_<split>.jsonl` | Model 2, Workflow 4 |
| model2 | `python -m apps.llm.retrieval.model2_rerank_run --split study` | `data/runs/*_Model2_<split>.tsv` | evaluation |
| expand_paragraphs | `python -m apps.llm.expansion.paragraph_expansion --candidates data/llm/candidates/study_top300.tsv data/llm/candidates/test_top300.tsv --depth 100` | `data/llm/expansions/paragraphs.jsonl` | Model 3, Workflow 4 |
| model3 | `python -m apps.llm.retrieval.model3_rescore --split study` | `data/runs/*_Model3_<split>.tsv`, `data/llm/rescore/expanded_splade.npz` | evaluation |
| workflow4 | `python -m apps.llm.retrieval.workflow4_combined --split study` | `data/runs/*_Model4_<split>.tsv`, `data/llm/candidates/model1_<split>_top300.tsv`, `data/llm/rescore/workflow4_<split>.tsv` | evaluation |
| evaluate | `python -m apps.llm.evaluation.score`, `.significance`, `.by_difficulty` | `data/evaluation/results_*.{json,md}`, `per_query_*.csv`, `significance_*.{csv,txt}`, `mrr_by_difficulty_*.csv`, `unanswered_*.csv` | paper |
| figures | `python -m apps.llm.reporting.plot_results` (optional R versions: `Rscript apps/llm/reporting/plots.R`) | `data/evaluation/figures/*.{pdf,png}` (R: `data/evaluation/figures_r/`) | paper |
| package | `python -m apps.llm.evaluation.package_results` | `Retrieval Results/` (Model1 to Model3, checked) | submission |

## Key settings and why

- **Models (all Apache-2.0, 4B):** `Qwen/Qwen3-4B` for both expansion steps, `Qwen/Qwen3-Reranker-4B` for reranking. One model family, one install, and the same `transformers` version as Part 2.
- **Generation:** thinking mode off (`enable_thinking=False`), temperature 0.7, top-p 0.8, top-k 20 as the model card recommends for non-thinking mode, fixed seed 42. Every generated text is saved, and runs are built from the saved file, so results reproduce exactly without generating again.
- **Reranker score:** probability of "yes" from the yes/no logits at the last position, with the model card's prompt format and our own instruction ("Given a scientific research question, retrieve paragraphs from arXiv papers that answer the question").
- **Paragraph expansion:** only candidate paragraphs are expanded (all 2.28M would take far too long). The LLM sees only the paragraph, never a Study or Test question. Questions go in front of the paragraph so SPLADE's 512-token limit cuts the end of the original text, not the new words. Re-scoring uses no cap on output words (Part 2's 256 cap only existed to fit the full corpus in memory).
- **Paper runs:** a paper's score is its best paragraph's score (as in Part 2). Model 1 retrieves 3,000 paragraphs; Models 2, 3 and Workflow 4 fill any missing papers from the fine-tuned SPLADE (or Model 1) paper run, below the papers they found.
- **Workflow 4** is beyond the three models the spec names, so `package_results` leaves its files out unless `--include_model4` is given.

## Layout

```text
apps/llm/
├── common.py        paths, loading, run files, atomic saves, resumable caches, run_info
├── pipeline.py      runs every stage in order (bash bin/run.sh --llm)
├── candidates/      splade_candidates.py     fine-tuned SPLADE top 300 per query (Part 2 index)
├── expansion/       generator.py             Qwen3-4B generation (shared)
│                    query_expansion.py       Model 1: pseudo-answers
│                    paragraph_expansion.py   Model 3: questions per paragraph
├── reranking/       rerank.py                Model 2: Qwen3-Reranker-4B scores
├── retrieval/       model1_search.py, model2_rerank_run.py, model3_rescore.py, workflow4_combined.py
├── evaluation/      score.py, significance.py, by_difficulty.py, package_results.py
├── reporting/       plot_results.py          figures with no title inside the image
│                    plots.R                  the same figures and a few more in R (ggplot2)
└── tests/           fakes.py                 fake LLMs, so the tests need no GPU
                     test_common.py, test_rerank.py, test_evaluation.py,
                     test_expansion.py, test_retrieval_models_1_3.py
```

## AI Disclosure

- **Claude (Anthropic):** helped plan Part 3 (the choice of the three LLM approaches and the Qwen3 models), drafted the first version of the code in `apps/llm/`, the unit tests, this README, and helped organize the Git commits and write the R figure script (`reporting/plots.R`). Ran all the experiments on the USM GPU server.
- **Qwen3-4B and Qwen3-Reranker-4B:** the open-source LLMs that are part of the retrieval models themselves (see above), not tools used to write the project.
