"""Model 1 run files: fine-tuned SPLADE searches with each question plus its Qwen3-4B pseudo-answer.

Reads data/llm/expansions/queries_<split>.jsonl (step 2) and the Part 2 SPLADE index.
Paper ranking keeps the Part 2 rule: retrieve 3,000 paragraphs, a paper's score is its best
paragraph's score.

Run from the repository root (GPU server):
    python -m apps.llm.retrieval.model1_search --split study
    python -m apps.llm.retrieval.model1_search --split test

Saves data/runs/marcelsSearchParty_{paragraph,paper}_Model1_<split>.tsv (+ run_info)
"""
import argparse

from apps.llm.common import RUN_DIR, paper_run_from_paragraphs, run_name, save_run, save_run_info


def build_runs(para_pool_run, top_k=100):
    """Paragraph run (top k) and paper run (best paragraph over the whole pool)."""
    para = {q: items[:top_k] for q, items in para_pool_run.items()}
    paper = paper_run_from_paragraphs(para_pool_run, k=top_k)
    for q, items in paper.items():
        if len(items) < top_k:
            print(f"  warning: query {q} reached only {len(items)} papers; raise --para_pool")
    return para, paper


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="study", choices=["study", "test"])
    p.add_argument("--para_pool", type=int, default=3000)
    p.add_argument("--repeat_query", type=int, default=1,
                   help="how many times the original question is repeated before the pseudo-answer")
    p.add_argument("--top_k", type=int, default=100)
    args = p.parse_args()

    from apps.llm.candidates.splade_candidates import SpladeIndex
    from apps.llm.expansion.query_expansion import expansions_path, load_expanded_queries

    queries = load_expanded_queries(args.split, args.repeat_query)
    pool = SpladeIndex().search(queries, args.para_pool)
    para, paper = build_runs(pool, args.top_k)
    for level, run in (("paragraph", para), ("paper", paper)):
        path = save_run(run, "Model1", level, args.split, args.top_k)
        print(f"Wrote {path}")
    save_run_info(RUN_DIR / f"{run_name('Model1', 'run_info', args.split)}.json", step="model1_search",
                  expansions=str(expansions_path(args.split)), para_pool=args.para_pool,
                  repeat_query=args.repeat_query, retriever="fine-tuned SPLADE (Part 2)")


if __name__ == "__main__":
    main()
