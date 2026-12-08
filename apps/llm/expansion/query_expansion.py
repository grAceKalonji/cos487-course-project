"""Step 2 (Model 1): Qwen3-4B writes a short pseudo-answer for every question (query2doc style).

The pseudo-answer is written in the vocabulary of a scientific paragraph, so a question that
rewords the paper ("error-resistant quantum operations") gains words that the answer actually
uses ("fault-tolerant gates"). Only the 250 Study and 250 Test questions are expanded.

Run from the repository root (GPU server):
    python -m apps.llm.expansion.query_expansion --split study
    python -m apps.llm.expansion.query_expansion --split test

Saves data/llm/expansions/queries_<split>.jsonl   {"id": qid, "query": ..., "expansion": ...}
      data/llm/expansions/queries_<split>.run_info.json
Resumable: questions already in the file are skipped.
"""
import argparse

from apps.llm.common import EXP_DIR, JsonlCache, queries_dict, save_run_info

PROMPT = ("Write one short paragraph, as it would appear in a scientific research paper, that answers "
          "the following question. Use the technical terms a researcher would use. Do not repeat the "
          "question and do not add a title.\n\nQuestion: {query}")


def expansions_path(split):
    return EXP_DIR / f"queries_{split}.jsonl"


def expand_queries(queries, cache, generator, batch_size=16):
    """Generate a pseudo-answer for every query id not yet in the cache."""
    todo = cache.missing(queries)
    print(f"{len(queries) - len(todo)} already saved, {len(todo)} to generate")
    for start in range(0, len(todo), batch_size):
        ids = todo[start:start + batch_size]
        replies = generator.generate([PROMPT.format(query=queries[q]) for q in ids])
        cache.add_many({"id": q, "query": queries[q], "expansion": r} for q, r in zip(ids, replies))
        print(f"  {min(start + batch_size, len(todo))} / {len(todo)}")
    return cache


def load_expanded_queries(split, repeat_query=1):
    """{qid: question repeated `repeat_query` times + pseudo-answer} for retrieval."""
    cache = JsonlCache(expansions_path(split))
    queries = queries_dict(split)
    missing = cache.missing(queries)
    if missing:
        raise SystemExit(f"{len(missing)} {split} questions have no expansion yet; "
                         f"run python -m apps.llm.expansion.query_expansion --split {split}")
    return {q: " ".join([t] * repeat_query + [cache.get(q)["expansion"]]) for q, t in queries.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="study", choices=["study", "test"])
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (testing)")
    args = p.parse_args()

    from apps.llm.expansion.generator import QwenGenerator
    queries = queries_dict(args.split)
    if args.limit:
        queries = dict(list(queries.items())[:args.limit])
    cache = JsonlCache(expansions_path(args.split))
    if not cache.missing(queries):
        print(f"All {len(queries)} expansions already saved in {cache.path}")
        return
    gen = QwenGenerator(seed=args.seed)
    expand_queries(queries, cache, gen, args.batch_size)
    save_run_info(EXP_DIR / f"queries_{args.split}.run_info.json", step="query_expansion",
                  prompt=PROMPT, split=args.split, **gen.settings())
    print(f"Saved {cache.path}")


if __name__ == "__main__":
    main()
