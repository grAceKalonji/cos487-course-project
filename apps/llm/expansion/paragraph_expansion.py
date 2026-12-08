"""Step 6 (Model 3): Qwen3-4B writes the questions each candidate paragraph answers (doc2query style).

Expanding all 2.28M paragraphs is not possible in our time, so only the paragraphs that SPLADE
retrieves for some query (the candidate files) are expanded. The LLM sees ONLY the paragraph
text, never a Study or Test question, so no test information leaks into the expansion.
One file is shared by Study, Test and Workflow 4: a paragraph is expanded once, ever.

Run from the repository root (GPU server), after the candidate step:
    python -m apps.llm.expansion.paragraph_expansion --candidates data/llm/candidates/study_top300.tsv --depth 100
    python -m apps.llm.expansion.paragraph_expansion --candidates data/llm/candidates/test_top300.tsv --depth 100
    python -m apps.llm.expansion.paragraph_expansion --time_only 1000     # time 1,000 paragraphs first

Saves data/llm/expansions/paragraphs.jsonl   {"id": paragraph_id, "questions": [...]}
      data/llm/expansions/paragraphs.run_info.json
Resumable: paragraphs already in the file are skipped.
"""
import argparse
import re
import time

from apps.llm.common import EXP_DIR, JsonlCache, load_paragraph_texts, read_candidates, save_run_info

PROMPT = ("Here is a paragraph from a scientific research paper. Write {n} different questions that "
          "this paragraph answers, as a researcher searching for it might ask them. Use different "
          "wording from the paragraph where you can. Write one question per line, with no numbering "
          "and nothing else.\n\nParagraph: {text}")
N_QUESTIONS = 3
MAX_PARAGRAPH_CHARS = 3000          # very long paragraphs are cut before prompting
PARAGRAPHS = EXP_DIR / "paragraphs.jsonl"
NUMBERING = re.compile(r"^\s*(?:[-*•]|\d+[.)]|Q\d*[:.])\s*", re.I)


def parse_questions(reply, n=N_QUESTIONS):
    """LLM reply -> list of up to n non-empty questions (numbering and bullets removed)."""
    out = []
    for line in reply.splitlines():
        line = NUMBERING.sub("", line).strip()
        if len(line) > 3:
            out.append(line)
    return out[:n]


def expanded_text(questions, paragraph):
    """Questions FIRST, then the paragraph: if SPLADE's 512-token limit cuts a long text, it cuts
    the end of the original paragraph, not the new words."""
    return " ".join(questions + [paragraph])


def candidate_ids(paths, depth):
    ids = []
    for path in paths:
        for items in read_candidates(path, depth).values():
            ids.extend(pid for pid, _ in items)
    return list(dict.fromkeys(ids))          # unique, keep first-seen order


def expand_paragraphs(para_ids, cache, generator, batch_size=16, texts=None):
    """Generate questions for every paragraph id not yet in the cache."""
    todo = cache.missing(para_ids)
    print(f"{len(para_ids) - len(todo):,} already saved, {len(todo):,} to generate")
    texts = texts if texts is not None else load_paragraph_texts(todo)
    todo = [pid for pid in todo if texts.get(pid)]
    t = time.time()
    for start in range(0, len(todo), batch_size):
        ids = todo[start:start + batch_size]
        prompts = [PROMPT.format(n=N_QUESTIONS, text=texts[pid][:MAX_PARAGRAPH_CHARS]) for pid in ids]
        replies = generator.generate(prompts)
        cache.add_many({"id": pid, "questions": parse_questions(r)} for pid, r in zip(ids, replies))
        done = min(start + batch_size, len(todo))
        if done % (batch_size * 20) == 0 or done == len(todo):
            rate = done / max(time.time() - t, 1e-9)
            print(f"  {done:,} / {len(todo):,}  ({rate:.1f} paragraphs/s, about "
                  f"{(len(todo) - done) / max(rate, 1e-9) / 3600:.1f} h left)")
    return cache


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", nargs="+", default=[], help="candidate files whose paragraphs to expand")
    p.add_argument("--depth", type=int, default=100, help="expand the top N candidates per query")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time_only", type=int, default=0,
                   help="generate for this many paragraphs, report the speed, and save nothing")
    args = p.parse_args()

    from apps.llm.expansion.generator import QwenGenerator
    ids = candidate_ids(args.candidates, args.depth)
    gen = QwenGenerator(seed=args.seed, max_new_tokens=120)
    if args.time_only:
        sample = ids[:args.time_only]
        texts = load_paragraph_texts(sample)
        sample = [pid for pid in sample if texts.get(pid)]
        t = time.time()
        for start in range(0, len(sample), args.batch_size):
            gen.generate([PROMPT.format(n=N_QUESTIONS, text=texts[pid][:MAX_PARAGRAPH_CHARS])
                          for pid in sample[start:start + args.batch_size]])
        rate = len(sample) / (time.time() - t)
        print(f"{rate:.2f} paragraphs/s -> all {len(ids):,} candidates would take {len(ids) / rate / 3600:.1f} h")
        return

    cache = JsonlCache(PARAGRAPHS)
    expand_paragraphs(ids, cache, gen, args.batch_size)
    save_run_info(EXP_DIR / "paragraphs.run_info.json", step="paragraph_expansion", prompt=PROMPT,
                  n_questions=N_QUESTIONS, max_paragraph_chars=MAX_PARAGRAPH_CHARS,
                  candidate_files=args.candidates, depth=args.depth, **gen.settings())
    print(f"Saved {cache.path} ({len(cache):,} paragraphs)")


if __name__ == "__main__":
    main()
