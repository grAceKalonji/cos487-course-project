"""Model 3 run files: SPLADE re-scores each candidate paragraph with its Qwen3-4B questions added.

For every candidate paragraph, the generated questions (step 6) are put IN FRONT of the paragraph
and the fine-tuned SPLADE model encodes the expanded text with a 512-token input and NO cap on the
number of output words (Part 2's 256-word cap only existed to fit 2.28M paragraphs in memory;
here only the candidates are encoded). The question is encoded the same way as in Part 2, and the
score is the dot product. The expanded encodings are cached, so each paragraph is encoded once.

Run from the repository root (GPU server), after steps 1 and 6:
    python -m apps.llm.retrieval.model3_rescore --split study
    python -m apps.llm.retrieval.model3_rescore --split test

Saves data/runs/marcelsSearchParty_{paragraph,paper}_Model3_<split>.tsv (+ run_info)
      data/llm/rescore/expanded_splade.npz + _ids.json   (cached expanded paragraph vectors)
"""
import argparse
import json

import numpy as np

from apps.llm.common import (CAND_DIR, RESCORE_DIR, RUN_DIR, JsonlCache, atomic_path, baseline_run_path,
                             load_paragraph_texts, paper_run_from_paragraphs, queries_dict, read_candidates,
                             read_run, run_name, save_run, save_run_info)

VEC_PATH = RESCORE_DIR / "expanded_splade.npz"
IDS_PATH = RESCORE_DIR / "expanded_splade_ids.json"


class ExpandedVectors:
    """Cached SPLADE vectors of expanded paragraphs (questions + paragraph), one row per paragraph."""

    def __init__(self, vec_path=VEC_PATH, ids_path=IDS_PATH):
        from scipy.sparse import load_npz
        self.vec_path, self.ids_path = vec_path, ids_path
        self.ids, self.matrix = [], None
        if vec_path.exists() and ids_path.exists():
            self.ids = json.loads(ids_path.read_text())
            self.matrix = load_npz(vec_path).tocsr()
        self.row = {pid: i for i, pid in enumerate(self.ids)}

    def missing(self, pids):
        return [p for p in dict.fromkeys(pids) if p not in self.row]

    def add(self, pids, csr):
        from scipy.sparse import save_npz, vstack
        self.matrix = csr if self.matrix is None else vstack([self.matrix, csr]).tocsr()
        for p in pids:
            self.row[p] = len(self.ids)
            self.ids.append(p)
        with atomic_path(self.vec_path) as tmp:
            with open(tmp, "wb") as f:                 # a file object stops numpy adding ".npz"
                save_npz(f, self.matrix)
        with atomic_path(self.ids_path) as tmp:
            tmp.write_text(json.dumps(self.ids))

    def rows(self, pids):
        return self.matrix[[self.row[p] for p in pids]]


def expanded_texts(pids, questions_cache, texts):
    """Paragraph id -> questions first, then the paragraph (paragraph alone if it has no questions)."""
    from apps.llm.expansion.paragraph_expansion import expanded_text
    out = {}
    for pid in pids:
        row = questions_cache.get(pid)
        out[pid] = expanded_text(row["questions"] if row else [], texts.get(pid, ""))
    return out


def encode_missing(model, vectors, pids, questions_cache, batch_size=32, chunk=20_000):
    from part2.sparse_retrieve import to_csr
    todo = vectors.missing(pids)
    print(f"{len(pids) - len(todo):,} expanded paragraphs already encoded, {len(todo):,} to encode")
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        texts = expanded_texts(part, questions_cache, load_paragraph_texts(part))
        emb = model.encode_document([texts[p] for p in part], batch_size=batch_size,
                                    convert_to_sparse_tensor=True, max_active_dims=None)
        vectors.add(part, to_csr(emb))


def score_candidates(q_vectors, cands, vectors):
    """q_vectors: {qid: 1 x vocab CSR row}; returns {qid: [(pid, score), ...]} best first."""
    out = {}
    for q, items in cands.items():
        pids = [pid for pid, _ in items]
        scores = np.asarray((vectors.rows(pids) @ q_vectors[q].T).todense()).ravel()
        out[q] = sorted(zip(pids, scores.tolist()), key=lambda x: -x[1])
    return out


def rescore(model, cands, queries, batch_size=32):
    """Full Model 3 step for any candidate set: encode what is missing, then score."""
    from apps.llm.expansion.paragraph_expansion import PARAGRAPHS
    from part2.sparse_retrieve import to_csr
    questions = JsonlCache(PARAGRAPHS)
    pids = [pid for items in cands.values() for pid, _ in items]
    no_q = len(questions.missing(set(pids)))
    if no_q:
        print(f"  note: {no_q:,} candidate paragraphs have no generated questions; they are scored as is")
    vectors = ExpandedVectors()
    encode_missing(model, vectors, pids, questions, batch_size)
    qids = list(cands)
    q_csr = to_csr(model.encode_query([queries[q] for q in qids], batch_size=batch_size, convert_to_sparse_tensor=True))
    return score_candidates({q: q_csr[i] for i, q in enumerate(qids)}, cands, vectors)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="study", choices=["study", "test"])
    p.add_argument("--depth", type=int, default=100, help="re-score the top N candidates per query")
    p.add_argument("--top_k", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    from apps.llm.candidates.splade_candidates import load_splade_model
    cands = read_candidates(CAND_DIR / f"{args.split}_top300.tsv", args.depth)
    run = rescore(load_splade_model(), cands, queries_dict(args.split), args.batch_size)
    para = {q: items[:args.top_k] for q, items in run.items()}
    paper = paper_run_from_paragraphs(run, k=args.top_k,
                                      fallback=read_run(baseline_run_path("splade_ft", "paper", args.split)))
    for level, r in (("paragraph", para), ("paper", paper)):
        print(f"Wrote {save_run(r, 'Model3', level, args.split, args.top_k)}")
    save_run_info(RUN_DIR / f"{run_name('Model3', 'run_info', args.split)}.json", step="model3_rescore",
                  depth=args.depth, max_seq_length=512, max_active_dims=None, questions_first=True,
                  paper_fallback=str(baseline_run_path("splade_ft", "paper", args.split)))


if __name__ == "__main__":
    main()
