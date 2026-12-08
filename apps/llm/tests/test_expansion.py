"""Tests for the Qwen3-4B expansion steps: Model 1 (question expansion) and Model 3 (paragraph expansion).

Run from the repository root:
    python -m unittest discover -s apps/llm/tests -t .
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apps.llm.common import JsonlCache
from apps.llm.tests.fakes import FakeGenerator


class TestExpansion(unittest.TestCase):
    def test_parse_questions_strips_numbering(self):
        from apps.llm.expansion.paragraph_expansion import parse_questions
        reply = "1. What is X?\n- How does Y work?\n\nQ3: Why Z?\n4) extra one?"
        self.assertEqual(parse_questions(reply), ["What is X?", "How does Y work?", "Why Z?"])

    def test_questions_go_before_the_paragraph(self):
        from apps.llm.expansion.paragraph_expansion import expanded_text
        self.assertEqual(expanded_text(["Q1?", "Q2?"], "Paragraph."), "Q1? Q2? Paragraph.")

    def test_paragraph_expansion_never_sees_queries_and_resumes(self):
        from apps.llm.expansion import paragraph_expansion as pe
        with tempfile.TemporaryDirectory() as d:
            cache = JsonlCache(Path(d) / "p.jsonl")
            gen = FakeGenerator("What is A?\nWhat is B?")
            texts = {"a_1": "alpha", "b_1": "beta"}
            pe.expand_paragraphs(["a_1", "b_1"], cache, gen, batch_size=1, texts=texts)
            pe.expand_paragraphs(["a_1", "b_1"], cache, gen, batch_size=1, texts=texts)
            self.assertEqual(gen.calls, 2)              # second call generated nothing new
            self.assertEqual(cache.get("a_1")["questions"], ["What is A?", "What is B?"])
            self.assertNotIn("Question:", pe.PROMPT)    # the paragraph prompt holds no search question

    def test_query_expansion_and_loading(self):
        from apps.llm.expansion import query_expansion as qe
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "q.jsonl"
            cache = JsonlCache(path)
            qe.expand_queries({"7": "What is RAG?"}, cache, FakeGenerator("RAG retrieves passages."))
            with mock.patch.object(qe, "expansions_path", return_value=path), \
                 mock.patch.object(qe, "queries_dict", return_value={"7": "What is RAG?"}):
                self.assertEqual(qe.load_expanded_queries("study", repeat_query=2),
                                 {"7": "What is RAG? What is RAG? RAG retrieves passages."})


if __name__ == "__main__":
    unittest.main()
