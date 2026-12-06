"""Regression checks for rank_tools.py (Python standard library only)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rank_tools", ROOT / "rank_tools.py")
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)

TOOLS = [
    {"name": "get_weather", "description": "Fetch the current weather for a city.",
     "parameters": {"city": {"description": "City name.", "type": "str"}}},
    {"name": "stock_price", "description": "Get the latest stock price for a ticker symbol.",
     "parameters": {"symbol": {"description": "Ticker symbol.", "type": "str"}}},
    {"name": "random_joke", "description": "Return a random joke.", "parameters": {}},
]
ROW = {"id": 1, "query": "What is the weather in Paris? Also get the stock price of AAPL.",
       "tools": TOOLS, "answers": [{"name": "get_weather", "arguments": {"city": "Paris"}},
                                   {"name": "stock_price", "arguments": {"symbol": "AAPL"}}]}


class RankToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranker = rt.Ranker([ROW], "clause")

    def test_both_needed_tools_rank_above_distractor(self):
        order, _ = self.ranker.rank(ROW["query"], TOOLS)
        self.assertEqual(sorted(order[:2]), [0, 1])
        self.assertEqual(order[2], 2)

    def test_answers_do_not_change_ranking(self):
        changed = dict(ROW, answers=[{"name": "random_joke", "arguments": {}}])
        self.assertEqual(self.ranker.rank(ROW["query"], ROW["tools"]),
                         self.ranker.rank(changed["query"], changed["tools"]))

    def test_policies(self):
        order, scores = self.ranker.rank(ROW["query"], TOOLS)
        self.assertEqual(len(rt.select(order, scores, ("all", None))), 3)
        self.assertEqual(len(rt.select(order, scores, ("topk", 1))), 1)
        self.assertEqual(sorted(rt.select(order, scores, ("rel", 0.1))), [0, 1])
        # safe keeps everything when a clause matches no tool
        self.assertEqual(len(rt.select(order, scores, ("safe", 0.1), unmatched=True)), 3)
        self.assertEqual(sorted(rt.select(order, scores, ("safe", 0.1), unmatched=False)), [0, 1])
        # rel never returns an empty list, even when nothing matches
        self.assertEqual(len(rt.select([0, 1], [0.0, 0.0], ("rel", 0.5))), 1)

    def test_unmatched_clause(self):
        self.assertFalse(self.ranker.unmatched_clause(ROW["query"], TOOLS))
        self.assertTrue(self.ranker.unmatched_clause("Weather in Paris. Also translate hello into Zulu.", TOOLS[:2]))

    def test_metrics(self):
        res = rt.evaluate([ROW], self.ranker, [("topk", 1), ("rel", 0.1)])
        self.assertEqual(res["recall_at_k"][2], 1.0)
        self.assertEqual(res["completeness_at_k"][1], 0.0)
        self.assertEqual(res["filters"]["topk:1"]["retrieval_misses"], 1)
        self.assertEqual(res["filters"]["rel:0.1"]["completeness"], 1.0)

    def test_filter_output_is_ordered_subset_with_unchanged_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data", Path(tmp) / "out"
            data.mkdir()
            for split in ("train", "dev"):
                (data / f"{split}.jsonl").write_text(json.dumps(ROW) + "\n", encoding="utf-8")
            (data / "metadata.jsonl").write_text(json.dumps({"id": 1}) + "\n", encoding="utf-8")
            args = type("Args", (), {"keep": ["rel:0.1"], "output": out, "split": ["dev"],
                                     "ranker": "clause", "data": data,
                                     "add_random": 0, "seed": 5300})()
            rt.cmd_filter(args, self.ranker)
            row = json.loads((out / "dev.jsonl").read_text(encoding="utf-8"))
            self.assertEqual([t["name"] for t in row["tools"]], ["get_weather", "stock_price"])
            self.assertEqual(row["answers"], ROW["answers"])
            self.assertTrue((out / "metadata.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
