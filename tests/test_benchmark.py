import json
from pathlib import Path
import tempfile
import unittest

from benchmark.checkpoint import exclusive, initialize, pending, save
from benchmark.engine import GREEDY, format_prompt, validate_response
from benchmark.run import configuration, plan
from benchmark.scoring import compare, extract, gold, number, score, summarize


def completion(text, stop="eos", context_truncated=False):
    return {"text": text, "stop": stop, "context_truncated": context_truncated}


class AnswerTests(unittest.TestCase):
    def test_exact_arithmetic(self):
        self.assertEqual(number("−$1,200.00"), -1200)
        self.assertEqual(number("0.125"), number("1/8"))
        self.assertEqual(gold("cost 38\n#### 3,550"), "3550")
        with self.assertRaises(ValueError):
            gold("There are 34")

    def test_final_answer_formats(self):
        cases = {
            "#### 1\nOn second thought\n#### $2,400.00": "2400",
            "There were 23. The final answer is **−3.5**.": "-7/2",
            "3 * 4 = 12 pages/week": "12",
            r"\[ \boxed{\frac{3}{4}} \]": "3/4",
            "#### 50%": "50",
            "Therefore, Alexis paid $41 for the shoes.": "41",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract(text)[0], expected)

    def test_ambiguous_or_malformed(self):
        for text in ["", "####", "17\n#### unknown", "#### 2 or 3", "#### 7 / 0",
                     "#### 4 + 8", "#### 1,20", "#### 5.2.1", "3 + 4 = "]:
            with self.subTest(text=text):
                self.assertIsNone(extract(text)[0])

    def test_failures_never_earn_credit(self):
        cases = [(completion("8", "limit"), "truncated"),
                 (completion("8", context_truncated=True), "truncated"),
                 (completion("", "timeout"), "timeout"), (completion("n/a"), "unparsed")]
        for row, method in cases:
            self.assertEqual(score(row, "8"), {"answer": None, "method": method, "correct": False})


class MetricTests(unittest.TestCase):
    def test_agreement_and_correctness_are_distinct(self):
        def results(values):
            return {i: score(completion(str(x)), "1") for i, x in enumerate(values)}

        a = results([1, 1, 2, 2, 3, None, None])
        b = results([1, 3, 1, 2, 4, 1, None])
        self.assertEqual(compare(a, dict(reversed(b.items()))), dict(
            n=7, valid_pairs=5, agree=2, both_correct=1, lost=1, gained=2, both_wrong=3))
        with self.assertRaises(ValueError):
            compare(a, {**b, 8: b[0]})

    def test_aggregation_uses_all_questions_and_fixed_work_medians(self):
        rows = [dict(prompt_per_second=v, predicted_per_second=v/2, latency_ms=v+10)
                for v in (10, 30, 20, 900)]
        scores = {0: score(completion("3"), "3"), 1: score(completion(""), "3")}
        stats = summarize(scores, rows, [dict(load_s=1, peak_bytes=20), dict(load_s=2, peak_bytes=17)])
        self.assertEqual(stats["accuracy"], 0.5)
        self.assertEqual(stats["decode_tps"], 12.5)
        self.assertEqual(stats["latency_ms"], 35)
        self.assertEqual(stats["load_s"], 1.5)
        self.assertEqual(stats["peak_bytes"], 20)


class ProtocolTests(unittest.TestCase):
    def test_prompt_and_balanced_plan(self):
        cfg = configuration()
        blocks = plan(cfg, False)
        self.assertEqual(blocks, plan(cfg, False))
        ids = sum(blocks, [])
        self.assertEqual(sorted(ids), list(range(1319)))
        self.assertEqual(len(blocks) % 2, 0)
        self.assertEqual(plan(cfg, True), [list(range(32))])
        self.assertEqual(format_prompt("sys", "q"), "<|im_start|>system\nsys<|im_end|>\n"
                         "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n")

    def test_rejects_sampling_cache_and_length_drift(self):
        settings = dict(GREEDY, ignore_eos=True, n_predict=96)
        response = dict(generation_settings=settings, tokens_evaluated=7, tokens_predicted=96,
                        timings=dict(cache_n=0, prompt_n=7, predicted_n=96))
        validate_response(response, settings)
        for changes in ({"generation_settings": dict(settings, top_k=40)},
                        {"timings": dict(response["timings"], cache_n=1)},
                        {"tokens_predicted": 95}):
            with self.assertRaises(ValueError):
                validate_response({**response, **changes}, settings)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_interrupted_and_duplicate_writes(self):
        data = {"id": 1, "stop": "eos"}
        save(self.root / "1.json", data)
        (self.root / "2.tmp").write_text("{")
        self.assertEqual(pending(self.root, [1, 2]), [2])
        save(self.root / "2.json", dict(data, id=2))
        # Simulate a crash after link(), before unlink().
        (self.root / "1.tmp").hardlink_to(self.root / "1.json")
        with self.assertRaises(FileExistsError):
            save(self.root / "1.json", dict(data, id=999))
        self.assertEqual(json.loads((self.root / "1.json").read_text()), data)
        self.assertEqual(pending(self.root, [1, 2]), [])
        with self.assertRaises(ValueError):
            pending(self.root, [1, 1])

    def test_resume_rejects_mismatched_metadata(self):
        initialize(self.root, {"seed": 1})
        initialize(self.root, {"seed": 1})
        with self.assertRaises(ValueError):
            initialize(self.root, {"seed": 2})
        save(self.root / "1.json", {"id": 2, "stop": "eos"})
        with self.assertRaises(ValueError):
            pending(self.root, [1])

    def test_concurrent_writer_blocked(self):
        with exclusive(self.root):
            with self.assertRaises(SystemExit), exclusive(self.root):
                self.fail("Second lock was granted")
        with exclusive(self.root):
            self.assertTrue((self.root / "run.lock").exists())
