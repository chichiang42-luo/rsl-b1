"""Offline checks for the outcome tables, splits and source-only distribution."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import run_extended, summarize

ROOT = Path(__file__).resolve().parents[1]


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds, cls.parts = summarize.records()

    def test_tables(self):
        self.assertEqual(self.seeds, list(range(31901, 31906)))
        results = summarize.summaries(self.seeds, self.parts)
        self.assertEqual(results["A1"][1], results["A3"][1])
        self.assertAlmostEqual(results["A3"][0], .143622, places=6)
        for arm, expected in [("A1", .128734), ("A5", .539009), ("A6", .117296)]:
            self.assertAlmostEqual(results[arm][1], expected, places=6)
        domains = summarize.by_domain(self.seeds, self.parts)
        self.assertAlmostEqual(domains["double"][0], .058577, places=6)
        self.assertAlmostEqual(domains["high"][1], 1.658434, places=6)

    def test_disjoint_radius_intervals(self):
        data = ROOT / "benchmark" / "data"
        for split in ("train", "support", "double", "independent", "combo"):
            r = np.load(data / f"{split}_meta.npy", allow_pickle=False)[:, 0]
            gap = ((8 <= r) & (r < 10)) | ((19 <= r) & (r < 21))
            self.assertTrue(np.all(gap) if split in summarize.DOMAINS else not np.any(gap))
            if split in summarize.DOMAINS:
                with np.load(data / f"{split}_quad.npz", allow_pickle=False) as quads:
                    for key, scale in [("add", r), ("mul", 10 * np.log(r))]:
                        q = quads[key]
                        self.assertEqual(q.shape, (2048, 4))
                        self.assertTrue(np.all(np.diff(np.sort(q, axis=1), axis=1) > 0))
                        i, j, k, target = q.T
                        error = scale[k] + scale[j] - scale[i] - scale[target]
                        self.assertLessEqual(np.abs(error).max(), .0100001)

    def test_mixed_shape_inputs(self):
        with TemporaryDirectory() as tmp:
            prepared = run_extended.prepare_inputs(Path(tmp))
            self.assertEqual(len(list(prepared.glob("*.npy"))), 13)

    def test_history_and_decisions(self):
        stages = ["B1", *[f"B1.{i}" for i in range(1, 10)], "B1.9b"]
        for name in stages:
            self.assertTrue((ROOT / "docs" / "stages" / name / "report.md").is_file())
        saved = json.loads((summarize.STUDY / "results" / "verdicts.json").read_bytes())
        self.assertEqual(saved["verdict"], {"H1": "FAIL", "H2": "PARTIAL", "H3": "PARTIAL"})

    def test_weight_free_tree(self):
        forbidden = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".h5", ".pkl", ".joblib", ".bin"}
        for subdir in ("assets", "docs", "benchmark", "history"):
            files = (ROOT / subdir).rglob("*")
            self.assertEqual([p.name for p in files if p.suffix.lower() in forbidden], [])


if __name__ == "__main__":
    unittest.main()
