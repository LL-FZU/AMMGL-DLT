import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import train_gcn
from config import Config
from data import GraphBuilder, NegativeSampler
from models import GCN
from paired_comparison import compare, SCORES
from sensitivity_analysis import vary

torch.set_num_threads(1)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config()
        cls.assoc = pd.read_csv(cls.cfg.data.association_matrix_path, index_col=0).to_numpy()
        cls.builder = GraphBuilder(verbose=False)

    def test_disjoint_sets_and_exact_test_coverage(self):
        all_tests = set()
        union = None
        for fold in range(5):
            graph = self.builder.build_fold_graphs(self.assoc, fold)
            sets = {}
            for name, (i, j, y) in graph["pairs"].items():
                sets[name] = set(zip(i, j))
                expected = {"train": 612, "val": 204, "test": 204}[name]
                self.assertEqual(len(sets[name]), expected * 2)
                self.assertEqual(y.sum(), expected)
                np.testing.assert_array_equal(self.assoc[i, j], y)
            combined = set.union(*sets.values())
            self.assertEqual(len(combined), 2040)
            if union is None:
                union = combined
            self.assertEqual(combined, union)
            self.assertTrue(all_tests.isdisjoint(sets["test"]))
            all_tests.update(sets["test"])
            matrix = np.zeros_like(self.assoc, dtype=np.float32)
            i, j, y = graph["pairs"]["train"]
            matrix[i, j] = y
            np.testing.assert_array_equal(matrix, graph["train_association_matrix"])
            np.testing.assert_array_equal(matrix, graph["bipartite_graph"]["lnc_to_drug"])
            np.testing.assert_allclose(self.builder.gip_builder.build_lnc_graph(matrix), graph["lnc_graph"])
            np.testing.assert_allclose(self.builder.gip_builder.build_drug_graph(matrix), graph["drug_graph"])
        self.assertEqual(all_tests, union)

    def test_seed_controls_both_classes(self):
        def pairs(seed):
            g = self.builder.build_fold_graphs(self.assoc, random_state=seed)
            i, j, y = g["pairs"]["test"]
            return [set(zip(i[y == label], j[y == label])) for label in (0, 1)]
        self.assertEqual(pairs(42), pairs(42))
        for a, b in zip(pairs(42), pairs(123)):
            self.assertNotEqual(a, b)

    def test_insufficient_unknowns(self):
        with self.assertRaises(ValueError):
            NegativeSampler().sample_negative_edges(np.where(np.ones((2, 2))), 2, 2)

    def test_depth_counts_propagations(self):
        for depth in range(1, 5):
            model = GCN(3, 4, 5, num_layers=depth)
            calls = []
            for layer in model.layers:
                layer.register_forward_hook(lambda *args: calls.append(1))
            self.assertEqual(model(torch.ones(6, 3), torch.eye(6)).shape, (6, 5))
            self.assertEqual(len(calls), depth)

    def test_threshold_includes_endpoints(self):
        y = np.array([1, 0])
        self.assertEqual(train_gcn.threshold_for_f1(y, np.array([.96, .945])), .95)
        self.assertEqual(train_gcn.threshold_for_f1(y, np.array([.96, .02])), .05)

    def test_fold_diagnostics_skip_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = vary(self.cfg, "hidden_dim", 16)
            cfg.output_dir = tmp
            cfg.training.epochs = 2
            cfg.training.batch_size = 1224
            model = train_gcn.GCNTrainer(cfg, verbose=False)
            with patch("train_gcn.predict_scores", wraps=train_gcn.predict_scores) as scores:
                row = model.train_fold(0, validation_only=True)
            self.assertEqual(scores.call_count, 2)
            self.assertNotIn("auc", row)
            splits = pd.read_csv(Path(tmp) / "fold0_splits.csv")
            self.assertEqual(set(splits.split), {"train", "val"})
            self.assertFalse(list(Path(tmp).glob("*.pt")))
            self.assertFalse(list(Path(tmp).glob("*test*")))
            self.assertEqual(self.cfg.model.hidden_dim, 128)

    def test_integration_validation_and_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = vary(self.cfg, "hidden_dim", 16)
            cfg.output_dir = tmp
            cfg.training.epochs = 2
            cfg.training.batch_size = 1224
            trainer = train_gcn.GCNTrainer(cfg, verbose=False)
            with patch("train_gcn.predict_scores", wraps=train_gcn.predict_scores) as scores:
                row = trainer.train_fold(0)
            self.assertEqual(scores.call_count, 3)
            path = Path(tmp)
            hist = pd.read_csv(path / "fold0_history.csv")
            self.assertEqual(row["best_epoch"], hist.val_aupr.idxmax() + 1)
            pred = pd.read_csv(path / "fold0_test_predictions.csv")
            split = pd.read_csv(path / "fold0_splits.csv")
            idx = ["lnc_idx", "drug_idx"]
            np.testing.assert_array_equal(pred[idx], split[split.split == "test"][idx])
            self.assertAlmostEqual(train_gcn.ranking(pred.y_true, pred.y_score)["auc"], row["auc"])
            self.assertEqual(sum(v for k, v in row.items() if k.startswith("positive_seen")), 204)

    def test_mismatched_pairs_rejected(self):
        idx = pd.MultiIndex.from_product([[42, 123], range(5)], names=["split_seed", "fold"])
        df = pd.DataFrame(0.5, index=idx, columns=SCORES)
        df["split_sha256"] = "fixture"
        other = df.copy()
        other.loc[(42, 1), "split_sha256"] = "different"
        with self.assertRaises(ValueError):
            compare(df, other)


if __name__ == "__main__":
    unittest.main()
