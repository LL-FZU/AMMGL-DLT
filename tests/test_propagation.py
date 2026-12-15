"""Regression checks for sparse GIP propagation and edge masking."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from config import Config
from degree_control import degree_features
from within_drug import evaluate, summarize
from data.propagation import context_inputs, supported_gip
from models.hetero_gat import BipartiteHeteroGAT
from train_gcn import GCNTrainer

torch.set_num_threads(1)


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.matrix = torch.tensor([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.],
                                    [0., 0., 0.], [0., 0., 0.]])

    def test_supported_gip(self):
        a = supported_gip(self.matrix)
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(a, a.T)
        self.assertGreater(a[0, 1].item(), 0)
        # Neither missing profiles nor disjoint observed profiles give support.
        torch.testing.assert_close(a[2:], torch.eye(5)[2:])
        w = torch.exp(torch.tensor(-1. / .8))
        torch.testing.assert_close(a[0, 1], w / (1. + w))
        torch.testing.assert_close(supported_gip(self.matrix, threshold=.99), torch.eye(5))
        torch.testing.assert_close(supported_gip(torch.zeros_like(self.matrix)), torch.eye(5))

    def test_mask_before_both_graphs(self):
        original = self.matrix.clone()
        idx = (torch.tensor([1, 3]), torch.tensor([0, 1]))
        a, b, edges = context_inputs(self.matrix, "full", 1., None, exclude=idx)
        torch.testing.assert_close(self.matrix, original)
        torch.testing.assert_close(a, torch.eye(5))
        torch.testing.assert_close(b, torch.eye(3))
        self.assertEqual(edges.T.tolist(), [[0, 0], [1, 1], [2, 2]])
        # Toggling queried labels cannot change any model input.
        original[idx] = 1 - original[idx]
        for actual, expected in zip(context_inputs(original, "full", 1., None, idx), (a, b, edges)):
            torch.testing.assert_close(actual, expected)

    def test_attention_normalizes_per_node_and_head(self):
        gat = BipartiteHeteroGAT(2, 2, stable_attention=True).eval()
        q = torch.tensor([[[500.], [-500.]], [[-500.], [500.]]])
        key = torch.ones_like(q)
        val = torch.tensor([[[1.], [2.]], [[3.], [4.]]])
        idx = torch.arange(2)
        got = gat._sparse_attn_aggregate(q, key, val, idx, idx, 2)
        torch.testing.assert_close(got, val)

    def test_empty_bipartite_context(self):
        gat = BipartiteHeteroGAT(4, 2, stable_attention=True).eval()
        a, b = torch.randn(3, 4), torch.randn(2, 4)
        x, y = gat(a, b, torch.empty((2, 0), dtype=torch.long))
        torch.testing.assert_close(x, gat.lnc_norm(a))
        torch.testing.assert_close(y, gat.drug_norm(b))

    def test_training_excludes_queries_evaluation_reuses_fold(self):
        trainer = GCNTrainer(Config(), verbose=False)
        graph = trainer.builder.build_fold_graphs(trainer.assoc)
        i, j = [torch.tensor(x[:10]) for x in graph["train_edges"]]
        original = torch.from_numpy(graph["train_association_matrix"]).clone()
        model, settings, forward = trainer.make_model(graph)
        self.assertTrue(settings["use_residual"])
        with patch.object(model, "forward", wraps=model.forward) as spy:
            model.train()
            forward(i, j)
            masked = spy.call_args.args[4:7]
            model.eval()
            forward(i, j)
            fixed = spy.call_args.args[4:7]
        for inputs, excluded in [(masked, (i, j)), (fixed, None)]:
            expected = context_inputs(original, "full", 1., None, excluded)
            for x, y in zip(inputs, expected):
                torch.testing.assert_close(x, y)
        self.assertEqual(masked[-1].size(1), 602)
        self.assertEqual(fixed[-1].size(1), 612)
        torch.testing.assert_close(original, torch.from_numpy(graph["train_association_matrix"]))

    def test_degree_control_excludes_query(self):
        pairs = pd.DataFrame({"lnc_idx": [0, 0, 1], "drug_idx": [0, 1, 1],
                              "label": [1, 1, 0]})
        got = degree_features(pairs, pairs)
        for i in range(len(pairs)):
            expected = degree_features(pairs.drop(i), pairs.iloc[[i]])
            self.assertEqual(got[i].tolist(), expected[0].tolist())

    def test_within_drug_ties_and_ineligible_groups(self):
        df = pd.DataFrame(dict(split_seed=[1]*5, fold=[0]*5, drug_idx=[0, 0, 0, 0, 1],
                               drug=list("aaaab"), lnc_train_degree=[0, 0, 0, 1, 0],
                               y_true=[1, 0, 0, 1, 1], y_score=[.4, .2, .4, .8, .7]))
        scores = summarize(evaluate(df)).set_index("scope")
        self.assertEqual(scores.loc["zero_degree", "conditional_auc"], .75)
        self.assertEqual(scores.loc["same_degree", "comparisons"], 2)
        self.assertEqual(scores.loc["all", "conditional_auc"], .875)

    def test_legacy_compatibility(self):
        cfg = Config()
        cfg.graph.propagation = "legacy"
        trainer = GCNTrainer(cfg, verbose=False)
        graph = trainer.builder.build_fold_graphs(trainer.assoc)
        model, settings, _ = trainer.make_model(graph)
        self.assertFalse(model.dual_gcn.lnc_gcn.residual)
        self.assertFalse(model.hetero_gat.stable_attention)
        self.assertNotIn("stable_attention", settings)


if __name__ == "__main__":
    unittest.main()
