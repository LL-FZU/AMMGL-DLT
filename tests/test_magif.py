"""The two entity encoders must follow manuscript Eq. (3)."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from config import Config
from models.magif import MAGIF
from predict import load_model
from train_gcn import GCNTrainer


class FusionTests(unittest.TestCase):
    def test_fusion_input_preserves_order_and_weighting(self):
        layer = MAGIF(2, 2, hidden_dim=2, out_dim=3, use_batch_norm=False).eval()
        with torch.no_grad():
            for proj in (layer.proj1, layer.proj2):
                proj.weight.copy_(torch.eye(2))
                proj.bias.zero_()
            for gate in (layer.gate1, layer.gate2):
                gate.weight.zero_()
                gate.bias.zero_()
            layer.gate1.bias.fill_(torch.log(torch.tensor(3.)))
        seen = []
        layer.fusion_mlp.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
        output = layer(torch.tensor([[4., 8.]]), torch.tensor([[8., 32.]]))
        self.assertEqual(output.shape, (1, 3))
        torch.testing.assert_close(seen[0], torch.tensor([[3., 6., 2., 8., 6., 48., 1., 2.]]))

    def test_uniform_both_sides(self):
        trainer = GCNTrainer(Config(), model_type="uniform", verbose=False)
        graph = trainer.builder.build_fold_graphs(trainer.assoc)
        model, _, forward = trainer.make_model(graph)
        for branch in (model.dual_magif.lnc_magif, model.dual_magif.drug_magif):
            self.assertEqual(branch.fusion_mlp[0].in_features, 512)
            for gate in (branch.gate1, branch.gate2):
                for param in gate.parameters():
                    self.assertFalse(param.requires_grad)
                    self.assertEqual(torch.count_nonzero(param).item(), 0)
        i, j = [torch.tensor(x[:4]) for x in graph["train_edges"]]
        forward(i, j).sum().backward()
        self.assertIsNotNone(model.dual_magif.drug_magif.proj1.weight.grad)

    def test_two_term_checkpoint_preserves_old_affine_map(self):
        trainer = GCNTrainer(Config(), verbose=False)
        model, params, _ = trainer.make_model(trainer.builder.build_fold_graphs(trainer.assoc))
        state = model.state_dict()
        for name in ("lnc_magif", "drug_magif"):
            key = f"dual_magif.{name}.fusion_mlp.0.weight"
            state[key] = state[key][:, 256:].clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            torch.save(dict(protocol=2, model_cfg=params, model_state=state, best_t=.5), path)
            restored, _, _ = load_model(path, torch.device("cpu"))
        for name in ("lnc_magif", "drug_magif"):
            layer = getattr(restored.dual_magif, name).fusion_mlp[0]
            x = torch.randn(4, 512)
            old = torch.nn.functional.linear(x[:, 256:], state[f"dual_magif.{name}.fusion_mlp.0.weight"], layer.bias)
            torch.testing.assert_close(layer(x), old)
