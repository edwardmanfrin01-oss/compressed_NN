"""Behavioral checks for the scratch-trained CIFAR ResNet20."""
import io
import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml_setup.models import CustomResNet20, _CifarResidualBlock


class ResNet20Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_depth_shapes_and_parameter_budget(self):
        model = CustomResNet20().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 269434)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in model.modules()), 19)
        shapes = []
        handles = [stage.register_forward_hook(lambda m, x, y: shapes.append(tuple(y.shape)))
                   for stage in (model.layer1, model.layer2, model.layer3)]
        with torch.inference_mode():
            logits = model(torch.randn(1, 1, 224, 224))
        for handle in handles:
            handle.remove()
        self.assertEqual(tuple(logits.shape), (1, 10))
        self.assertEqual(shapes, [(1, 16, 224, 224), (1, 32, 112, 112), (1, 64, 56, 56)])
        self.assertFalse(any(isinstance(m, nn.Softmax) for m in model.modules()))

    def test_shortcut_alignment_for_odd_sizes(self):
        block = _CifarResidualBlock(16, 32, 2).eval()
        # With a zero residual, the output must be exactly the option-A shortcut.
        nn.init.zeros_(block.conv1.weight)
        nn.init.zeros_(block.conv2.weight)
        x = torch.rand(2, 16, 7, 9)
        sampled = x[:, :, ::2, ::2]
        expected = torch.cat((torch.zeros(2, 8, 4, 5), sampled, torch.zeros(2, 8, 4, 5)), 1)
        torch.testing.assert_close(block(x), expected)

    def test_learning_batchnorm_and_checkpoint_roundtrip(self):
        torch.manual_seed(42)
        model = CustomResNet20().train()
        x = torch.randn(2, 1, 32, 32)
        before = model.conv1.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = nn.CrossEntropyLoss()(model(x), torch.tensor([1, 2]))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.conv1.weight))
        self.assertEqual(model.bn1.num_batches_tracked.item(), 1)
        model.eval()
        with torch.inference_mode():
            expected = model(x)
        self.assertEqual(model.bn1.num_batches_tracked.item(), 1)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = CustomResNet20().eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
        with torch.inference_mode():
            torch.testing.assert_close(restored(x), expected)


if __name__ == '__main__':
    unittest.main()
