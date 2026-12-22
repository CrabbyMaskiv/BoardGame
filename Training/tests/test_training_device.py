import unittest
from unittest.mock import patch

import torch

from training_device import select_device


class DeviceTests(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=False)
    def test_fallback_and_required_cuda(self, available):
        self.assertEqual(select_device().type, "cpu")
        with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
            select_device("cuda")

    @patch("torch.cuda.is_available", return_value=True)
    def test_auto_cuda_and_cpu_override(self, available):
        self.assertEqual(select_device("cpu").type, "cpu")
        available.assert_not_called()
        self.assertEqual(select_device().type, "cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires a CUDA runtime")
    def test_cuda_update(self):
        from learning import DoubleDQN
        from model import create_model
        model = create_model(0).to(select_device())
        learner = DoubleDQN(model)
        self.assertTrue(next(learner.target.parameters()).is_cuda)
        states = torch.zeros(2, model.STATE_DIM, device="cuda")
        actions = torch.zeros(2, model.ACTION_DIM, device="cuda")
        model(states, actions).sum().backward()
        learner.optimizer.step()

    def test_batched_action_indices(self):
        from learning import _group_argmax
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            for lengths in ([1], [3, 1, 5], [1, 57, 2, 1] * 32):
                # Small integer scores force ties, including ties with padding.
                scores = torch.randint(-5, 0, (sum(lengths),), generator=torch.Generator().manual_seed(11)).float()
                local = [int(group.argmax()) for group in scores.split(lengths)]
                absolute = [i + sum(lengths[:j]) for j, i in enumerate(local)]
                self.assertEqual(_group_argmax(scores.to(device), lengths).tolist(), local)
                self.assertEqual(_group_argmax(scores.to(device), lengths, absolute=True).tolist(), absolute)
