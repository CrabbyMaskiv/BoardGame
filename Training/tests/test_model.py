import copy
from pathlib import Path
import random
import tempfile
import unittest

import torch
from torch import nn

from encoder import Encoder
from environment import GameEnvironment
from model import QNetwork, create_model, load_model, save_model
from policy import NeuralPolicy, candidate_actions
from tests.paths import FIXTURES, TEST_OUTPUT


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.encoder = Encoder()
        state, feasible = self.encoder.load(FIXTURES / 'side_b')
        self.obs = {'state': state, 'feasible': feasible, 'decision_side': state['current_turn_side']}

    def test_size_batch_scores_and_action_dependence(self):
        model = create_model(12)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 772609)
        state = torch.zeros(3, 2784)
        actions = torch.zeros(3, 104)
        actions[1, 0] = 1
        actions[2, 1] = 1
        scores = model(state, actions)
        self.assertEqual(tuple(scores.shape), (3,))
        self.assertTrue(torch.isfinite(scores).all())
        self.assertGreater(torch.unique(scores).numel(), 1)
        with self.assertRaises(ValueError):
            model(state[:1], actions)
        with self.assertRaises(ValueError):
            model(state[:, :-1], actions)

    def test_seed_does_not_change_global_rng(self):
        before = torch.random.get_rng_state().clone()
        a, b = create_model(3), create_model(3)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters())))
        c = create_model(4)
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(a.parameters(), c.parameters())))

    def test_candidates_are_valid_reproducible_and_cover_discrete_choices(self):
        candidates = candidate_actions(self.obs, random.Random(5))
        self.assertEqual(candidates, candidate_actions(self.obs, random.Random(5)))
        for action in candidates:
            self.encoder.encode_action(self.obs['state'], self.obs['feasible'], action)
        self.assertEqual(sum(a['action_id'] == 'proceed' for a in candidates), 1)
        active = next(d for d in self.obs['feasible'] if d['side'] == self.obs['decision_side'])
        for template in active['actions']:
            matching = [a for a in candidates if a['action_id'] == template['action_id'] and a['actor'] == template['actor']]
            self.assertTrue(matching)
            for spec in template['parameters']:
                options = spec.get('targets', spec.get('values', [False, True] if spec['kind'] == 'boolean' else []))
                for option in options:
                    self.assertTrue(any(a['parameters'].get(spec['name']) == option for a in matching))

    def test_policy_uses_network_scores_without_updating_weights(self):
        proceed_index = self.encoder.action_ids.index('proceed')

        class ControlledScorer(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.0))

            def forward(self, state, action):
                return action[:, proceed_index] * self.weight

        scorer = ControlledScorer()
        policy = NeuralPolicy(scorer, encoder=self.encoder)
        chosen, info = policy.choose_action(self.obs, random.Random(1))
        self.assertEqual(chosen['action_id'], 'proceed')
        self.assertEqual(info['q_score'], 1)
        self.assertIsNone(scorer.weight.grad)
        # A different scorer must change selection even with the same candidate RNG.
        with torch.no_grad():
            scorer.weight.fill_(-1)
        chosen, _ = policy.choose_action(self.obs, random.Random(1))
        self.assertNotEqual(chosen['action_id'], 'proceed')
        model = create_model(0)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        policy = NeuralPolicy(model, encoder=self.encoder)
        for seed in range(3):
            policy.choose_action(self.obs, random.Random(seed))
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))

    def test_checkpoint_round_trip_and_version_rejection(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory) / 'model.pt'
            model = create_model(5)
            save_model(path, model, self.encoder)
            restored = load_model(path, self.encoder)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters())))
            with self.assertRaises(FileExistsError):
                save_model(path, model, self.encoder)
            incompatible = copy.copy(self.encoder)
            incompatible.fingerprint = 'changed'
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                load_model(path, incompatible)

    def test_phase_budget_warm_start_preserves_existing_scores(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory) / 'timed.pt'
            model = create_model(5, uses_match_clock=True)
            save_model(path, model, self.encoder)
            restored = load_model(path, self.encoder, add_phase_budget=True)
            self.assertTrue(restored.uses_phase_budget)
            rng = torch.Generator().manual_seed(5)
            states = torch.randn(3, 2787, generator=rng)
            actions = torch.randn(3, 104, generator=rng)
            expanded = torch.cat((states, torch.tensor([[0.], [.5], [1.]])), dim=1)
            torch.testing.assert_close(restored(expanded, actions), model(states, actions))
            path = Path(directory) / 'timed_budget.pt'
            save_model(path, restored, self.encoder)
            self.assertTrue(load_model(path, self.encoder).uses_phase_budget)

    def test_neural_policy_runs_real_episode(self):
        policy = NeuralPolicy(create_model(2))
        before = {k: v.clone() for k, v in policy.model.state_dict().items()}
        with GameEnvironment() as env:
            obs, _ = env.reset(seed=123, config={'rosters': [[None, None], [None, None]], 'max_steps': 12})
            rng = random.Random(123)
            for _ in range(12):
                action, decision = policy.choose_action(obs, rng)
                self.assertGreater(decision['candidate_count'], 0)
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
            self.assertTrue(terminated or truncated)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in policy.model.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
