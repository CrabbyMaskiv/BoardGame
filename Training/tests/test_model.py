import copy
import math
from pathlib import Path
import random
import tempfile
import unittest

import torch
from torch import nn

from encoder import COURT_FRAME, Encoder, encode_observation_state, observation_options
from environment import GameEnvironment
from model import QNetwork, create_model, load_model, save_model
from policy import NeuralPolicy, candidate_actions
from tests.paths import FIXTURES, TEST_OUTPUT
from train import choose_action as random_action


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
        self.assertEqual(sum(p.numel() for p in model.parameters()), 575489)
        state = torch.zeros(3, 2014)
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

    def test_v2_buff_checkpoint_and_warm_start(self):
        from model import checkpoint_metadata, upgrade_buff_weights
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            for arch in ('mlp', 'shared', 'roles', 'attention'):
                model = create_model(architecture=arch, uses_basket_relative=True)
                meta = checkpoint_metadata(self.encoder, model)
                meta.update(encoding_version=2, state_dim=model.STATE_DIM+770,
                            vocabulary_sha256=self.encoder.legacy_fingerprint)
                model.enable_legacy_buffs()
                path = Path(tmp)/arch
                torch.save(dict(metadata=meta, state_dict=model.state_dict()), path)
                loaded = load_model(path, self.encoder)
                state = torch.zeros(2, model.STATE_DIM)
                state[:, 304:314] = 1
                buffs = state[:, 1434:2014].view(2, 10, 29, 2)
                buffs[:, :, 24] = torch.tensor([1., 3.])
                buffs[:, :, [14, 27, 28, 23]] = 1
                action = torch.zeros(2, model.ACTION_DIM)
                expected = loaded(state, action).detach()
                upgrade_buff_weights(loaded)
                self.assertFalse(loaded.legacy_buffs)
                torch.testing.assert_close(loaded(state, action), expected)
                save_model(path.with_suffix('.pt'), loaded, self.encoder)
                restored = load_model(path.with_suffix('.pt'), self.encoder)
                torch.testing.assert_close(restored(state, action), expected)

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

    def test_product_move_budgets_include_defaults_and_cover_distinct_cells(self):
        obs = copy.deepcopy(self.obs)
        active = next(d for d in obs['feasible'] if d['side'] == obs['decision_side'])
        move = next(t for t in active['actions'] if t['action_id'] == 'move'
                    and any(p['name'] == 'angle' for p in t['parameters']))
        active['actions'] = [move]
        for accelerated, budget, distances in [(False, 80, 5), (True, 12, 6)]:
            if accelerated:
                move['parameters'] = [p for p in move['parameters'] if p['name'] != 'angle']
                next(p for p in move['parameters'] if p['name'] == 'r')['optional'] = True
            candidates = candidate_actions(obs, random.Random(42), 'product')
            self.assertEqual(candidates, candidate_actions(obs, random.Random(42), 'product'))
            self.assertEqual(len(candidates), budget)
            self.assertEqual(sum('r' not in a['parameters'] for a in candidates), int(accelerated))
            self.encoder.encode_actions(obs['state'], obs['feasible'], candidates, uses_basket_relative=True)
            bins = {'dist': distances, 'r': 4, 'angle': 12}
            cells = []
            for a in candidates:
                cell = []
                for p in move['parameters']:
                    name = p['name']
                    if name in a['parameters']:
                        fraction = (a['parameters'][name] - p['min']) / (p['max'] - p['min'])
                        cell.append(int(fraction * bins[name]))
                cells.append(tuple(cell))
            self.assertEqual(len(set(cells)), budget)
            for j, p in enumerate(move['parameters']):
                self.assertEqual({row[j] for row in cells if j < len(row)}, set(range(bins[p['name']])))
            self.assertEqual(len(candidate_actions(obs, random.Random(42), 6)), 12 if accelerated else 6)

    def test_spin_candidates_land_within_five_feet_for_both_policies(self):
        rng = random.Random(34)
        for side, basket in enumerate((40.75, -40.75)):
            pos = {}
            spin = {'action_id': 'BoardGame.SpinMoveShotSkill', 'actor': {'side': side, 'index': 0},
                    'parameters': [{'kind': 'continuous', 'name': 'angle', 'optional': False}]}
            proceed = {'action_id': 'proceed', 'actor': None, 'parameters': []}
            obs = {'decision_side': side, 'feasible': [{'side': side, 'actions': [spin, proceed]}],
                   'state': {'teams': [{'side': side, 'players': [{'position': pos}]}]}}
            for distance in (0, 1, 8, 9.999, 10, 10.001, 45):
                pos.update(x=basket + (1 if side else -1) * distance, y=0)
                for actions in (candidate_actions(obs, rng, 100), candidate_actions(obs, rng, 'product'),
                                [random_action(obs, rng) for _ in range(100)]):
                    angles = [a['parameters']['angle'] for a in actions if a['action_id'] == spin['action_id']]
                    self.assertEqual(bool(angles), distance <= 10)
                    if distance == 10:
                        self.assertEqual(len(set(angles)), 1)
                    for angle in angles:
                        self.assertTrue(0 <= angle < math.tau)
                        self.assertLessEqual(math.hypot(pos['x'] + 5 * math.cos(angle) - basket,
                                                       pos['y'] + 5 * math.sin(angle)), 5 + 1e-10)

    def test_full_turn_sampling_for_candidates_and_random_opponent(self):
        template = next(t for t in self.obs['feasible'][self.obs['decision_side']]['actions']
                        if t['action_id'] == 'move' and any(p['name'] == 'angle' for p in t['parameters']))
        obs = copy.deepcopy(self.obs)
        obs['feasible'][obs['decision_side']]['actions'] = [template]

        rng = random.Random(1)
        for draw in (0., .01, .5, .99, math.nextafter(1., 0.)):
            rng.random = lambda: draw
            candidate, = candidate_actions(obs, rng, continuous_samples=1)
            # Skip the random policy's proceed branch, then use the same three move draws.
            rng.random = iter([.5, draw, draw, draw]).__next__
            self.assertEqual(random_action(obs, rng), candidate)
            params = candidate['parameters']
            self.assertEqual(params['angle'], math.tau * draw)
            self.assertLess(params['angle'], math.tau)
            for spec in template['parameters']:
                if spec['name'] in ('dist', 'r'):
                    fraction = (params[spec['name']] - spec['min']) / (spec['max'] - spec['min'])
                    self.assertAlmostEqual(fraction, .1 + .8 * draw)
            self.encoder.encode_action(obs['state'], obs['feasible'], candidate, uses_basket_relative=True)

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

    def test_legacy_court_frame_reuses_weights_and_checks_explicit_frame(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory) / 'model.pt'
            model = create_model(5, architecture='roles', uses_basket_relative=True)
            save_model(path, model, self.encoder)
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved['metadata'].pop('court_frame'), COURT_FRAME)
            torch.save(saved, path)
            restored = load_model(path, self.encoder)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))
            saved['metadata']['court_frame'] = 'unknown'
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                load_model(path, self.encoder)

    def test_phase_budget_warm_start_preserves_existing_scores(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory) / 'timed.pt'
            model = create_model(5, uses_match_clock=True)
            save_model(path, model, self.encoder)
            restored = load_model(path, self.encoder, add_phase_budget=True)
            self.assertTrue(restored.uses_phase_budget)
            rng = torch.Generator().manual_seed(5)
            states = torch.randn(3, 2017, generator=rng)
            actions = torch.randn(3, 104, generator=rng)
            expanded = torch.cat((states, torch.tensor([[0.], [.5], [1.]])), dim=1)
            torch.testing.assert_close(restored(expanded, actions), model(states, actions))
            path = Path(directory) / 'timed_budget.pt'
            save_model(path, restored, self.encoder)
            self.assertTrue(load_model(path, self.encoder).uses_phase_budget)

    def test_shot_clock_urgency_preserves_checkpoint_and_action_alignment(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory) / 'original.pt'
            original = create_model(5, uses_match_clock=True, uses_phase_budget=True)
            save_model(path, original, self.encoder)
            upgraded = load_model(path, self.encoder, add_shot_clock_urgency=True)
            self.assertEqual(upgraded.STATE_DIM, original.STATE_DIM + 1)
            split = original.STATE_DIM
            weights = upgraded.layers[0].weight
            self.assertTrue(torch.equal(weights[:, :split], original.layers[0].weight[:, :split]))
            self.assertTrue(torch.equal(weights[:, split+1:], original.layers[0].weight[:, split:]))
            self.assertEqual(weights[:, split].count_nonzero(), 0)
            self.obs.update(match_clock={'elapsed_seconds': 20, 'limit_seconds': 300, 'steps_remaining': 5800},
                            phase_actions_remaining=3)
            for seconds in (24, 16, 2, 1, 0):
                self.obs['state']['shot_clock'] = seconds
                features = encode_observation_state(self.obs, self.encoder, **observation_options(upgraded))
                self.assertAlmostEqual(features[3], seconds / 24)
                self.assertAlmostEqual(features[-1], 1 / (seconds + 1))
                old = NeuralPolicy(original, encoder=self.encoder).choose_action(self.obs, random.Random(5))
                new = NeuralPolicy(upgraded, encoder=self.encoder).choose_action(self.obs, random.Random(5))
                self.assertEqual(old[0], new[0])
                self.assertAlmostEqual(old[1]['q_score'], new[1]['q_score'], places=6)
            with torch.no_grad():
                weights[:, split].fill_(.25)
            saved = Path(directory) / 'upgraded.pt'
            save_model(saved, upgraded, self.encoder)
            for flag in (False, True):
                loaded = load_model(saved, self.encoder, add_shot_clock_urgency=flag)
                self.assertTrue(loaded.uses_shot_clock_urgency)
                self.assertTrue(torch.equal(loaded.layers[0].weight, weights))

    def test_basket_relative_upgrade_preserves_state_and_action_weights(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory)/'old.pt'
            original = create_model(8, uses_match_clock=True, uses_phase_budget=True, uses_shot_clock_urgency=True)
            save_model(path, original, self.encoder)
            model = load_model(path, self.encoder, add_basket_relative=True)
            self.assertEqual((model.STATE_DIM, model.ACTION_DIM), (2029, 106))
            weights = model.layers[0].weight
            old = torch.cat((weights[:, :2019], weights[:, 2029:-2]), dim=1)
            self.assertTrue(torch.equal(old, original.layers[0].weight))
            self.assertEqual(weights[:, 2019:2029].count_nonzero(), 0)
            self.assertEqual(weights[:, -2:].count_nonzero(), 0)
            self.obs.update(match_clock={'elapsed_seconds': 20, 'limit_seconds': 300, 'steps_remaining': 5800},
                            phase_actions_remaining=3)
            a, x = NeuralPolicy(original, encoder=self.encoder).choose_action(self.obs, random.Random(7))
            b, y = NeuralPolicy(model, encoder=self.encoder).choose_action(self.obs, random.Random(7))
            self.assertEqual(a, b)
            self.assertAlmostEqual(x['q_score'], y['q_score'], places=6)
            with torch.no_grad():
                weights[:, -2:].fill_(.5)
            saved = Path(directory)/'new.pt'
            save_model(saved, model, self.encoder)
            for flag in (False, True):
                loaded = load_model(saved, self.encoder, add_basket_relative=flag)
                self.assertTrue(loaded.uses_basket_relative)
                self.assertTrue(torch.equal(loaded.layers[0].weight, weights))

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
