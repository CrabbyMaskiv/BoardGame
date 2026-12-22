"""Regression tests for both setup value functions, legal search and the live Kernel handshake."""
from pathlib import Path
import random
import tempfile
import unittest

import torch

from environment import GameEnvironment, KernelError
from formation import (MATCHUPS, SPOTS, SetupValue, clear, defend, load_head, optimize,
                       place_defense, refine, responses, starting_attacks)
from setup_train import main, settings
from tests.paths import TEST_OUTPUT


class FormationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(222)
        self.d = SetupValue('defense').requires_grad_(False)
        self.o = SetupValue('offense').requires_grad_(False)
        self.ctx = (torch.rand(1, 10, self.d.player[0].in_features, generator=self.rng),
                    torch.rand(1, 6, generator=self.rng))
        self.a = starting_attacks(self.rng)

    def test_enumeration_and_legality(self):
        self.assertEqual(len(torch.unique(MATCHUPS, dim=0)), 3125)
        indices = torch.arange(3125)[None]
        defenders = place_defense(self.a[:1], indices)[0]
        self.assertTrue(clear(torch.cat((self.a[:1].expand(3125, -1, -1), defenders), 1)).all())
        self.assertEqual(MATCHUPS[0].tolist(), [0]*5)
        self.assertTrue((defenders[..., 0] > 0).all())
        self.assertTrue((defenders[..., 0] <= 46).all())
        self.assertTrue((defenders[..., 1].abs() <= 25).all())

    def test_descent_and_ascent_keep_best_legal_value(self):
        h = torch.arange(5)
        d, m, q = responses(self.d, self.ctx, self.a, h, steps=0)
        refined, assignments, scores = responses(self.d, self.ctx, self.a, h, steps=3)
        torch.testing.assert_close(m, assignments)
        self.assertTrue((scores <= q + 1e-6).all())
        self.assertTrue((scores < q).any())
        self.assertTrue(clear(torch.cat((self.a.repeat_interleave(16, 0), refined.flatten(0, 1)), 1)).all())
        objective = lambda a: self.o(*self.ctx, a, h)
        new, v = refine(objective, self.a, 4, maximize=True, handler=h)
        self.assertTrue((v >= objective(self.a)).all())
        self.assertTrue((v > objective(self.a)).any())
        self.assertTrue(clear(new).all())
        self.assertTrue((new[h,h,0] == 0).all())

    def test_mask_and_permutation(self):
        attack = self.a[:1]
        h = torch.tensor([0])
        d = place_defense(attack, torch.tensor([[48]]))[:,0]
        m = MATCHUPS[48:49]
        players, glob = self.ctx
        perm = torch.tensor([2, 3, 4, 1, 0])
        inv = perm.argsort()
        shuffled = torch.cat((players[:,:5][:,perm], players[:,5:].flip(1)), 1)
        torch.testing.assert_close(self.d(*self.ctx, attack, h, d, m),
            self.d(shuffled, glob, attack[:,perm], inv[h], d.flip(1), inv[m.flip(1)]))
        torch.testing.assert_close(self.o(*self.ctx, attack, h),
                                   self.o(*self.ctx, attack, h, d.flip(1), m))

    def test_batched_matches_single_context(self):
        x = tuple(torch.cat((t, t*.5)) for t in self.ctx)
        _, _, batch = responses(self.d, x, self.a[:2], torch.arange(2), steps=1)
        for i in range(2):
            _, _, single = responses(self.d, tuple(t[i:i+1] for t in x), self.a[i:i+1], torch.tensor([i]), steps=1)
            torch.testing.assert_close(batch[i], single[0], atol=1e-5, rtol=1e-5)

    def test_frozen_search_and_kernel_roundtrip(self):
        for o, rounds in [(None, 1), (self.o, 0), (self.o, 1)]:
            plan, _ = optimize(self.d, self.ctx, self.a, offense=o, rounds=rounds)
            with GameEnvironment(setup_policy=lambda _: plan) as env:
                obs = env.sample_setup(seed=403, config=settings(403))
                second = env.sample_setup(seed=403, config=settings(403))
                self.assertNotEqual(obs['state']['snapshot_id'], second['state']['snapshot_id'])
                self.assertEqual(obs['state']['teams'], second['state']['teams'])
                side = obs['decision_side']
                teams = obs['state']['teams']
                self.assertTrue(teams[side]['players'][plan['handler']]['has_ball'])
                self.assertEqual([p['matchup_target']['index'] for p in teams[1-side]['players']], plan['matchups'])
                self.assertGreater(len(obs['feasible'][side]['actions']), 1)
            self.assertTrue(all(p.grad is None for p in self.d.parameters()))

    def test_callback_on_turnover_and_transition(self):
        plan = defend(self.d, self.ctx, SPOTS, 0)
        plan['matchups'] = [0, 0, 2, 3, 4]
        for mode in ['fast', 'normal']:
            calls = []
            def choose(request):
                calls.append(request)
                return plan
            with GameEnvironment(setup_policy=choose) as env:
                obs, info = env.reset(seed=4, config=dict(settings(4), offense_mode=mode))
                self.assertEqual(info['step_id'], 0)
                for _ in range(32):
                    obs, _, _, _, info = env.step(dict(action_id='proceed', actor=None, parameters={}))
                self.assertEqual(info['step_id'], 32)
                self.assertEqual(len(calls), 1 if mode == 'fast' else 2)
                if mode == 'normal':
                    self.assertEqual(calls[-1]['elapsed'], 16)
                    self.assertEqual(calls[-1]['steps_left'], 5968)
                    self.assertEqual(obs['phase_actions_remaining'], 6)
                    self.assertEqual(calls[-1]['roster']['side'], obs['decision_side'])
                    for i, player in enumerate(obs['state']['teams'][obs['decision_side']]['players']):
                        sign = 1 if obs['decision_side'] == 0 else -1
                        self.assertAlmostEqual(player['position']['x'], sign*plan['offense'][i][0], places=4)

    def test_illegal_formation_rejected(self):
        plan = defend(self.d, self.ctx, SPOTS, 0)
        plan['defense'][0] = plan['offense'][1]
        with GameEnvironment(setup_policy=lambda _: plan) as env:
            with self.assertRaisesRegex(KernelError, 'Overlapping'):
                env.reset(seed=123, config=settings(123))

    def test_seeded_q_candidates_match_after_switching_baskets(self):
        from encoder import Encoder
        from learning import encode_candidates
        from model import candidate_scores, create_model
        from formation import wire

        # These jump-ball draws give the same players possession at opposite ends.
        config = settings(152001)
        reverse = dict(config, rosters=config['rosters'][::-1])
        index = torch.tensor([[0]])
        plan = wire(SPOTS, 0, place_defense(SPOTS[None], index)[0, 0], MATCHUPS[0])
        with GameEnvironment(setup_policy=lambda _: plan) as env:
            right = env.sample_setup(seed=152001, config=config)
            left = env.sample_setup(seed=152004, config=reverse)
        self.assertEqual((right['decision_side'], left['decision_side']), (0, 1))
        encoder = Encoder()
        model = create_model(5, architecture='roles', uses_basket_relative=True).eval()
        def score(obs):
            x, actions, u = encode_candidates(obs, encoder, random.Random(42), 4, uses_basket_relative=True)
            x, u = torch.from_numpy(x)[None], torch.from_numpy(u)
            q = candidate_scores(model, x, u, [len(actions)])
            return actions, x, u, q

        a, x, u, q = score(right)
        b, y, v, p = score(left)
        self.assertEqual([c['action_id'] for c in a], [c['action_id'] for c in b])
        self.assertTrue(any('angle' in c['parameters'] for c in a))
        torch.testing.assert_close(x, y, atol=1e-6, rtol=0)
        torch.testing.assert_close(u, v, atol=1e-6, rtol=0)
        torch.testing.assert_close(q, p, atol=1e-6, rtol=0)

    def test_intrinsic_features_align_with_q(self):
        from formation import IntrinsicPlayer
        from encoder import PLAYER_FEATURES
        from model import create_model
        q = create_model(architecture='attention')
        intrinsic = IntrinsicPlayer.from_gameplay(q.player)
        self.assertFalse(any(p.requires_grad for p in intrinsic.parameters()))
        raw = torch.zeros(1, 136)
        raw[0,:10] = torch.tensor([.1,.2,.3,.4,.5,.6,.4,.8,.2,1.])
        raw[0,-3:] = torch.tensor([2., .5, .8])
        full = torch.zeros(1, 181)
        full[0,19:25] = raw[0,:6]
        full[0,6:9] = torch.tensor([.2,.4,.5])
        full[0,18] = .2
        full[0,len(PLAYER_FEATURES)] = 1
        full[0,-7] = raw[0,-3]
        torch.testing.assert_close(intrinsic(raw), q.player(full))

    def test_both_heads_train_and_reload(self):
        for architecture in ('roles', 'attention'):
            with self.subTest(architecture=architecture):
                self.check_heads(architecture)

    def check_heads(self, architecture):
        from unittest.mock import patch
        from encoder import Encoder
        from model import create_model, save_model
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as folder:
            root = Path(folder)
            q = root/'q.pt'
            teacher = create_model(architecture=architecture, uses_match_clock=True)
            save_model(q, teacher, Encoder())
            for mode, params in [('defense', ['--q', str(q)]), ('offense', ['--defense', str(root/'defense')])]:
                with patch('sys.argv', ['setup_train.py', mode, '--openings', '3', '--variants', '2',
                                        '--epochs', '2', '--out', str(root/mode), *params]):
                    main()
                model = load_head(root/mode/'best.pt', mode)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                if architecture == 'attention':
                    from formation import IntrinsicPlayer
                    expected = IntrinsicPlayer.from_gameplay(teacher.player)
                    for k, v in expected.state_dict().items():
                        self.assertTrue(torch.equal(model.intrinsic.state_dict()[k], v))
                    self.assertGreater(model.adapter.weight.count_nonzero(), 0)
                else:
                    self.assertIsNone(model.intrinsic)
                with self.assertRaises(ValueError):
                    load_head(root/mode/'best.pt', 'offense' if mode == 'defense' else 'defense')
