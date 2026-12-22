import copy
import gzip
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from encoder import Encoder
from learn import main, training_arguments
from learning import (DoubleDQN, MultiStepReturns, ReplayBuffer, ScoringReplay, TerminalReplay,
                      Transition, td_targets, encode_candidates, exploration_index, sample_batch, choose_index, choose_indices)
from model import create_model, load_model
from rollout import Potentials, hybrid_reward, match_config, score_shaping
from tests.paths import FIXTURES, TEST_OUTPUT, TRAINING_ROOT


class LearningTests(unittest.TestCase):
    def test_training_arguments(self):
        flags = ['--output-dir', 'unused']
        _, plain = training_arguments(flags)
        self.assertFalse(plain.shot_clock_urgency)
        self.assertEqual(plain.steps, 12000)
        _, args = training_arguments(flags + ['--steps', '80', '--shot-clock-urgency', '--no-match-logs'])
        self.assertEqual(args.steps, 80)
        self.assertFalse(args.match_logs)
        self.assertTrue(args.shot_clock_urgency)
        self.assertFalse(args.basket_relative)
        self.assertFalse(args.fast_training)
        for value, expected in [('product', 'product'), ('6', 6)]:
            _, args = training_arguments(flags + ['--continuous-samples', value])
            self.assertEqual(args.continuous_samples, expected)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            training_arguments(flags + ['--continuous-samples', '0'])

    def test_5v5_manifest(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            output = Path(directory)/'run'
            with redirect_stdout(StringIO()):
                main(['--config', str(TRAINING_ROOT/'examples'/'race_to_11_5v5_config.json'),
                      '--architecture', 'roles', '--randomize-setup', '--hybrid-reward',
                      '--shot-clock-urgency', '--basket-relative', '--fast-training',
                      '--learning-rate', '5e-6', '--output-dir', str(output), '--steps', '1',
                      '--eval-games', '0', '--history-rate', '0'])
            manifest = json.loads((output/'manifest.json').read_text())
            args = manifest['arguments']
            self.assertEqual((args['td_mode'], args['n_step'], args['td_max_steps']), ('poisson', 14, 32))
            self.assertEqual(args['learning_rate'], 5e-6)
            self.assertEqual(args['history_rate'], 0)
            self.assertEqual(manifest['reward']['scheme'], 'hybrid')
            self.assertEqual(manifest['model']['state_dim'], 2029)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actor_first_exploration_balances_unequal_candidate_counts(self):
        first, second = (dict(side=0, index=i) for i in range(2))
        plans = [dict(action_id='proceed', actor=None, parameters={'defense_foci': [i]}) for i in range(4)]
        moves = [dict(action_id='move', actor=first, parameters={'angle': i / 80}) for i in range(80)]
        steal = dict(action_id='steal', actor=first, parameters={})
        shoot = dict(action_id='shoot', actor=second, parameters={})
        candidates = plans + moves + [steal, shoot]
        rng = random.Random(27)
        draws = [exploration_index(candidates, rng, 1) for _ in range(10000)]
        counts = np.bincount(draws, minlength=len(candidates))
        # Each actor gets half the 70% player branch. Only the first has two types.
        np.testing.assert_allclose([counts[:4].sum(), counts[4:-2].sum(), *counts[-2:]],
                                   [3000, 1750, 1750, 3500], atol=150)
        self.assertTrue((counts > 0).all())
        self.assertIsNone(exploration_index(candidates, rng, 0))
        self.assertEqual({exploration_index(plans, rng, 1) for _ in range(100)}, set(range(4)))

    def test_exploration_selects_target_before_parameters(self):
        rng = random.Random(35)
        for action_id, field in [('pass', 'j'), ('matchup', 'target'), ('BoardGame.GravitySkill', 'defender')]:
            # Deliberately give the second target more variants than the first.
            candidates = [dict(action_id=action_id, actor=dict(side=0, index=0),
                               parameters={field: dict(side=int(field != 'j'), index=target), 'angle': angle})
                          for target, angle in [(1, 0), (2, 0), (2, 1), (2, 2), (2, 3)]]
            draws = [exploration_index(candidates, rng, 1) for _ in range(4000)]
            np.testing.assert_allclose(np.bincount(draws), [2000, 500, 500, 500, 500], atol=120)

    def test_grouped_scores_and_exploration_preserve_slot_order(self):
        model = create_model(21, uses_basket_relative=True)
        rng = np.random.default_rng(123)
        groups = []
        lengths = [1, 8, 45, 16, 5]
        for n in lengths:
            candidates = [dict(action_id='proceed', actor=None, parameters={})] + [
                dict(action_id='move', actor=dict(side=0, index=i % 5), parameters={'dist': i / 10})
                for i in range(1, n)]
            groups.append((rng.normal(size=model.STATE_DIM).astype('f'), candidates,
                           rng.normal(size=(n, model.ACTION_DIM)).astype('f')))
        states = torch.from_numpy(np.stack([x[0] for x in groups]))
        actions = torch.from_numpy(np.concatenate([x[2] for x in groups]))
        expected = model(states.repeat_interleave(torch.tensor(lengths), dim=0), actions)
        actual = model.candidate_scores(states, actions, lengths)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        for epsilons in ([0.] * 5, [1.] * 5, [0., .1, 1., .8, 0.]):
            single, batched = random.Random(55), random.Random(55)
            indices = [choose_index(model, *group, single, eps) for group, eps in zip(groups, epsilons)]
            self.assertEqual(choose_indices(model, groups, batched, epsilons), indices)
            self.assertEqual(single.getstate(), batched.getstate())

    def test_poisson_prefix_matches_fixed_horizons_and_episode_tails(self):
        commands = [Transition(i, i, i+1, i+1, [i+1], i % 3 == 0, i == 7, False,
                               shaping_reward=.02*i) for i in range(8)]
        def build(size, keep):
            returns = MultiStepReturns(size, .9, keep_window=keep)
            rows = []
            for i, cmd in enumerate(commands):
                rows.extend(returns.observe(0, cmd, episode_ended=i == 7))
            return rows
        replay = build(5, True)
        for horizon in range(1, 7):
            for actual, expected in zip(replay, build(min(horizon, 5), False), strict=True):
                prefix = actual.prefix(horizon, .9)
                self.assertEqual(vars(prefix) | {'window': None}, vars(expected))
        self.assertIs(replay[0].window[1], replay[1].window[0])

    def test_poisson_draws_are_seeded_and_resampled(self):
        model = create_model()
        s = np.zeros(model.STATE_DIM, np.float32)
        a = np.zeros(model.ACTION_DIM, np.float32)
        returns = MultiStepReturns(32, .99, keep_window=True)
        for i in range(32):
            rows = returns.observe(0, Transition(s, a, 0., s, a[None], True, False, False),
                                   episode_ended=False)
        for rate in (1, 14):
            learner = DoubleDQN(create_model(), horizon_seed=91, poisson_mean=rate)
            stats = learner.update(rows * 128)
            self.assertGreater(len(learner.horizons), 2)
            self.assertEqual(sum(learner.horizons.values()), 128)
            self.assertNotIn(0, learner.horizons)
            if rate == 14:
                self.assertAlmostEqual(stats['mean_td_steps'], 14, delta=1)
                self.assertGreater(max(learner.horizons), 14)
            other = DoubleDQN(create_model(), horizon_seed=91, poisson_mean=rate)
            other.update(rows * 128)
            self.assertEqual(learner.horizons, other.horizons)

    def test_signed_td_terminal_and_truncation(self):
        result = td_targets(torch.tensor([2., -3., 1., 0.]), torch.tensor([4., 4., 99., 4.]),
                            torch.tensor([True, False, False, True]),
                            torch.tensor([False, False, True, False]), .5)
        # Last item represents a truncation, which retains the future value.
        torch.testing.assert_close(result, torch.tensor([4., -5., 1., 2.]))

    def test_multistep_signs_interleaving_and_budget_bootstrap(self):
        returns = MultiStepReturns(3, .5)
        state = np.zeros(2014, np.float32)
        action = np.zeros(104, np.float32)

        def add(game, value, same, end=False):
            row = Transition(state, action, value, state, action[None], same, False, False,
                             shaping_reward=value / 10)
            return returns.observe(game, row, episode_ended=end)

        self.assertEqual(add(1, 1, False), [])
        self.assertEqual(add(2, 10, True), [])
        self.assertEqual(add(1, 2, False), [])
        other = add(2, 4, True, end=True)
        self.assertEqual([r.reward for r in other], [12, 4])
        full, = add(1, 8, True)
        self.assertEqual(full.reward, 1 - .5*2 + .25*8)
        self.assertAlmostEqual(full.shaping_reward, .2)
        self.assertTrue(full.same_side)
        tail = add(1, 4, True, end=True)
        self.assertEqual([r.steps for r in tail], [3, 2, 1])
        self.assertEqual([r.reward for r in tail], [-3, 10, 4])
        self.assertEqual([r.same_side for r in tail], [False, True, True])
        self.assertFalse(returns.pending)
        learner = DoubleDQN(create_model(1), gamma=.5)
        with patch.object(learner, 'next_values', return_value=torch.tensor([8., 8., 8.])):
            stats = learner.update(tail)
        self.assertAlmostEqual(stats['target_mean'], (1.1 * (-3+10+4) - 1+2+4) / 3, places=5)

    def test_potentials_follow_possession_defense_and_resolution(self):
        def state(side, distance, points=None):
            p = dict(has_ball=True, is_shooting=points is not None,
                     position=dict(x=(1-2*side)*(40.75-distance), y=0),
                     shot_estimate=None if points is None else dict(expected_points=points))
            return dict(current_offense_side=side, teams=[dict(side=side, players=[None, p])])

        pot = Potentials(.02, 20, .02, .9)
        far, close, pending = state(0, 40), state(0, 10), state(0, 10, 1.4)
        contested, turnover = state(0, 10, .4), state(1, 10)
        self.assertGreater(pot.shaping(far, close, 0, .999, False)[0], 0)
        self.assertEqual(pot.values(state(1, -1), 1)[0], 0)
        self.assertAlmostEqual(pot.values(close, 0)[0], -pot.values(turnover, 0)[0])
        self.assertEqual(pot.values(state(1, 5, .9), 1)[1], 0)
        self.assertAlmostEqual(pot.shaping(close, pending, 0, 1, False)[0], 0)
        self.assertAlmostEqual(pot.shaping(pending, contested, 1, 1, False)[1], .02)
        self.assertAlmostEqual(pot.shaping(contested, turnover, 0, 1, False)[1], .01)
        self.assertLess(pot.shaping(contested, turnover, 0, 1, False)[0], 0)
        self.assertEqual(Potentials(shot_weight=.02).values(pending, 0)[0], 0)
        self.assertEqual(Potentials(position_weight=.02).values(pending, 0)[1], 0)
        states = [far, close, pending, contested, turnover]
        total = 0
        for i, actor in enumerate([0, 0, 1, 1]):
            change = pot.shaping(states[i], states[i+1], actor, .999, i == 3)
            total += (1-2*actor) * .999**i * sum(change)
        self.assertAlmostEqual(total, -sum(pot.values(far, 0)))

    def test_mixed_td_keeps_first_bootstrap_and_combines_huber_losses(self):
        model = create_model(1)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        learner = DoubleDQN(model, gamma=.5, one_step_weight=.3, terminal_on_truncation=True)
        s, a = np.zeros(2014, np.float32), np.zeros(104, np.float32)
        first = Transition(s, a, 0, s, a[None], False, False, False, shaping_reward=-.1)
        last = Transition(s, a, -4, s, a[None], True, False, True, shaping_reward=-.2)
        returns = MultiStepReturns(14, .5, keep_one_step=True)
        returns.observe(0, first, episode_ended=False)
        full, tail = returns.observe(0, last, episode_ended=True)
        self.assertIs(full.one_step, first)
        self.assertAlmostEqual(full.shaping_reward, 0)
        self.assertEqual(tail.steps, 1)
        with patch.object(learner, 'next_values', return_value=torch.tensor([2.])):
            stats = learner.update([full])
        # The short target switches side (-1.1), the longer one ends at timeout (+2).
        self.assertAlmostEqual(stats['one_step_loss'], .6, places=6)
        self.assertAlmostEqual(stats['n_step_loss'], 1.5, places=6)
        self.assertAlmostEqual(stats['loss'], .3*.6 + .7*1.5, places=6)

    def test_sampled_td_uses_one_bootstrap_and_row_mean(self):
        model = create_model(1)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        learner = DoubleDQN(model, gamma=.5, one_step_weight=.3, horizon_seed=123,
                            terminal_on_truncation=True)
        s, a = np.zeros(2014, np.float32), np.zeros(104, np.float32)
        first = Transition(s, a, 0, s, a[None], False, False, False, shaping_reward=-.1)
        full = Transition(s, a, 2, s, a[None], True, False, True, steps=14, one_step=first)
        tail = Transition(s, a, 0, s, a[None], True, True, False)
        rng = random.Random(123)
        selected = [rng.random() < .3 for _ in range(64)]
        with patch.object(learner, 'next_values', return_value=torch.full((64,), 2.)) as bootstrap:
            metrics = learner.update([full] * 63 + [tail])
        bootstrap.assert_called_once()
        rows = bootstrap.call_args.args[0]
        for i in range(63):
            self.assertIs(rows[i], first if selected[i] else full)
        self.assertIs(rows[-1], tail)
        self.assertEqual(learner.short_draws, sum(selected))
        self.assertEqual(learner.long_draws, 64 - sum(selected))
        short = sum(selected[:-1])
        self.assertAlmostEqual(metrics['loss'], (short*.6 + (63-short)*1.5)/64, places=6)

    def test_sampled_td_single_horizon_batches(self):
        s, a = np.zeros(2014, np.float32), np.zeros(104, np.float32)
        first = Transition(s, a, 0, s, a[None], True, True, False)
        full = Transition(s, a, 1, s, a[None], True, True, False, steps=14, one_step=first)
        for weight in (0., 1.):
            learner = DoubleDQN(create_model(), one_step_weight=weight, horizon_seed=0)
            stats = learner.update([full])
            key = 'one_step_loss' if weight else 'n_step_loss'
            self.assertEqual(stats['loss'], stats[key])
            self.assertTrue(np.isfinite(stats['loss']))

    def test_score_shaping_cancels_across_turn_changes_and_game_endings(self):
        # Team B resolves an A basket, then team A resolves a B basket.
        first = score_shaping([0, 0], [3, 0], 1, False, .02)
        second = score_shaping([3, 0], [3, 2], 0, False, .02)
        self.assertAlmostEqual(first, -.06)
        self.assertAlmostEqual(second, -.04)
        self.assertEqual(score_shaping([3, 2], [3, 2], 1, False, .02), 0)
        for final, payoff in [([11, 2], .4), ([3, 2], .01), ([3, 2], 0), ([3, 3], 0)]:
            with self.subTest(final=final, payoff=payoff):
                # Express all three rewards from A's perspective.
                last = -payoff + score_shaping([3, 2], final, 1, True, .02)
                self.assertAlmostEqual(-first + second - last, payoff)

    def test_score_shaping_reaches_td_loss_and_preserves_raw_reward(self):
        model = create_model(1)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        learner = DoubleDQN(model, gamma=1, terminal_on_truncation=True)
        row = Transition(np.zeros(2014, np.float32), np.zeros(104, np.float32), .3,
                         np.zeros(2014, np.float32), np.empty((0, 104), np.float32),
                         False, False, True, shaping_reward=-.1)
        metrics = learner.update([row])
        self.assertAlmostEqual(metrics['target_mean'], .2)
        self.assertEqual(row.reward, .3)

    def test_hybrid_reward_keeps_margin_and_prioritizes_winning(self):
        self.assertAlmostEqual(hybrid_reward(3, 0, outcome=0), .06)
        self.assertAlmostEqual(hybrid_reward(-2, 0, outcome=0), -.04)
        self.assertEqual(hybrid_reward(0, 0, outcome=0), 0)
        late_win = hybrid_reward(1, .25, outcome=1)
        self.assertAlmostEqual(late_win, 1.27)
        self.assertAlmostEqual(hybrid_reward(-1, -.25, outcome=-1), -late_win)
        self.assertGreater(late_win, hybrid_reward(10, 0, outcome=0))
        self.assertGreater(hybrid_reward(1, .5, outcome=1), late_win)

    def test_hybrid_rejects_conflicting_options(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            output = Path(directory)/'run'
            for extra in [['--timeout-score-pace-reward'], ['--score-shaping', '.02']]:
                with self.subTest(extra=extra), redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                    main(['--output-dir', str(output), '--hybrid-reward', *extra])
                self.assertIn('hybrid-reward', errors.getvalue())
                self.assertFalse(output.exists())

    def test_hybrid_scoring_on_last_command_in_training_and_evaluation(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            root = Path(directory)
            shooter = root/'shooter.json'
            shooter.write_text(json.dumps({'Name': 'Shooter', 'Shooting': 100, 'StaminaMax': 50}))
            config = root/'config.json'

            def choose(model, state, actions, vectors, rng, epsilon):
                name = next(commands)
                return next(i for i, action in enumerate(actions) if action['action_id'] == name)

            def opponent(obs, rng):
                name = next(commands)
                actor = {'side': obs['decision_side'], 'index': 0} if name == 'shoot' else None
                return {'action_id': name, 'actor': actor}

            for reason, target, seconds, gamma in [('target_score', 1, 1, 1), ('target_score', 1, 1, .999),
                                                   ('max_game_seconds', 11, 1, .999), ('max_steps', 11, 2, 1)]:
                with self.subTest(reason=reason, gamma=gamma):
                    config.write_text(json.dumps({'rosters': [[str(shooter)], [str(shooter)]], 'target_score': target,
                                                  'max_game_seconds': seconds, 'max_steps': 3,
                                                  'win_reward_half_life_seconds': 150}))
                    output = root/f'{reason}-{gamma}'
                    # Two evaluation games before and after the single training game.
                    commands = iter(('shoot', 'proceed', 'proceed') * 5)
                    with (redirect_stdout(StringIO()),
                          patch('rollout.choose_index', side_effect=choose),
                          patch('learn.random_action', side_effect=opponent),
                          patch('learn.choose_index', side_effect=choose),
                          patch('learn.ReplayBuffer.add') as add):
                        main(['--output-dir', str(output), '--config', str(config), '--seed', '123',
                              '--steps', '3', '--eval-games', '2', '--hybrid-reward', '--gamma', str(gamma)])
                    rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
                    episode = next(row for row in rows if row['type'] == 'episode')
                    self.assertEqual(episode['termination_reason'], reason)
                    margin = episode['score'][0] - episode['score'][1]
                    self.assertNotEqual(margin, 0)
                    bonus = (1 + 2 ** (-1/150)) if target == 1 else 0
                    self.assertAlmostEqual(episode['reward_a_sum'], .02 * margin + np.sign(margin) * bonus)
                    # The defensive proceed resolves the opponent's basket.
                    self.assertAlmostEqual(add.call_args.args[0].training_reward, -.02 * abs(margin) - bonus)
                    replay = [call.args[0] for call in add.call_args_list]
                    self.assertEqual([r.steps for r in replay], [3, 2, 1])
                    self.assertAlmostEqual(replay[0].training_reward, gamma**2 * (.02 * abs(margin) + bonus))
                    self.assertAlmostEqual(replay[1].training_reward, gamma * (.02 * abs(margin) + bonus))
                    self.assertTrue(all(r.terminated == (target == 1) and r.truncated == (target != 1)
                                        for r in replay))
                    summary = json.loads((output/'summary.json').read_text())
                    self.assertEqual(summary['nonzero_training_reward_transitions'], 1)
                    self.assertEqual(summary['nonzero_replay_returns'], 3)
                    evaluation = json.loads((output/'evaluation_after.json').read_text())
                    for game in evaluation['games']:
                        self.assertEqual(game['termination_reason'], reason)
                        self.assertEqual(game['win'] or game['loss'], target == 1)
                        self.assertAlmostEqual(game['terminal_reward'], np.sign(game['net_score']) * bonus)
                        self.assertAlmostEqual(game['episode_return'], .02 * game['net_score'] + game['terminal_reward'])

    def test_online_selects_target_evaluates(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.))

            def forward(self, state, action):
                return self.weight * action[:, 0]

        learner = DoubleDQN(Toy())
        with torch.no_grad():
            learner.target.weight.fill_(-2)
        row = Transition(np.zeros(1, np.float32), np.zeros(1, np.float32), 0,
                         np.zeros(1, np.float32), np.array([[1.], [3.]], np.float32), False, False, True)
        # Online chooses 3, target evaluates -6; max over target would incorrectly give -2.
        self.assertEqual(learner.next_values([row]).item(), -6)
        timed_learner = DoubleDQN(Toy(), gamma=1, terminal_on_truncation=True)
        self.assertTrue(timed_learner.is_terminal(row))
        self.assertEqual(timed_learner.next_values([row]).item(), 0)
        row.terminated = True
        row.next_actions = np.empty((0, 1), np.float32)
        self.assertEqual(learner.next_values([row]).item(), 0)

    def test_update_and_target_sync(self):
        learner = DoubleDQN(create_model(1), target_interval=2)
        before = copy.deepcopy(learner.online.state_dict())
        row = Transition(np.zeros(2014, np.float32), np.zeros(104, np.float32), 2.,
                         np.zeros(2014, np.float32), np.empty((0,104), np.float32), True, True, False)
        metrics = learner.update([row]*4)
        self.assertTrue(np.isfinite(metrics['loss']))
        self.assertGreater(metrics['loss'], 0)
        self.assertTrue(any(not torch.equal(before[k], v) for k,v in learner.online.state_dict().items()))
        self.assertTrue(all(torch.equal(before[k],v) for k,v in learner.target.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in learner.target.parameters()))
        learner.update([row]*4)
        self.assertTrue(all(torch.equal(v,learner.target.state_dict()[k]) for k,v in learner.online.state_dict().items()))

    def test_ring_buffer(self):
        replay = ReplayBuffer(3)
        for value in range(5):
            replay.add(value)
        self.assertEqual(set(replay.sample(3, random.Random(1))), {2,3,4})

    def test_randomized_rosters_share_seed_and_swap_for_evaluation(self):
        config = json.loads((TRAINING_ROOT/'examples/race_to_11_5v5_config.json').read_text())
        fixed = config['rosters']
        self.assertEqual(match_config(config, 123)['rosters'], fixed)
        randomized = dict(config, randomize_setup=True)
        draft = match_config(randomized, 123)['rosters']
        self.assertEqual(list(map(len, draft)), [5, 5])
        self.assertCountEqual(draft[0]+draft[1], fixed[0]+fixed[1])
        self.assertEqual(match_config(randomized, 123, swap=True)['rosters'], draft[::-1])
        self.assertNotEqual(set(draft[0]), set(match_config(randomized, 456)['rosters'][0]))
        self.assertEqual(config['rosters'], fixed)

    def test_event_quotas_ramp_independently_and_fill_from_ordinary_replay(self):
        regular = ReplayBuffer(128)
        terminal = TerminalReplay(window=1, capacity=32, samples_per_batch=4, events_per_slot=4)
        scoring = ScoringReplay(window=1, capacity=80, samples_per_batch=4, events_per_slot=16)
        rng = random.Random(12)
        for _ in range(64):
            regular.add(Transition(None, None, 0, None, None, True, False, False))
        for event in range(1, 81):
            decisive = event % 3 == 0
            row = Transition(None, None, 1, None, None, True, decisive, not decisive)
            regular.add(row)
            terminal.observe(event, row, episode_ended=True)
            scoring.observe(event, [row], scored=True, episode_ended=True)
            before = [pool.samples_drawn for pool in (terminal, scoring)]
            batch = sample_batch(regular, 64, rng, terminal=terminal, scoring=scoring)
            self.assertEqual(len({id(r) for r in batch}), 64)
            for pool, old, interval in zip((terminal, scoring), before, (12, 16)):
                self.assertEqual(pool.metrics()['quota'], min(4, event // interval))
                self.assertEqual(pool.samples_drawn - old, pool.quota)

    def test_terminal_replay_keeps_same_game_tail_and_mixes_unique_rows(self):
        recent = ReplayBuffer(64)
        replay = TerminalReplay(window=4, capacity=4, samples_per_batch=4)
        rng = random.Random(12)

        def add(game, *, reward=0, terminated=False, truncated=False, cutoff=False):
            row = Transition(None, None, reward, None, None, True, terminated, truncated)
            recent.add(row)
            replay.observe(game, row, episode_ended=terminated or truncated or cutoff)
            return row

        for _ in range(64):
            add(0)
        self.assertEqual(len(replay.sample(recent, 64, rng)), 64)
        self.assertEqual(replay.samples_drawn, 0)
        expected = []
        for _ in range(3):
            expected.append(add(0))
            add(1)
        expected.append(add(0, reward=-.5, terminated=True))
        add(1, truncated=True)
        add(2, cutoff=True)
        self.assertEqual(replay.pending, {})
        self.assertEqual([id(row) for row in replay.archive.items], [id(row) for row in expected])
        for _ in range(64):
            add(3)
        batch = replay.sample(recent, 64, rng)
        self.assertEqual(len({id(row) for row in batch}), 64)
        self.assertEqual({id(row) for row in batch[60:]}, {id(row) for row in expected})
        self.assertEqual(replay.nonzero_samples_drawn, 1)
        winner_action = add(3, reward=.5, terminated=True)
        self.assertEqual(len(replay.archive), 4)
        batch = replay.sample(recent, 64, rng)
        self.assertEqual(len({id(row) for row in batch}), 64)
        self.assertIn(id(winner_action), {id(row) for row in batch[60:]})

    def test_scoring_replay_keeps_14_commands_across_variable_td_horizons(self):
        for horizon in (1, 5, 14, 20):
            with self.subTest(horizon=horizon):
                scoring = ScoringReplay(window=14, capacity=64, samples_per_batch=4)
                returns = MultiStepReturns(horizon, .999)
                rows_by_start = {}
                for i in range(1, 41):
                    for match in (0, 1):
                        scored = (match == 0 and i in (16, 19, 40)) or (match == 1 and i == 2)
                        end = i == 40
                        # Both teams can score. Test the event flag independently of the reward.
                        row = Transition((match, i), None, 0., None, None, True, False, end and match == 0)
                        rows = returns.observe(match, row, episode_ended=end)
                        rows_by_start.update((r.state, r) for r in rows)
                        scoring.observe(match, rows, scored=scored, episode_ended=end)
                expected = {(0, i) for i in [*range(3, 20), *range(27, 41)]} | {(1, 1), (1, 2)}
                self.assertEqual({r.state for r in scoring.archive.items}, expected)
                self.assertEqual(len(scoring.archive), len(expected))
                self.assertTrue(all(rows_by_start[r.state] is r for r in scoring.archive.items))
                self.assertFalse(scoring.pending)
                self.assertEqual(scoring.metrics()['score_events'], 4)

    def test_three_pools_preserve_quota_and_backfill_overlaps(self):
        rng = random.Random(2)
        regular = ReplayBuffer(64)
        terminal = TerminalReplay(window=32, capacity=32, samples_per_batch=4)
        scoring = ScoringReplay(window=14, capacity=14, samples_per_batch=4)
        for i in range(64):
            row = Transition(i, None, int(i >= 50), None, None, True, i == 63, False)
            regular.add(row)
            terminal.observe(1, row, episode_ended=i == 63)
            scoring.observe(1, [row], scored=i == 63, episode_ended=i == 63)
        batch = sample_batch(regular, 64, rng, terminal=terminal, scoring=scoring)
        self.assertEqual({r.state for r in batch}, set(range(64)))
        self.assertTrue(all(r.state >= 50 for r in batch[56:60]))
        self.assertTrue(all(r.state >= 32 for r in batch[60:]))
        self.assertEqual((terminal.samples_drawn, scoring.samples_drawn), (4, 4))
        self.assertEqual(scoring.nonzero_samples_drawn, 4)
        tiny = ScoringReplay(window=2, capacity=2, samples_per_batch=4)
        tiny.observe(2, [row], scored=True, episode_ended=True)
        batch = sample_batch(regular, 64, rng, scoring=tiny)
        self.assertEqual(len({id(r) for r in batch}), 64)
        self.assertEqual(tiny.samples_drawn, 1)

    def test_terminal_replay_receives_real_scoring_end(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            root = Path(directory)
            shooter = root/'shooter.json'
            shooter.write_text(json.dumps({'Name': 'Shooter', 'Shooting': 100, 'StaminaMax': 50}))
            config = root/'config.json'
            config.write_text(json.dumps({'rosters': [[str(shooter)], [str(shooter)]], 'target_score': 1,
                                          'max_game_seconds': 1, 'win_reward_half_life_seconds': 150}))
            choices = iter(('shoot', 'proceed', 'proceed'))

            def fixed_action(model, state, actions, vectors, rng, epsilon):
                name = next(choices)
                return next(i for i, action in enumerate(actions) if action['action_id'] == name)

            output = root/'run'
            with patch('rollout.choose_index', side_effect=fixed_action):
                main(['--output-dir', str(output), '--config', str(config), '--seed', '123',
                      '--steps', '3', '--eval-games', '0', '--warmup', '3', '--batch-size', '3',
                      '--update-every', '1', '--terminal-replay-samples', '1', '--scoring-replay-samples', '1',
                      '--n-step', '14', '--hybrid-reward'])
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['nonzero_reward_transitions'], 1)
            self.assertEqual(summary['terminal_replay']['archived_episodes'], 1)
            self.assertEqual(summary['terminal_replay']['size'], 3)
            self.assertEqual(summary['terminal_replay']['samples_drawn'], 1)
            self.assertEqual(summary['scoring_replay']['size'], 3)
            self.assertEqual(summary['scoring_replay']['samples_drawn'], 1)
            self.assertEqual(summary['samples_drawn'], 3)
            self.assertEqual(summary['nonzero_samples_drawn'], 3)

    def test_truncated_candidates_and_noop_focus(self):
        encoder = Encoder()
        state, feasible = encoder.load(FIXTURES/'side_b')
        obs = {'state':state, 'feasible':feasible, 'decision_side':None}
        vector, actions, vectors = encode_candidates(obs, encoder, random.Random(1), 2)
        self.assertEqual(vector.shape, (2014,))
        self.assertEqual(vectors.shape[1], 104)
        self.assertTrue(any(a['action_id']=='proceed' for a in actions))
        for action in actions:
            if action['action_id']=='focus':
                actor = action['actor']
                p = state['teams'][actor['side']]['players'][actor['index']]
                self.assertNotEqual(action['parameters']['focus'] in p['defense_foci'], action['parameters']['enabled'])

    def test_real_training_checkpoints_and_budget_cutoff(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            output = Path(directory)/'run'
            command = [sys.executable, str(TRAINING_ROOT/'learn.py'), '--output-dir', str(output),
                       '--steps','24','--warmup','8','--batch-size','4','--eval-games','0',
                       '--continuous-samples','1','--checkpoint-every','12']
            result = subprocess.run(command, cwd=TRAINING_ROOT, capture_output=True, text=True, timeout=90,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['steps'], 24)
            self.assertEqual(summary['updates'], 5)
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(summary['nonzero_reward_transitions'], 0)
            manifest = json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['environment']['max_game_seconds'], 300)
            self.assertEqual(manifest['arguments']['gamma'], 1)
            encoder = Encoder()
            initial = load_model(output/'initial.pt', encoder)
            final = load_model(output/'latest.pt', encoder)
            self.assertTrue(final.uses_match_clock)
            self.assertTrue(final.uses_phase_budget)
            self.assertEqual(final.STATE_DIM, 2018)
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(initial.parameters(),final.parameters())))
            rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
            episode = next(r for r in rows if r['type']=='episode')
            self.assertTrue(episode['budget_cutoff'])
            self.assertFalse(episode['terminated'])

    def test_checkpoint_evaluations_share_seeds_and_skip_duplicate_final(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            output = Path(directory)/'run'
            with redirect_stdout(StringIO()) as console:
                main(['--output-dir', str(output), '--hybrid-reward', '--steps', '8', '--env-workers', '2',
                      '--checkpoint-every', '4', '--eval-games', '2', '--eval-max-steps', '2'])
            args = json.loads((output/'manifest.json').read_text())['arguments']
            self.assertEqual((args['n_step'], args['epsilon_end']), (14, .2))
            self.assertEqual(json.loads((output/'summary.json').read_text())['replay_rows_added'], 8)
            self.assertFalse((output/'evaluation_step_0000008.json').exists())
            for label in ('before', 'step_0000004', 'after'):
                lines = [line for line in console.getvalue().splitlines() if line.startswith(f'Evaluation {label} ')]
                self.assertEqual(len(lines), 1)
                self.assertLess(len(lines[0]), 100)
                self.assertIn('W/L/T=0/0/2', lines[0])
                games = json.loads((output/f'evaluation_{label}.json').read_text())['games']
                self.assertEqual([(g['seed'], g['learner_side']) for g in games],
                                 [(args['seed'] + 1000000, side) for side in (0, 1)])

    def test_parallel_evaluation_matches_serial_and_loads_new_weights(self):
        from concurrent.futures import ProcessPoolExecutor
        from learn import evaluate, _init_eval_worker
        encoder = Encoder()
        model = create_model(21, uses_match_clock=True, uses_phase_budget=True)
        config = json.loads((TRAINING_ROOT/'examples/race_to_11_config.json').read_text())
        settings = dict(games=2, max_steps=10, seed=77, samples=1, hybrid=True)
        with ProcessPoolExecutor(max_workers=2, initializer=_init_eval_worker) as pool:
            for seed in (21, 29):
                model.load_state_dict(create_model(seed, uses_match_clock=True, uses_phase_budget=True).state_dict())
                expected = evaluate(model, encoder, config, **settings)
                with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
                    root = Path(directory)
                    self.assertEqual(evaluate(model, encoder, config, pool=pool, log_dir=root, **settings), expected)
                    for side, game in enumerate(expected['games']):
                        stats = json.loads((root/f'game_{side:06d}.json').read_text(encoding='utf-8'))
                        self.assertEqual(stats['learner_side'], side)
                        self.assertEqual(stats['score'], game['score'])

    def test_parallel_training_resets_and_uses_exact_global_step_budget(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            root = Path(directory)
            config = json.loads((TRAINING_ROOT/'examples/race_to_11_config.json').read_text())
            config['max_steps'] = 5
            config_path = root/'config.json'
            config_path.write_text(json.dumps(config))
            output = root/'run'
            command = [sys.executable, str(TRAINING_ROOT/'learn.py'), '--output-dir', str(output),
                       '--config', str(config_path), '--env-workers', '4', '--steps', '29',
                       '--warmup', '8', '--batch-size', '4', '--eval-games', '0',
                       '--continuous-samples', '1', '--checkpoint-every', '12', '--match-logs']
            result = subprocess.run(command, cwd=TRAINING_ROOT, capture_output=True, text=True, timeout=90,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['steps'], 29)
            self.assertEqual(summary['updates'], 6)
            rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
            games = [row for row in rows if row['type'] == 'episode']
            self.assertEqual(summary['episodes'], len(games))
            self.assertEqual(len({g['seed'] for g in games}), 8)
            self.assertEqual(sum(g['episode_steps'] for g in games), 29)
            self.assertEqual(sum(g['termination_reason'] == 'max_steps' for g in games), 4)
            self.assertEqual(sorted(g['episode_steps'] for g in games if g['budget_cutoff']), [2, 2, 2, 3])
            self.assertTrue(all(sum(g['action_counts'].values()) == g['episode_steps'] for g in games))
            self.assertTrue((output/'step_0000024.pt').is_file())
            steps = []
            for game in games:
                path = output/'matches'/'training'/f"game_{game['episode']:06d}"
                stats = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
                self.assertEqual(stats['budget_cutoff'], game['budget_cutoff'])
                with gzip.open(path.with_suffix('.jsonl.gz'), 'rt', encoding='utf-8') as stream:
                    commands = [json.loads(line) for line in stream]
                self.assertEqual(len(commands), game['episode_steps'])
                self.assertEqual(commands[0]['seed'], game['seed'])
                self.assertEqual(commands[-1]['after']['score'], game['score'])
                steps.extend(row['training_step'] for row in commands)
            self.assertEqual(sorted(steps), list(range(1, 30)))


if __name__ == '__main__':
    unittest.main()
