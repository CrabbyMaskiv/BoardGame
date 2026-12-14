import copy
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
from learn import main
from learning import DoubleDQN, ReplayBuffer, TerminalReplay, Transition, td_targets, encode_candidates
from model import create_model, load_model
from rollout import hybrid_reward, match_config, score_shaping
from tests.paths import FIXTURES, TEST_OUTPUT, TRAINING_ROOT


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_signed_td_terminal_and_truncation(self):
        result = td_targets(torch.tensor([2., -3., 1., 0.]), torch.tensor([4., 4., 99., 4.]),
                            torch.tensor([True, False, False, True]),
                            torch.tensor([False, False, True, False]), .5)
        # Last item represents a truncation, which retains the future value.
        torch.testing.assert_close(result, torch.tensor([4., -5., 1., 2.]))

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
        row = Transition(np.zeros(2784, np.float32), np.zeros(104, np.float32), .3,
                         np.zeros(2784, np.float32), np.empty((0, 104), np.float32),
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
            for extra in [['--timeout-score-pace-reward'], ['--score-shaping', '.02'], ['--gamma', '.99']]:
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

            for reason, target, seconds in [('target_score', 1, 1), ('max_game_seconds', 11, 1), ('max_steps', 11, 2)]:
                with self.subTest(reason=reason):
                    config.write_text(json.dumps({'rosters': [[str(shooter)], [str(shooter)]], 'target_score': target,
                                                  'max_game_seconds': seconds, 'max_steps': 3,
                                                  'win_reward_half_life_seconds': 150}))
                    output = root/reason
                    # Two evaluation games before and after the single training game.
                    commands = iter(('shoot', 'proceed', 'proceed') * 5)
                    with (redirect_stdout(StringIO()),
                          patch('rollout.choose_index', side_effect=choose),
                          patch('learn.random_action', side_effect=opponent),
                          patch('learn.choose_index', side_effect=choose),
                          patch('learn.ReplayBuffer.add') as add):
                        main(['--output-dir', str(output), '--config', str(config), '--seed', '123',
                              '--steps', '3', '--eval-games', '2', '--hybrid-reward'])
                    rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
                    episode = next(row for row in rows if row['type'] == 'episode')
                    self.assertEqual(episode['termination_reason'], reason)
                    margin = episode['score'][0] - episode['score'][1]
                    self.assertNotEqual(margin, 0)
                    bonus = (1 + 2 ** (-1/150)) if target == 1 else 0
                    self.assertAlmostEqual(episode['reward_a_sum'], .02 * margin + np.sign(margin) * bonus)
                    # The defensive proceed resolves the opponent's basket.
                    self.assertAlmostEqual(add.call_args.args[0].training_reward, -.02 * abs(margin) - bonus)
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
        row = Transition(np.zeros(2784, np.float32), np.zeros(104, np.float32), 2.,
                         np.zeros(2784, np.float32), np.empty((0,104), np.float32), True, True, False)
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
                      '--steps', '3', '--eval-games', '0', '--warmup', '2', '--batch-size', '2',
                      '--update-every', '1', '--terminal-replay-samples', '1'])
            summary = json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['nonzero_reward_transitions'], 1)
            self.assertEqual(summary['terminal_replay']['archived_episodes'], 1)
            self.assertEqual(summary['terminal_replay']['size'], 3)
            self.assertEqual(summary['terminal_replay']['samples_drawn'], 1)

    def test_truncated_candidates_and_noop_focus(self):
        encoder = Encoder()
        state, feasible = encoder.load(FIXTURES/'side_b')
        obs = {'state':state, 'feasible':feasible, 'decision_side':None}
        vector, actions, vectors = encode_candidates(obs, encoder, random.Random(1), 2)
        self.assertEqual(vector.shape, (2784,))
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
            self.assertEqual(final.STATE_DIM, 2788)
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(initial.parameters(),final.parameters())))
            rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
            episode = next(r for r in rows if r['type']=='episode')
            self.assertTrue(episode['budget_cutoff'])
            self.assertFalse(episode['terminated'])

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
                       '--continuous-samples', '1', '--checkpoint-every', '12']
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


if __name__ == '__main__':
    unittest.main()
