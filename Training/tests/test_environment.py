"""Integration tests against a built Kernel; run dotnet build first."""
import copy
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from encoder import Encoder
from environment import GameEnvironment, KernelError
from train import choose_action
from tests.paths import KERNEL_ROOT, TRAINING_ROOT, TEST_OUTPUT

KERNEL = KERNEL_ROOT
DLL = KERNEL / 'bin/Debug/net8.0-windows/BoardGame.dll'
PROCEED = {'action_id': 'proceed', 'actor': None, 'parameters': {}}


def stable(observation):
    result = copy.deepcopy(observation)
    result['state'].pop('snapshot_id')
    for feasible in result['feasible']:
        feasible.pop('snapshot_id')
    return result


class EnvironmentTests(unittest.TestCase):
    def test_reset_replay_and_isolation(self):
        config = {'rosters': [[None], [None]], 'max_steps': 35, 'offense_mode': 'fast'}
        with GameEnvironment() as env:
            histories = []
            for _ in range(2):
                obs, info = env.reset(seed=123, config=config)
                self.assertEqual(info['step_id'], 0)
                history = [stable(obs)]
                for i in range(35):
                    obs, rewards, term, trunc, info = env.step(PROCEED)
                    history.append(stable(obs))
                self.assertFalse(term)
                self.assertTrue(trunc)
                self.assertEqual(obs['phase'], 'finished')
                self.assertIsNone(obs['decision_side'])
                self.assertEqual(info['termination_reason'], 'max_steps')
                # 16 seconds expire after 32 proceeds; next possession is a fast break.
                self.assertEqual(obs['state']['shot_clock'], 23)
                histories.append(history)
                with self.assertRaises(RuntimeError):
                    env.step(PROCEED)
            self.assertEqual(histories[0], histories[1])

    def test_fixed_setup_after_possession_change(self):
        for mode in ('normal', 'fast'):
            with self.subTest(mode=mode), GameEnvironment() as env:
                obs, _ = env.reset(seed=123, config={'offense_mode': mode, 'max_steps': 40})
                old_side = obs['state']['current_offense_side']
                def positions(state):
                    return [[p['position'] for p in team['players']] for team in state['teams']]
                initial_positions = positions(obs['state'])
                for _ in range(32):
                    obs, _, term, trunc, info = env.step(PROCEED)
                state = obs['state']
                new_side = state['current_offense_side']
                self.assertEqual(new_side, 1-old_side)
                self.assertEqual(obs['decision_side'], new_side)
                self.assertFalse(term or trunc)
                self.assertEqual(state['shot_clock'], 24 if mode == 'fast' else 16)
                players = state['teams'][new_side]['players']
                self.assertEqual(sum(p['has_ball'] for team in state['teams'] for p in team['players']), 1)
                defenders = state['teams'][1-new_side]['players']
                targets = [p['matchup_target'] for p in defenders]
                self.assertTrue(all(t['side'] == new_side for t in targets))
                self.assertEqual(len({t['index'] for t in targets}), 5)
                if mode == 'fast':
                    self.assertEqual(positions(state), initial_positions)
                else:
                    self.assertEqual(players[0]['position'], {'x': 0, 'y': 0})
                    self.assertTrue(all((p['position']['x'] > 0) == (new_side == 0) for p in players[1:]))
                    self.assertNotEqual(positions(state), initial_positions)

    def test_invalid_actions_do_not_advance(self):
        with GameEnvironment() as env:
            obs, _ = env.reset(seed=3, config={'rosters': [[None], [None]]})
            actor = {'side': obs['decision_side'], 'index': 0}
            bad_actions = [
                {'action_id': 'move', 'actor': actor, 'parameters': {'dist': -1, 'r': 0, 'angle': 0}},
                {'action_id': 'move', 'actor': actor, 'parameters': {'dist': 1}},
                {'action_id': 'shoot', 'actor': {'side': 1-actor['side'], 'index': 0}},
                {'action_id': 'proceed', 'actor': None, 'parameters': {'unexpected': 1}},
                {'action_id': 'pass', 'actor': actor, 'parameters': {'j': {'side': actor['side'], 'index': 99}}},
                {'action_id': 'proceed', 'actor': {}},
            ]
            for action in bad_actions:
                with self.assertRaises(KernelError) as error:
                    env.step(action)
                self.assertEqual(error.exception.code, 'invalid_action')
                self.assertFalse(error.exception.fatal)
            obs2, rewards, _, _, info = env.step(PROCEED)
            self.assertEqual(info['step_id'], 1)
            self.assertIn('Turn advanced', info['terminal_output'])
            self.assertNotIn('Jump Ball', info['terminal_output'])
            self.assertEqual(info['acting_side'], actor['side'])
            self.assertEqual(obs2['decision_side'], 1 - actor['side'])
            self.assertEqual(rewards, [0, 0])

    def test_randomized_setup_is_seeded_and_spaced(self):
        config = {'randomize_setup': True, 'max_steps': 40}

        def check_setup(obs):
            state = obs['state']
            offense = state['current_offense_side']
            players = state['teams'][offense]['players']
            defenders = state['teams'][1 - offense]['players']
            handler, = [p for p in players if p['has_ball']]
            self.assertEqual(handler['position']['x'], 0)
            self.assertLessEqual(abs(handler['position']['y']), 5)
            sign = 1 if offense == 0 else -1
            occupied = []
            for player in players + defenders:
                x, y = player['position']['x'], player['position']['y']
                self.assertLessEqual(0, sign * x)
                self.assertLessEqual(sign * x, 44)
                self.assertLessEqual(abs(y), 23)
                self.assertTrue(all(math.dist((x, y), point) > 3 for point in occupied))
                occupied.append((x, y))
            targets = [p['matchup_target'] for p in defenders]
            self.assertEqual({p['side'] for p in targets}, {offense})
            self.assertEqual({p['index'] for p in targets}, set(range(5)))
            return occupied, targets

        with GameEnvironment() as env:
            obs, _ = env.reset(seed=123, config=config)
            first = check_setup(obs)
            for _ in range(32):
                obs, *_ = env.step(PROCEED)
            after_turnover = check_setup(obs)
            obs, _ = env.reset(seed=123, config=config)
            self.assertEqual(check_setup(obs), first)
            for _ in range(32):
                obs, *_ = env.step(PROCEED)
            self.assertEqual(check_setup(obs), after_turnover)
            obs, _ = env.reset(seed=456, config=config)
            other = check_setup(obs)
            self.assertNotEqual(other[0], first[0])
            self.assertNotEqual([p['index'] for p in other[1]], [p['index'] for p in first[1]])

    def test_scoring_rewards_and_terminal(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory) / 'shooter.json'
            path.write_text(json.dumps({'Name': 'Shooter', 'Shooting': 100, 'StaminaMax': 50}), encoding='utf-8')
            with GameEnvironment() as env:
                obs, _ = env.reset(seed=123, config={'rosters': [[str(path)], [str(path)]], 'target_score': 1})
                side = obs['decision_side']
                env.step({'action_id': 'shoot', 'actor': {'side': side, 'index': 0}})
                env.step(PROCEED)
                obs, rewards, term, trunc, info = env.step(PROCEED)
                self.assertTrue(term)
                self.assertFalse(trunc)
                self.assertGreater(rewards[side], 0)
                self.assertEqual(rewards[0], -rewards[1])
                self.assertEqual(info['acting_side'], 1 - side)
                self.assertEqual(info['termination_reason'], 'target_score')
                self.assertTrue(any(e['type'] == 'ScoreChangedEvent' for e in info['events']))

    def test_phase_action_limit_preserves_defense_focus_proceed(self):
        with GameEnvironment() as env:
            config = {'rosters': [[None, None], [None, None]], 'max_actions_per_phase': 2}
            obs, _ = env.reset(seed=123, config=config)
            side = obs['decision_side']
            players = obs['state']['teams'][side]['players']
            screener = next(i for i, p in enumerate(players) if not p['has_ball'])
            screen = {'action_id': 'screen', 'actor': {'side': side, 'index': screener}}
            self.assertEqual(obs['phase_actions_remaining'], 2)
            for remaining in (1, 0):
                obs, _, _, _, info = env.step(screen)
                self.assertEqual(obs['phase_actions_remaining'], remaining)
                self.assertEqual(obs['match_clock']['elapsed_seconds'], 0)
                self.assertFalse(info['forced_proceed'])
            self.assertEqual([a['action_id'] for a in obs['feasible'][side]['actions']], ['proceed'])
            with self.assertRaisesRegex(KernelError, 'Phase action limit reached'):
                env.step(screen)
            obs, _, _, _, info = env.step(PROCEED)
            self.assertTrue(info['forced_proceed'])
            self.assertEqual(info['step_id'], 3)
            self.assertEqual(obs['phase_actions_remaining'], 2)
            defense = obs['decision_side']
            self.assertEqual(defense, 1 - side)
            for index in range(2):
                obs, *_ = env.step({'action_id': 'accelerate', 'actor': {'side': defense, 'index': index},
                                    'parameters': {'angle': 0}})
            templates = obs['feasible'][defense]['actions']
            self.assertEqual([a['action_id'] for a in templates], ['proceed'])
            self.assertEqual(templates[0]['parameters'][0]['name'], 'defense_foci')
            action = dict(PROCEED, parameters={'defense_foci': [
                {'side': defense, 'index': i, 'Mark': True, 'BoxOut': True, 'Help': False, 'Gamble': False}
                for i in range(2)]})
            obs, _, _, _, info = env.step(action)
            self.assertTrue(info['forced_proceed'])
            self.assertEqual(obs['match_clock']['elapsed_seconds'], 1)
            self.assertEqual(obs['phase_actions_remaining'], 2)
            self.assertTrue(all('BoxOut' in p['defense_foci'] for p in obs['state']['teams'][defense]['players']))

    def test_block_can_only_be_submitted_once_until_resolution(self):
        with GameEnvironment() as env:
            env.reset(seed=123, config={'rosters': [[None, None], [None, None]]})
            obs, *_ = env.step(PROCEED)
            side = obs['decision_side']

            def block(index):
                return {'action_id': 'block', 'actor': {'side': side, 'index': index}}

            def available(observation):
                return {a['actor']['index'] for a in observation['feasible'][side]['actions']
                        if a['action_id'] == 'block'}

            self.assertEqual(available(obs), {0, 1})
            before = obs['state']['teams'][side]['players'][0]
            obs, *_ = env.step(block(0))
            blocking = obs['state']['teams'][side]['players'][0]
            self.assertTrue(blocking['is_blocking'])
            self.assertEqual(blocking['mobility'], before['mobility'] - 1)
            self.assertEqual(blocking['stamina'], before['stamina'] - 1)
            self.assertEqual(available(obs), {1})
            with self.assertRaises(KernelError):
                env.step(block(0))
            obs, _, _, _, info = env.step(block(1))
            self.assertEqual(info['step_id'], 3)
            self.assertEqual(obs['state']['teams'][side]['players'][0], blocking)
            obs, *_ = env.step(PROCEED)
            self.assertFalse(obs['state']['teams'][side]['players'][0]['is_blocking'])
            obs, *_ = env.step(PROCEED)
            self.assertEqual(available(obs), {0, 1})

    def test_matchup_requires_a_new_target(self):
        with GameEnvironment() as env:
            env.reset(seed=123, config={'rosters': [[None, None], [None, None]], 'max_actions_per_phase': 6})
            obs, *_ = env.step(PROCEED)
            side = obs['decision_side']
            actor = {'side': side, 'index': 0}
            before = obs['state']['teams'][side]['players'][0]
            current = before['matchup_target']
            alternative = {'side': 1 - side, 'index': 1 - current['index']}

            def targets(observation):
                template = next(a for a in observation['feasible'][side]['actions']
                                if a['action_id'] == 'matchup' and a['actor'] == actor)
                return template['parameters'][0]['targets']

            def matchup(target):
                return {'action_id': 'matchup', 'actor': actor, 'parameters': {'target': target}}

            self.assertEqual(targets(obs), [alternative])
            with self.assertRaisesRegex(KernelError, 'Illegal target: target') as error:
                env.step(matchup(current))
            self.assertFalse(error.exception.fatal)
            obs, _, _, _, info = env.step(matchup(alternative))
            after = obs['state']['teams'][side]['players'][0]
            self.assertEqual(info['step_id'], 2)
            self.assertEqual(obs['phase_actions_remaining'], 5)
            self.assertEqual(after['matchup_target'], alternative)
            self.assertEqual(after['mobility'], before['mobility'] - 1)
            self.assertEqual(targets(obs), [current])

            env.reset(seed=123, config={'rosters': [[None], [None]]})
            obs, *_ = env.step(PROCEED)
            side = obs['decision_side']
            self.assertFalse(obs['state']['teams'][side]['players'][0]['feasible_skills']['matchup'])
            self.assertFalse(any(a['action_id'] == 'matchup' for a in obs['feasible'][side]['actions']))

    def test_pending_shot_blocks_basic_and_special_shots_until_resolution(self):
        shots = {'shoot', 'BoardGame.PullUpShotSkill'}
        with GameEnvironment() as env:
            for first in sorted(shots):
                with self.subTest(first=first):
                    obs, _ = env.reset(seed=123, config={'rosters': [['Config/kevin_durant.json']] * 2,
                                                         'include_shot_estimates': True})
                    side = obs['decision_side']
                    actor = {'side': side, 'index': 0}
                    self.assertTrue(shots.issubset(a['action_id'] for a in obs['feasible'][side]['actions']))
                    obs, *_ = env.step({'action_id': first, 'actor': actor})
                    self.assertTrue(obs['state']['teams'][side]['players'][0]['is_shooting'])
                    estimate = obs['state']['teams'][side]['players'][0]['shot_estimate']
                    self.assertAlmostEqual(estimate['expected_points'],
                                           estimate['field_goal_probability'] * estimate['point_value'])
                    self.assertTrue(shots.isdisjoint(a['action_id'] for a in obs['feasible'][side]['actions']))
                    for name in shots:
                        with self.assertRaises(KernelError):
                            env.step({'action_id': name, 'actor': actor})
                    env.step(PROCEED)
                    obs, _, _, _, info = env.step(PROCEED)
                    self.assertEqual(info['step_id'], 3)
                    self.assertFalse(obs['state']['teams'][side]['players'][0]['is_shooting'])
                    self.assertIsNone(obs['state']['teams'][side]['players'][0]['shot_estimate'])

    def test_stop_requires_and_consumes_speed_marker(self):
        with GameEnvironment() as env:
            obs, _ = env.reset(seed=123, config={'rosters': [[None], [None]]})
            side = obs['decision_side']
            actor = {'side': side, 'index': 0}
            stop = {'action_id': 'stop', 'actor': actor}
            self.assertFalse(any(a['action_id'] == 'stop' for a in obs['feasible'][side]['actions']))
            with self.assertRaises(KernelError):
                env.step(stop)
            obs, *_ = env.step({'action_id': 'accelerate', 'actor': actor, 'parameters': {'angle': 0}})
            player = obs['state']['teams'][side]['players'][0]
            self.assertEqual(player['speed_up_angle_rad'], 0)
            self.assertFalse(any(a['action_id'] == 'accelerate' for a in obs['feasible'][side]['actions']))
            with self.assertRaises(KernelError):
                env.step({'action_id': 'accelerate', 'actor': actor, 'parameters': {'angle': 1}})
            self.assertTrue(any(a['action_id'] == 'stop' for a in obs['feasible'][side]['actions']))
            obs, _, _, _, info = env.step(stop)
            stopped = obs['state']['teams'][side]['players'][0]
            self.assertEqual(info['step_id'], 2)
            self.assertIsNone(stopped['speed_up_angle_rad'])
            self.assertEqual(stopped['mobility'], player['mobility'] - 1)
            self.assertTrue(any(a['action_id'] == 'accelerate' for a in obs['feasible'][side]['actions']))
            self.assertFalse(any(a['action_id'] == 'stop' for a in obs['feasible'][side]['actions']))

    def test_screen_angle_and_mobility_cost(self):
        with GameEnvironment() as env:
            obs, _ = env.reset(seed=123, config={'rosters': [[None, None], [None, None]]})
            side = obs['decision_side']
            player = next(p for p in obs['state']['teams'][side]['players'] if not p['has_ball'])
            actor = {'side': side, 'index': player['index']}
            toggle = {'action_id': 'screen', 'actor': actor}
            angle = dict(toggle, parameters={'angle': 1.25})
            invalid = dict(toggle, parameters={'angle': -1})
            encoder = Encoder()
            state, feasible = obs['state'], obs['feasible']
            self.assertFalse((encoder.encode_action(state, feasible, toggle) ==
                              encoder.encode_action(state, feasible, angle)).all())
            with self.assertRaises(KernelError):
                env.step(invalid)
            obs, _, _, _, info = env.step(angle)
            screened = obs['state']['teams'][side]['players'][actor['index']]
            self.assertEqual(info['step_id'], 1)
            self.assertTrue(screened['is_screening'])
            self.assertAlmostEqual(screened['direction_rad'], 1.25)
            self.assertEqual(screened['position'], player['position'])
            self.assertEqual(screened['mobility'], player['mobility'] - 1)
            with self.assertRaises(KernelError):
                env.step(angle)
            obs, *_ = env.step(toggle)
            released = obs['state']['teams'][side]['players'][actor['index']]
            self.assertFalse(released['is_screening'])
            self.assertEqual(released['mobility'], screened['mobility'])
            for _ in range(released['mobility']):
                env.step(toggle)
                obs, *_ = env.step(toggle)
            self.assertFalse(any(a['action_id'] == 'screen' for a in obs['feasible'][side]['actions']))
            with self.assertRaises(KernelError):
                env.step(toggle)

    def test_timed_reward_on_final_second_and_scored_timeout(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            path = Path(directory) / 'shooter.json'
            path.write_text(json.dumps({'Name': 'Shooter', 'Shooting': 100, 'StaminaMax': 50}), encoding='utf-8')
            config = {'rosters': [[str(path)], [str(path)]], 'max_game_seconds': 1,
                      'win_reward_half_life_seconds': 150}
            with GameEnvironment() as env:
                for target, pace, cap in ((1, False, 2000), (1, True, 2000), (11, False, 2000),
                                          (11, True, 2000), (11, True, 3)):
                    with self.subTest(target=target, pace=pace, max_steps=cap):
                        limit = 2 if cap == 3 else 1
                        obs, _ = env.reset(seed=123, config=dict(config, target_score=target,
                            timeout_score_pace_reward=pace, max_steps=cap, max_game_seconds=limit))
                        side = obs['decision_side']
                        self.assertEqual(obs['match_clock']['elapsed_seconds'], 0)
                        for action in ({'action_id': 'shoot', 'actor': {'side': side, 'index': 0}}, PROCEED):
                            obs, rewards, term, trunc, _ = env.step(action)
                            self.assertEqual(obs['match_clock']['elapsed_seconds'], 0)
                            self.assertEqual(rewards, [0, 0])
                            self.assertFalse(term or trunc)
                        obs, rewards, term, trunc, info = env.step(PROCEED)
                        self.assertEqual(obs['match_clock']['elapsed_seconds'], 1)
                        self.assertGreater(obs['state']['score'][side], 0)
                        self.assertEqual(info['acting_side'], 1 - side)
                        if target == 1:
                            self.assertTrue(term)
                            self.assertFalse(trunc)
                            self.assertEqual(info['termination_reason'], 'target_score')
                            self.assertAlmostEqual(rewards[side], math.exp(-math.log(2) / 150))
                            self.assertEqual(rewards[1 - side], -rewards[side])
                        else:
                            self.assertFalse(term)
                            self.assertTrue(trunc)
                            self.assertEqual(info['termination_reason'], 'max_steps' if cap == 3 else 'max_game_seconds')
                            if pace and cap != 3:
                                effective_time = 11 / obs['state']['score'][side]
                                self.assertAlmostEqual(rewards[side], 2 ** (-effective_time / 150))
                                self.assertEqual(rewards[1 - side], -rewards[side])
                            else:
                                self.assertEqual(rewards, [0, 0])

    def test_pace_reward_is_zero_on_tied_clock_timeout(self):
        config = {'rosters': [[None], [None]], 'max_game_seconds': 1, 'target_score': 11,
                  'win_reward_half_life_seconds': 150, 'timeout_score_pace_reward': True}
        with GameEnvironment() as env:
            env.reset(seed=123, config=config)
            env.step(PROCEED)
            obs, rewards, term, trunc, info = env.step(PROCEED)
            self.assertEqual(obs['state']['score'], [0, 0])
            self.assertEqual(rewards, [0, 0])
            self.assertFalse(term)
            self.assertTrue(trunc)
            self.assertEqual(info['termination_reason'], 'max_game_seconds')

    def test_race_to_11_clock_at_300_seconds_across_possessions(self):
        config = {'rosters': [[None], [None]], 'max_game_seconds': 300,
                  'max_steps': 6000, 'target_score': 11, 'win_reward_half_life_seconds': 150}
        with GameEnvironment() as env:
            env.reset(seed=123, config=config)
            for step in range(1, 601):
                obs, rewards, term, trunc, info = env.step(PROCEED)
                self.assertEqual(obs['match_clock']['elapsed_seconds'], step // 2)
                self.assertEqual(rewards, [0, 0])
                self.assertFalse(term)
                self.assertEqual(trunc, step == 600)
            self.assertEqual(info['termination_reason'], 'max_game_seconds')

    def test_console_and_bridge_execute_identically(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            # Match the fixed training setup explicitly in the interactive console.
            inputs = ['1', '1'] + [''] * 7 + ['4', '0', '0'] + [
                'accelerate 0 0', 'move 0 2', 'proceed', 'focus 0 BoxOut on', 'proceed', 'exit']
            console = subprocess.run(['dotnet', str(DLL), '--seed', '123'],
                input='\n'.join(inputs) + '\n', text=True, encoding='utf-8',
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=directory, timeout=20,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.assertEqual(console.returncode, 0, console.stdout + console.stderr)
            expected = json.loads((Path(directory) / 'game_state.json').read_text(encoding='utf-8'))
            expected.pop('snapshot_id')
            with GameEnvironment() as env:
                obs, _ = env.reset(seed=123, config={'rosters': [[None], [None]]})
                actor = {'side': obs['decision_side'], 'index': 0}
                env.step({'action_id': 'accelerate', 'actor': actor, 'parameters': {'angle': 0}})
                env.step({'action_id': 'move', 'actor': actor, 'parameters': {'dist': 2}})
                obs, *_ = env.step(PROCEED)
                obs, *_ = env.step({'action_id': 'proceed', 'actor': None, 'parameters': {
                    'defense_foci': [{'side': obs['decision_side'], 'index': 0,
                                      'Mark': True, 'BoxOut': True, 'Help': False, 'Gamble': False}]}})
                self.assertEqual(stable(obs)['state'], expected)

    def test_custom_pass_and_encoder(self):
        curry = 'Config/stephen_curry.json'
        with GameEnvironment() as env:
            obs, _ = env.reset(seed=123, config={'rosters': [[curry, None], [curry, None]]})
            side = obs['decision_side']
            action = {'action_id': 'BoardGame.PocketPassSkill', 'actor': {'side': side, 'index': 0},
                      'parameters': {'j': {'side': side, 'index': 1}}}
            encoder = Encoder()
            self.assertEqual(encoder.encode_action(obs['state'], obs['feasible'], action).shape, (104,))
            obs, *_ = env.step(action)
            player = obs['state']['teams'][side]['players'][0]
            self.assertTrue(player['is_passing'])
            self.assertEqual(player['pass_target'], {'side': side, 'index': 1})
            self.assertEqual(encoder.encode(obs['state'], obs['feasible'])['state_flat'].shape, (2784,))
            env.step(PROCEED)
            obs, *_ = env.step(PROCEED)
            self.assertIn('throws a pocket pass', env.recent_logs)
            self.assertFalse(obs['state']['teams'][side]['players'][0]['is_passing'])

    def test_parallel_processes_are_independent(self):
        with GameEnvironment() as a, GameEnvironment() as b:
            first, _ = a.reset(seed=123)
            second, _ = b.reset(seed=123)
            a.step(PROCEED)
            a.step(PROCEED)
            a.reset(seed=456)
            obs, _, _, _, info = b.step(PROCEED)
            self.assertEqual(info['step_id'], 1)
            self.assertEqual(obs['decision_side'], 1 - second['decision_side'])
            self.assertEqual(stable(first), stable(second))

    def test_random_rollouts_and_snapshot_consistency(self):
        config = json.loads((TRAINING_ROOT / 'examples/training_config.json').read_text())
        config['max_steps'] = 100
        encoder = Encoder()
        with GameEnvironment() as env:
            for seed in (7, 8):
                obs, _ = env.reset(seed=seed, config=config)
                rng = random.Random(seed)
                for _ in range(100):
                    encoder.encode(obs['state'], obs['feasible'])
                    action = choose_action(obs, rng)
                    encoder.encode_action(obs['state'], obs['feasible'], action)
                    obs, _, term, trunc, _ = env.step(action)
                    if term or trunc:
                        break
                self.assertTrue(term or trunc)

    def test_bad_config_fails_without_hanging(self):
        with GameEnvironment() as env:
            with self.assertRaises(KernelError):
                env.reset(seed=1, config={'rosters': [[], []]})
            obs, _ = env.reset(seed=1, config={'rosters': [[None], [None]]})
            self.assertEqual(obs['phase'], 'action')

    def test_timeout_closes_process(self):
        command = [sys.executable, '-c', 'import time; time.sleep(10)']
        with GameEnvironment(command=command, timeout=0.1) as env:
            with self.assertRaises(KernelError):
                env.reset(seed=1)
            self.assertIsNone(env._process)


if __name__ == '__main__':
    unittest.main()
