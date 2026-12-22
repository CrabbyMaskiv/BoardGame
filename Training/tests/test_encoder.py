import copy
import math
from pathlib import Path
import unittest
import numpy as np
from encoder import Encoder, STATE_KEYS, encode_observation_state

from tests.paths import FIXTURES


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.encoder = Encoder()
        self.state, self.feasible = self.encoder.load(FIXTURES / 'side_b')

    def test_shapes_and_normalization(self):
        arrays = self.encoder.encode(self.state, self.feasible)
        self.assertEqual(arrays['state_flat'].shape, (2014,))
        self.assertEqual(arrays['player_features'].shape, (10, 30))
        np.testing.assert_array_equal(arrays['player_mask'], [1,0,0,0,0,1,1,0,0,0])
        self.assertAlmostEqual(float(arrays['player_features'][5,0]), 1.234567/46)
        self.assertTrue(all(value.dtype == np.float32 for value in arrays.values()))
        self.assertTrue(all(np.isfinite(value).all() for value in arrays.values()))
        np.testing.assert_array_equal(arrays['state_flat'], np.concatenate([arrays[k].ravel() for k in STATE_KEYS]))

    def test_relations_swap_with_perspective(self):
        arrays = self.encoder.encode(self.state, self.feasible)
        self.assertEqual(arrays['relations'][0,6,0], 1)  # B0 guards A1
        self.assertEqual(arrays['relations'][5,6,1], 1)  # A0 passes to A1
        state, feasible = self.encoder.load(FIXTURES / 'side_a')
        arrays = self.encoder.encode(state, feasible)
        self.assertEqual(arrays['relations'][5,1,0], 1)
        self.assertEqual(arrays['relations'][0,1,1], 1)

    def test_buff_null_and_zero_differ(self):
        arrays = self.encoder.encode(self.state, self.feasible)
        streak = self.encoder.buff_ids.index('BoardGame.Buffs.StreakShooterBuff')
        timed = self.encoder.buff_slots.index('BoardGame.Buffs.PocketPassCatchBuff:2')
        np.testing.assert_array_equal(arrays['buffs'][6,streak], [1,0])
        np.testing.assert_allclose(arrays['buffs'][6,timed], [1,1])

    def test_action_mask_and_bounds(self):
        arrays = self.encoder.encode(self.state, self.feasible)
        move = self.encoder.action_ids.index('move')
        proceed = self.encoder.action_ids.index('proceed')
        self.assertEqual(arrays['action_mask'][0,move], 1)
        self.assertEqual(arrays['action_mask'][1].sum(), 0)
        self.assertEqual(arrays['action_mask'][5,proceed], 1)
        np.testing.assert_allclose(arrays['parameter_bounds'][0,move,1], [-0.1,0.1,1,1])
        matchup = self.encoder.action_ids.index('matchup')
        np.testing.assert_array_equal(arrays['target_mask'][0,matchup], [0,0,0,0,0,1,1,0,0,0])

    def test_continuous_action_and_proceed(self):
        action = {'action_id':'move', 'actor':{'side':1,'index':0},
                  'parameters':{'dist':2.5,'r':0.03,'angle':1.2}}
        vector = self.encoder.encode_action(self.state, self.feasible, action)
        self.assertEqual(vector.shape, (104,))
        np.testing.assert_allclose(vector[65:69], [2.5/20,0.3,math.sin(1.2),math.cos(1.2)])
        vector = self.encoder.encode_action(self.state, self.feasible, {'action_id':'proceed','actor':None})
        self.assertEqual(vector[48+5], 1)
        self.assertEqual(vector[54+10], 1)

    def test_rotation_uses_possession_even_on_defensive_turns(self):
        # The fixture has B acting while A has possession. Swap all references and rotate the court.
        def swap(value):
            if isinstance(value, list):
                return [swap(x) for x in value]
            if isinstance(value, dict):
                return {k: 1-v if k in ('side', 'current_offense_side', 'current_turn_side') else swap(v)
                        for k, v in value.items()}
            return value

        self.state['teams'][0]['players'][0]['speed_up_angle_rad'] = 0.7
        self.state['score'] = [5, 2]
        state, feasible = swap(self.state), swap(self.feasible)
        state['score'].reverse()
        for team in state['teams']:
            for p in team['players']:
                if not p:
                    continue
                for axis in ('x', 'y'):
                    p['position'][axis] *= -1
                for k in ('direction_rad', 'speed_up_angle_rad'):
                    if p[k] is not None:
                        p[k] = (p[k] + math.pi) % math.tau
        move = dict(action_id='move', actor=dict(side=1, index=0), parameters=dict(dist=2.5, r=-.03, angle=4.2))
        turned = swap(move)
        turned['parameters']['angle'] -= math.pi
        before = copy.deepcopy((state, feasible, turned))
        for relative in (False, True):
            def vectors(s, f, action):
                obs = dict(state=s, feasible=f)
                return (encode_observation_state(obs, self.encoder, uses_basket_relative=relative),
                        self.encoder.encode_action(s, f, action, uses_basket_relative=relative))
            x, u = vectors(self.state, self.feasible, move)
            y, v = vectors(state, feasible, turned)
            np.testing.assert_allclose(x, y, atol=1e-6)
            np.testing.assert_allclose(u, v, atol=1e-6)
        self.assertEqual((state, feasible, turned), before)

    def test_basket_distances_and_actor_relative_angles(self):
        # B0 acts on defense while A attacks the positive-x basket.
        teams = {t['side']: t for t in self.state['teams']}
        player = teams[1]['players'][0]
        player['position'] = {'x': 40.75, 'y': -3}
        teams[0]['players'][0]['position'] = {'x': 36.75, 'y': 3}
        obs = {'state': self.state, 'feasible': self.feasible}
        state = encode_observation_state(obs, self.encoder, uses_basket_relative=True)
        np.testing.assert_array_equal(state[:-10], encode_observation_state(obs, self.encoder))
        np.testing.assert_allclose(state[[-10, -5]], [3/92, 5/92])
        np.testing.assert_array_equal(state[-9:-5], 0)
        move = {'action_id': 'move', 'actor': {'side': 1, 'index': 0},
                'parameters': {'dist': 1, 'r': 0, 'angle': 0}}

        def encode(action):
            vector = self.encoder.encode_action(self.state, self.feasible, action, uses_basket_relative=True)
            np.testing.assert_array_equal(vector[:-2], self.encoder.encode_action(self.state, self.feasible, action))
            return vector[-2:]

        for angle, expected in [(0, [-1, 0]), (math.pi/2, [0, 1]), (math.pi, [1, 0])]:
            move['parameters']['angle'] = angle
            np.testing.assert_allclose(encode(move), expected, atol=1e-6)
        np.testing.assert_array_equal(encode({'action_id': 'proceed', 'actor': None}), [0, 0])
        for doc in [self.state, *self.feasible]:
            doc['current_offense_side'] = 1
        player['position'] = {'x': 0, 'y': 0}
        np.testing.assert_allclose(encode(move), [0, 1], atol=1e-6)
        player['position']['x'] = -40.75
        np.testing.assert_array_equal(encode(move), [0, 0])

    def test_target_and_focus(self):
        action = {'action_id':'matchup','actor':{'side':1,'index':0},
                  'parameters':{'target':{'side':0,'index':1}}}
        vector = self.encoder.encode_action(self.state, self.feasible, action)
        self.assertEqual(vector[54+6], 1)
        focus = {'action_id':'focus','actor':{'side':1,'index':0},
                 'parameters':{'focus':'BoxOut','enabled':False}}
        vector = self.encoder.encode_action(self.state, self.feasible, focus)
        self.assertEqual(vector[74], 1)
        np.testing.assert_array_equal(vector[77:79], [0,1])
        focus['parameters']['enabled'] = 'off'
        with self.assertRaises(ValueError):
            self.encoder.encode_action(self.state, self.feasible, focus)

    def test_candidate_matrix_preserves_order_and_validates_every_row(self):
        move = {'action_id': 'move', 'actor': {'side': 1, 'index': 0},
                'parameters': {'dist': 2.5, 'r': 0.03, 'angle': 1.2}}
        proceed = {'action_id': 'proceed', 'actor': None}
        actions = [move, proceed, move]
        for relative in (False, True):
            matrix = self.encoder.encode_actions(self.state, self.feasible, actions,
                                                 uses_basket_relative=relative)
            self.assertEqual(matrix.shape, (3, 104 + 2 * relative))
            self.assertTrue(matrix.flags.c_contiguous)
            self.assertEqual(matrix.dtype, np.float32)
            for row, action in zip(matrix, actions, strict=True):
                expected = self.encoder.encode_action(self.state, self.feasible, action,
                                                      uses_basket_relative=relative)
                np.testing.assert_array_equal(row, expected)
        with self.assertRaisesRegex(ValueError, 'Missing parameter'):
            self.encoder.encode_actions(self.state, self.feasible, [proceed, dict(move, parameters={})])

    def test_invalid_action_parameters(self):
        base = {'action_id':'move','actor':{'side':1,'index':0},
                'parameters':{'dist':2.5,'r':0.03,'angle':1.2}}
        for params in [{'dist':0,'r':0,'angle':1}, {'dist':2,'r':0.2,'angle':1},
                       {'dist':2,'r':0}, {'dist':float('nan'),'r':0,'angle':1},
                       {'dist':2,'r':0,'angle':1,'extra':5}]:
            action = copy.deepcopy(base)
            action['parameters'] = params
            with self.assertRaises(ValueError):
                self.encoder.encode_action(self.state, self.feasible, action)
        base['actor']['side'] = 0
        with self.assertRaises(ValueError):
            self.encoder.encode_action(self.state, self.feasible, base)

    def test_mismatched_snapshot_rejected(self):
        self.feasible[0]['snapshot_id'] = 'stale'
        with self.assertRaisesRegex(ValueError, 'Snapshot IDs'):
            self.encoder.encode(self.state, self.feasible)

    def test_same_type_buffs_aggregate_without_changing_singletons(self):
        buffs = self.state['teams'][0]['players'][1]['buffs']
        entangle = 'BoardGame.Buffs.EntangleBuff'
        timed = 'BoardGame.Buffs.PocketPassCatchBuff'
        streak = 'BoardGame.Buffs.StreakShooterBuff'
        buffs.extend([
            {'type': entangle, 'stacks': None, 'turns_left': None},
            {'type': entangle, 'stacks': None, 'turns_left': None},
            {'type': timed, 'stacks': None, 'turns_left': 1},
            {'type': streak, 'stacks': 2, 'turns_left': None},
        ])
        arrays = self.encoder.encode(self.state, self.feasible)
        self.assertEqual(arrays['state_flat'].shape, (2014,))
        for name, expected in [(entangle, [2, 2]), (timed, [1, 1]),
                               (timed + ':2', [1, 1]), (streak, [2, 2])]:
            np.testing.assert_allclose(arrays['buffs'][6, self.encoder.buff_slots.index(name)], expected)
        buffs.reverse()
        np.testing.assert_array_equal(self.encoder.encode(self.state, self.feasible)['state_flat'], arrays['state_flat'])

    def test_activation_and_temporary_discount(self):
        player = self.state['teams'][0]['players'][1]
        name = 'BoardGame.Buffs.MatchupDiscountBuff'
        catch = 'BoardGame.Buffs.CatchAndShootBuff'
        player['buffs'] = [dict(type=name, stacks=None, turns_left=t, active_count=1) for t in (None, 1, 1)]
        player['buffs'].append(dict(type=catch, stacks=None, turns_left=None, active_count=0))
        buffs = self.encoder.encode(self.state, self.feasible)['buffs']
        self.assertEqual(buffs.shape, (10, 29, 2))
        for key, expected in [(name, [1, 1]), (name + ':temporary', [2, 2]), (catch, [1, 0])]:
            np.testing.assert_array_equal(buffs[6, self.encoder.buff_slots.index(key)], expected)

    def test_unknown_buff_rejected(self):
        self.state['teams'][0]['players'][1]['buffs'].append({'type': 'NewBuff'})
        with self.assertRaisesRegex(ValueError, 'Unknown vocabulary'):
            self.encoder.encode(self.state, self.feasible)

    def test_invalid_reference_and_roster_rejected(self):
        self.state['teams'][1]['players'][0]['matchup_target']['index'] = 4
        with self.assertRaisesRegex(ValueError, 'empty player'):
            self.encoder.encode(self.state, self.feasible)
        self.state['teams'][0]['players'] += [None]*5
        with self.assertRaisesRegex(ValueError, 'Roster exceeds'):
            self.encoder.encode(self.state, self.feasible)


if __name__ == '__main__':
    unittest.main()
