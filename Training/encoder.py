"""Versioned JSON -> NumPy float32 tensors; torch is an optional consumer."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from focus_plan import current_plan, validate_plan, FOCI

COURT_FRAME = 'offense_positive_x_v1'


def _court_sign(state):
    """Rotate both teams together, including when the defense is choosing an action."""
    return 1 if state['current_offense_side'] == 0 else -1


PLAYER_FEATURES = [
    'x/46', 'y/25', 'direction_sin', 'direction_cos', 'mobility/5',
    'max_mobility/5', 'stamina/100', 'stamina_max/100', 'stamina_fraction',
    'has_ball', 'has_moved_this_turn', 'is_shooting', 'is_passing', 'is_blocking',
    'is_screening', 'has_speed_up', 'speed_up_sin', 'speed_up_cos', 'off_balance/5',
    'shooting/10', 'vertical/10', 'lateral/10', 'physicality/10', 'handling/10',
    'speed/10', 'focus_Mark', 'focus_BoxOut', 'focus_Help', 'focus_Gamble', 'is_own',
]
GLOBAL_FEATURES = ['own_score/100', 'opponent_score/100', 'own_is_offense', 'shot_clock/24']
MATCH_CLOCK_FEATURES = ('match_elapsed_seconds/300', 'match_remaining_seconds/300', 'match_steps_remaining/6000')
PHASE_BUDGET_FEATURE = 'phase_actions_remaining/6'
SHOT_CLOCK_URGENCY_FEATURE = '1/(shot_clock+1)'
BASKET_RELATIVE_FEATURES = ('attacked_basket_distance/92', 'sin(angle-bearing)', 'cos(angle-bearing)')


def _to_basket(state, player):
    # MatchManager.GetBasketPosition uses the same attacking basket for both teams.
    basket_x = 40.75 * _court_sign(state)
    position = player['position']
    return basket_x - position['x'], -position['y']

PARAMETERS = ['dist', 'r', 'angle', 'j', 'target', 'defender', 'focus', 'enabled', 'defense_foci']
CONTINUOUS = ['dist', 'r', 'angle']
STATE_KEYS = ['global_features', 'player_features', 'player_mask', 'relations', 'skills', 'buffs']


def read_json(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return json.load(stream)


class Encoder:
    def __init__(self, vocabulary=None):
        self.vocabulary = read_json(vocabulary or Path(__file__).with_name('vocabulary.json'))
        self.n = self.vocabulary['max_players_per_team']
        self.skill_ids = self.vocabulary['skills']
        self.buff_ids = self.vocabulary['buffs']
        self.buff_slots = self.buff_ids + self.vocabulary['extra_buff_slots']
        legacy = dict(self.vocabulary, encoding_version=2)
        del legacy['extra_buff_slots']
        self.legacy_fingerprint = hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest()
        self.action_ids = self.skill_ids + self.vocabulary['control_actions']
        self.foci = self.vocabulary['defense_foci']
        self.fingerprint = hashlib.sha256(json.dumps(self.vocabulary, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _index(values, value):
        try:
            return values.index(value)
        except ValueError as error:
            raise ValueError(f'Unknown vocabulary entry: {value!r}; update vocabulary/version explicitly') from error

    def _slot(self, reference, perspective):
        side, index = reference['side'], reference['index']
        if type(side) is not int or side not in (0, 1) or type(index) is not int or not 0 <= index < self.n:
            raise ValueError(f'Invalid player reference: {reference}')
        return (0 if side == perspective else self.n) + index

    def load(self, directory):
        directory = Path(directory)
        state = read_json(directory / 'game_state.json')
        feasible = [read_json(directory / f'feasible_skills_{side}.json') for side in ('A', 'B')]
        self._check_bundle(state, feasible)
        return state, feasible

    def _check_bundle(self, state, feasible):
        if len(feasible) != 2:
            raise ValueError('Both feasible skill files are required')
        documents = [state, *feasible]
        if any(doc['schema_version'] != self.vocabulary['schema_version'] for doc in documents):
            raise ValueError('Unsupported schema_version')
        ids = [doc.get('snapshot_id') for doc in documents]
        if not ids[0] or any(value != ids[0] for value in ids):
            raise ValueError('Snapshot IDs differ or are missing; reload all three files')
        if state['current_turn_side'] not in (0, 1) or state['current_offense_side'] not in (0, 1):
            raise ValueError('Invalid side')
        if sorted(doc['side'] for doc in feasible) != [0, 1]:
            raise ValueError('Expected one feasible file per side')
        for doc in feasible:
            if any(doc[key] != state[key] for key in ('current_turn_side', 'current_offense_side')):
                raise ValueError('Inconsistent turn/offense metadata')
            active = doc['side'] == state['current_turn_side']
            if doc['is_current_turn'] != active or (not active and doc['actions']):
                raise ValueError('Waiting side must not expose executable actions')

    def encode(self, state, feasible):
        self._check_bundle(state, feasible)
        own = state['current_turn_side']
        sign = _court_sign(state)
        n, k, b, a = self.n, len(self.skill_ids), len(self.buff_slots), len(self.action_ids)
        zeros = lambda *shape: np.zeros(shape, dtype=np.float32)
        result = {
            'global_features': np.array([state['score'][own]/100, state['score'][1-own]/100,
                own == state['current_offense_side'], state['shot_clock']/24], dtype=np.float32),
            'player_features': zeros(2*n, len(PLAYER_FEATURES)), 'player_mask': zeros(2*n),
            'relations': zeros(2*n, 2*n, 2), 'skills': zeros(2*n, k, 2), 'buffs': zeros(2*n, b, 2),
            'action_mask': zeros(n+1, a), 'target_mask': zeros(n+1, a, 2*n),
            'parameter_mask': zeros(n+1, a, len(PARAMETERS)),
            'parameter_required': zeros(n+1, a, len(PARAMETERS)),
            'parameter_bounds': zeros(n+1, a, len(CONTINUOUS), 4),
            'focus_options': zeros(n+1, a, len(self.foci)),
        }
        if sorted(team['side'] for team in state['teams']) != [0, 1]:
            raise ValueError('Expected two distinct teams')
        players = []
        for team in state['teams']:
            if len(team['players']) > n:
                raise ValueError(f'Roster exceeds {n}; change vocabulary/version explicitly')
            for index, player in enumerate(team['players']):
                if player is None:
                    continue
                if player['side'] != team['side'] or player['index'] != index:
                    raise ValueError('Player identity does not match roster slot')
                slot = self._slot(player, own)
                players.append((slot, player))
                result['player_mask'][slot] = 1
        for slot, p in players:
            angle, speed = p['direction_rad'], p['speed_up_angle_rad']
            values = [sign*p['position']['x']/46, sign*p['position']['y']/25,
                sign*math.sin(angle), sign*math.cos(angle),
                p['mobility']/5, p['max_mobility']/5, p['stamina']/100, p['stamina_max']/100,
                p['stamina']/p['stamina_max'] if p['stamina_max'] else 0]
            values += [p[key] for key in ['has_ball', 'has_moved_this_turn', 'is_shooting',
                'is_passing', 'is_blocking', 'is_screening']]
            values += [speed is not None, sign*math.sin(speed) if speed is not None else 0,
                sign*math.cos(speed) if speed is not None else 0, p['off_balance']/5]
            values += [p['abilities'][key]/10 for key in ['shooting', 'vertical', 'lateral', 'physicality', 'handling', 'speed']]
            for focus in p['defense_foci']:
                self._index(self.foci, focus)
            values += [focus in p['defense_foci'] for focus in self.foci] + [p['side'] == own]
            result['player_features'][slot] = values
            for relation, key in enumerate(['matchup_target', 'pass_target']):
                if p[key] is not None:
                    target = self._slot(p[key], own)
                    if not result['player_mask'][target]:
                        raise ValueError('Relationship points to an empty player slot')
                    result['relations'][slot, target, relation] = 1
            for group in ['feasible_skills', 'custom_skills']:
                for skill, available in p[group].items():
                    result['skills'][slot, self._index(self.skill_ids, skill)] = [1, available]
            for buff in p['buffs']:
                name, turns = buff['type'], buff.get('turns_left')
                if name == 'BoardGame.Buffs.MatchupDiscountBuff' and turns is not None:
                    name += ':temporary'
                elif name == 'BoardGame.Buffs.PocketPassCatchBuff' and turns == 2:
                    name += ':2'
                index = self._index(self.buff_slots, name)
                # Earlier snapshots only recorded stacks and attachment.
                count = buff.get('active_count', buff['stacks'] if buff['stacks'] is not None else 1)
                result['buffs'][slot, index, 0] += 1
                result['buffs'][slot, index, 1] += count
        active = next(doc for doc in feasible if doc['side'] == own)
        seen_actions = set()
        for action in active['actions']:
            actor = n if action['actor'] is None else self._slot(action['actor'], own)
            if action['actor'] is not None and (actor >= n or not result['player_mask'][actor]):
                raise ValueError('Action actor is not a present own player')
            if (action['action_id'] == 'proceed') != (action['actor'] is None):
                raise ValueError('Only proceed has no actor')
            aid = self._index(self.action_ids, action['action_id'])
            if (actor, aid) in seen_actions:
                raise ValueError('Duplicate action template')
            seen_actions.add((actor, aid))
            result['action_mask'][actor, aid] = 1
            for param in action['parameters']:
                pid = self._index(PARAMETERS, param['name'])
                result['parameter_mask'][actor, aid, pid] = 1
                result['parameter_required'][actor, aid, pid] = not param['optional']
                if param['kind'] == 'focus_plan':
                    continue
                elif param['kind'] == 'continuous':
                    cid = self._index(CONTINUOUS, param['name'])
                    result['parameter_bounds'][actor, aid, cid] = [param['min'], param['max'],
                        param['min_inclusive'], param['max_inclusive']]
                elif param['kind'] == 'player':
                    for target in param['targets']:
                        target_slot = self._slot(target, own)
                        if not result['player_mask'][target_slot]:
                            raise ValueError('Action target is an empty player slot')
                        result['target_mask'][actor, aid, target_slot] = 1
                elif param['kind'] == 'enum' and param['name'] == 'focus':
                    for focus in param['values']:
                        result['focus_options'][actor, aid, self._index(self.foci, focus)] = 1
                elif param['kind'] != 'boolean' or param['name'] != 'enabled':
                    raise ValueError(f'Unsupported parameter: {param}')
        result['state_flat'] = np.concatenate([result[key].ravel() for key in STATE_KEYS])
        if any(not np.isfinite(value).all() for value in result.values()):
            raise ValueError('Non-finite encoded value')
        return result

    def basket_distances(self, state):
        distances = np.zeros(2 * self.n, dtype=np.float32)
        for team in state['teams']:
            for player in team['players']:
                if player is not None:
                    slot = self._slot(player, state['current_turn_side'])
                    distances[slot] = math.hypot(*_to_basket(state, player)) / 92
        return distances

    def encode_action(self, state, feasible, action, *, uses_basket_relative=False):
        """Encode a concrete action, not a template. All supplied params are validated."""
        return self.encode_actions(state, feasible, [action], uses_basket_relative=uses_basket_relative)[0]

    def encode_actions(self, state, feasible, actions, *, uses_basket_relative=False):
        """Validate one snapshot and fill a contiguous candidate matrix in input order."""
        self._check_bundle(state, feasible)
        own = state['current_turn_side']
        active = next(doc for doc in feasible if doc['side'] == own)
        templates = {}
        for template in active['actions']:
            actor = template['actor']
            slot = None if actor is None else self._slot(actor, own)
            templates.setdefault((template['action_id'], slot), template)

        widths = (len(self.action_ids), self.n+1, 2*self.n+1, 4, 4, len(self.foci), 2, 5*self.n)
        matrix = np.zeros((len(actions), sum(widths) + (2 if uses_basket_relative else 0)), np.float32)
        columns = np.split(matrix, np.cumsum(widths), axis=1)
        for action, fields in zip(actions, zip(*columns), strict=True):
            actor = action.get('actor')
            slot = None if actor is None else self._slot(actor, own)
            template = templates.get((action['action_id'], slot))
            if template is None or template['actor'] != actor:
                raise ValueError('Action is not in the current feasible templates')
            self._fill_action(state, own, template, action, fields)
        return matrix

    def _fill_action(self, state, own, template, action, fields):
        params = action.get('parameters', {})
        if set(params) - {p['name'] for p in template['parameters']}:
            raise ValueError('Unexpected action parameter')
        aid, actor, target, continuous, mask, focus, enabled, plan_fields, direction = fields
        team_focus = plan_fields.reshape(self.n, 5)
        aid[self._index(self.action_ids, action['action_id'])] = 1
        actor[self.n if template['actor'] is None else self._slot(template['actor'], own)] = 1
        target[-1] = 1
        for p in template['parameters']:
            name = p['name']
            if p['kind'] == 'focus_plan':
                plan = validate_plan(params.get(name, current_plan(state, p)), p)
                for entry in plan:
                    slot = self._slot(entry, own)
                    if slot >= self.n:
                        raise ValueError('Focus plan must refer to own defenders')
                    team_focus[slot] = [1] + [entry[f] for f in FOCI]
                continue
            if name not in params:
                if not p['optional']:
                    raise ValueError(f'Missing parameter: {name}')
                continue  # explicit omission mask; engine's default semantics apply
            value = params[name]
            if p['kind'] == 'continuous':
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError(f'Invalid numeric parameter: {name}')
                if (value < p['min'] or value > p['max'] or
                    (value == p['min'] and not p['min_inclusive']) or
                    (value == p['max'] and not p['max_inclusive'])):
                    raise ValueError(f'Parameter outside template bounds: {name}')
                if name == 'angle':
                    # Only absolute directions rotate. Relative bearings below use two world angles.
                    sign = _court_sign(state)
                    continuous[2:] = [sign*math.sin(value), sign*math.cos(value)]
                    mask[2:] = 1
                else:
                    index = self._index(['dist', 'r'], name)
                    continuous[index] = value / [20, 0.1][index]
                    mask[index] = 1
            elif p['kind'] == 'player':
                if value not in p['targets']:
                    raise ValueError(f'Illegal target: {value}')
                target[:] = 0
                target[self._slot(value, own)] = 1
            elif p['kind'] == 'enum':
                if value not in p['values']:
                    raise ValueError('Illegal focus option')
                focus[self._index(self.foci, value)] = 1
            elif p['kind'] == 'boolean':
                if type(value) is not bool:
                    raise ValueError('enabled must be a boolean')
                enabled[:] = [value, 1]
        if direction.size and 'angle' in params:
            ref = template['actor']
            team = next(t for t in state['teams'] if t['side'] == ref['side'])
            dx, dy = _to_basket(state, team['players'][ref['index']])
            # At the basket the bearing is undefined. Use the same neutral pair as an omitted angle.
            if dx or dy:
                angle = params['angle'] - math.atan2(dy, dx)
                direction[:] = math.sin(angle), math.cos(angle)

    def metadata(self, state, arrays):
        offset = 0
        slices = {}
        for key in STATE_KEYS:
            size = arrays[key].size
            slices[key] = [offset, offset+size]
            offset += size
        return {'encoding_version': self.vocabulary['encoding_version'], 'vocabulary_sha256': self.fingerprint,
            'court_frame': COURT_FRAME,
            'snapshot_id': state['snapshot_id'], 'perspective_side': state['current_turn_side'],
            'shapes': {key: list(value.shape) for key, value in arrays.items()},
            'state_flat_slices': slices, 'global_feature_names': GLOBAL_FEATURES,
            'player_feature_names': PLAYER_FEATURES, 'relation_names': ['matchup', 'pass_target'],
            'skill_channels': ['owned', 'feasible_without_turn_gate'],
            'buff_slots': self.buff_slots, 'buff_channels': ['instance_count', 'active_count'],
            'parameter_names': PARAMETERS, 'continuous_parameter_names': CONTINUOUS,
            'bounds_channels': ['min', 'max', 'min_inclusive', 'max_inclusive'],
            'action_vector_order': ['action_one_hot', 'own_actor_or_none_one_hot',
                'relative_target_or_none_one_hot', 'dist/20,r/0.1,sin_angle,cos_angle',
                'continuous_present_mask', 'focus_one_hot', 'enabled,enabled_present',
                'team_focus[5,5]: present,Mark,BoxOut,Help,Gamble'],
            'vocabulary': self.vocabulary}


def to_torch(arrays):
    import torch
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


def observation_options(model):
    """Keep optional observations consistent across training and inference."""
    return {name: getattr(model, name, False) for name in
            ('uses_match_clock', 'uses_phase_budget', 'uses_shot_clock_urgency', 'uses_basket_relative')}


def encode_observation_state(observation, encoder, *, uses_match_clock=False, uses_phase_budget=False,
                             uses_shot_clock_urgency=False, uses_basket_relative=False):
    vector = encoder.encode(observation['state'], observation['feasible'])['state_flat']
    features = []
    if uses_match_clock:
        clock = observation.get('match_clock')
        if clock is None or clock['limit_seconds'] is None:
            raise ValueError('This model needs max_game_seconds in the environment config')
        elapsed = clock['elapsed_seconds']
        features.extend([elapsed / 300, (clock['limit_seconds'] - elapsed) / 300,
                         clock['steps_remaining'] / 6000])
    if uses_phase_budget:
        remaining = observation.get('phase_actions_remaining')
        if remaining is None:
            raise ValueError('This model needs max_actions_per_phase in the environment config')
        features.append(remaining / 6)
    if uses_shot_clock_urgency:
        features.append(1.0 / (observation['state']['shot_clock'] + 1))
    if uses_basket_relative:
        features.extend(encoder.basket_distances(observation['state']))
    return np.concatenate((vector, np.asarray(features, dtype=np.float32))) if features else vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output .npz archive')
    parser.add_argument('--action', type=Path, help='Optional concrete action JSON')
    parser.add_argument('--vocabulary', type=Path)
    args = parser.parse_args()
    encoder = Encoder(args.vocabulary)
    state, feasible = encoder.load(args.input_dir)
    arrays = encoder.encode(state, feasible)
    if args.action:
        arrays['action'] = encoder.encode_action(state, feasible, read_json(args.action))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    args.output.with_suffix('.metadata.json').write_text(
        json.dumps(encoder.metadata(state, arrays), ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: list(value.shape) for key, value in arrays.items()}))


if __name__ == '__main__':
    main()
