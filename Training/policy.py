"""Generate legal concrete candidates and select the highest neural Q score."""
from itertools import product
import json

import torch

from action_sampling import parse_sample_budget, playable_templates, product_samples, sample_continuous
from encoder import Encoder, encode_observation_state, observation_options
from focus_plan import candidate_plans
from model import candidate_scores


def _parameter_sets(specs, base, rng, samples, spin_arc, attack_left):
    continuous = [s for s in specs if s['kind'] == 'continuous']
    if samples == 'product' and continuous:
        for params in product_samples(continuous, rng, spin_arc, attack_left=attack_left):
            yield base | params
        return
    for _ in range(samples if continuous else 1):
        params = base.copy()
        for spec in continuous:
            params[spec['name']] = sample_continuous(spec, rng, spin_arc, attack_left=attack_left)
        yield params.copy()
        for spec in reversed(specs):
            if not spec['optional']:
                break
            params.pop(spec['name'])
            yield params.copy()


def candidate_actions(observation, rng, continuous_samples=2):
    continuous_samples = parse_sample_budget(continuous_samples)
    side = observation['decision_side']
    if side is None:
        raise ValueError('Cannot choose an action after the episode has ended')
    attack_left = observation['state'].get('current_offense_side') == 1
    actions, seen = [], set()
    for template, spin_arc in playable_templates(observation):
        specs = template['parameters']
        # Only immutable numeric parameters vary within a continuous-only template.
        numeric = bool(specs) and all(p['kind'] == 'continuous' for p in specs)
        if numeric:
            group = (template['action_id'], json.dumps(template['actor'], sort_keys=True))
            names = sorted(p['name'] for p in specs)
        discrete = []
        for spec in specs:
            kind = spec['kind']
            if kind == 'continuous':
                continue
            if kind == 'focus_plan':
                options = candidate_plans(observation['state'], spec, rng)
            elif kind == 'player':
                options = spec['targets']
            elif kind == 'enum':
                options = spec['values']
            elif kind == 'boolean':
                options = [False, True]
            else:
                raise ValueError(f'Unsupported parameter kind: {kind}')
            discrete.append((spec['name'], options))
        for choices in product(*(options for _, options in discrete)):
            base = dict(zip((name for name, _ in discrete), choices))
            for parameters in _parameter_sets(specs, base, rng, continuous_samples, spin_arc, attack_left):
                action = {'action_id': template['action_id'], 'actor': template['actor'], 'parameters': parameters}
                key = ((group, tuple((name, parameters[name]) for name in names if name in parameters))
                       if numeric else json.dumps(action, sort_keys=True))
                if key not in seen:
                    actions.append(action)
                    seen.add(key)
    if not actions:
        raise ValueError('No legal action candidates')
    return actions


class NeuralPolicy:
    def __init__(self, model, *, encoder=None, continuous_samples=2):
        self.model = model.eval()
        self.encoder = encoder or Encoder()
        self.continuous_samples = parse_sample_budget(continuous_samples)

    def choose_action(self, observation, rng):
        candidates = candidate_actions(observation, rng, self.continuous_samples)
        state, feasible = observation['state'], observation['feasible']
        features = observation_options(self.model)
        state_vector = encode_observation_state(observation, self.encoder, **features)
        # Reuse the encoder's validation for every candidate, including target/parameter constraints.
        action_vectors = self.encoder.encode_actions(state, feasible, candidates, uses_basket_relative=features['uses_basket_relative'])
        device = next(self.model.parameters()).device
        states = torch.from_numpy(state_vector).to(device).unsqueeze(0)
        actions = torch.from_numpy(action_vectors).to(device)
        with torch.inference_mode():
            scores = candidate_scores(self.model, states, actions, [len(candidates)])
            if not torch.isfinite(scores).all():
                raise ValueError('Network produced non-finite scores')
            index = int(scores.argmax().item())
        return candidates[index], {'candidate_count': len(candidates), 'q_score': float(scores[index].item())}
