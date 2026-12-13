"""Generate legal concrete candidates and select the highest neural Q score."""
from itertools import product
import json

import numpy as np
import torch

from encoder import Encoder, encode_observation_state
from focus_plan import candidate_plans


def candidate_actions(observation, rng, continuous_samples=2):
    if continuous_samples < 1:
        raise ValueError('continuous_samples must be positive')
    side = observation['decision_side']
    if side is None:
        raise ValueError('Cannot choose an action after the episode has ended')
    active = next(doc for doc in observation['feasible'] if doc['side'] == side)
    actions, seen = [], set()
    for template in active['actions']:
        specs = template['parameters']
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
        count = continuous_samples if any(s['kind'] == 'continuous' for s in specs) else 1
        for choices in product(*(options for _, options in discrete)):
            for _ in range(count):
                params = dict(zip((name for name, _ in discrete), choices))
                for spec in specs:
                    if spec['kind'] == 'continuous':
                        params[spec['name']] = spec['min'] + (spec['max'] - spec['min']) * rng.uniform(0.1, 0.9)
                variants = [params.copy()]
                # Include engine-default variants by omitting trailing optional parameters.
                for spec in reversed(specs):
                    if not spec['optional']:
                        break
                    params.pop(spec['name'])
                    variants.append(params.copy())
                for parameters in variants:
                    action = {'action_id': template['action_id'], 'actor': template['actor'], 'parameters': parameters}
                    key = json.dumps(action, sort_keys=True)
                    if key not in seen:
                        actions.append(action)
                        seen.add(key)
    if not actions:
        raise ValueError('No legal action candidates')
    return actions


class NeuralPolicy:
    def __init__(self, model, *, encoder=None, continuous_samples=2):
        if continuous_samples < 1:
            raise ValueError('continuous_samples must be positive')
        self.model = model.eval()
        self.encoder = encoder or Encoder()
        self.continuous_samples = continuous_samples

    def choose_action(self, observation, rng):
        candidates = candidate_actions(observation, rng, self.continuous_samples)
        state, feasible = observation['state'], observation['feasible']
        state_vector = encode_observation_state(observation, self.encoder,
            uses_match_clock=getattr(self.model, 'uses_match_clock', False),
            uses_phase_budget=getattr(self.model, 'uses_phase_budget', False))
        # Reuse the encoder's validation for every candidate, including target/parameter constraints.
        action_vectors = np.stack([self.encoder.encode_action(state, feasible, action) for action in candidates])
        device = next(self.model.parameters()).device
        states = torch.from_numpy(state_vector).to(device).unsqueeze(0).expand(len(candidates), -1)
        actions = torch.from_numpy(action_vectors).to(device)
        with torch.inference_mode():
            scores = self.model(states, actions)
            if not torch.isfinite(scores).all():
                raise ValueError('Network produced non-finite scores')
            index = int(scores.argmax().item())
        return candidates[index], {'candidate_count': len(candidates), 'q_score': float(scores[index].item())}
