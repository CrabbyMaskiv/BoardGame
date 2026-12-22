"""Verify the vectorized product sampler and both candidate expansion paths."""
from itertools import product
import math
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from action_sampling import product_samples
from candidate_batch import action_tensor
from encoder import Encoder
from learning import encode_candidates
from tests.paths import FIXTURES


def reference_samples(specs, rng, spin_arc=None, *, attack_left=False):
    """Frozen scalar sampler for equivalence checks."""
    names = [p['name'] for p in specs]
    # An acceleration marker fixes direction and extends the available movement range.
    accelerated = 'r' in names and 'angle' not in names
    angles = 12 if spin_arc is None else max(1, math.ceil(12 * spin_arc[1] / math.pi))
    limits = {'angle': angles, 'dist': 6 if accelerated else 5, 'r': 4}
    sizes = [limits[name] for name in names]
    budget = math.ceil(math.prod(sizes) / len(sizes))
    # Count each trailing engine-default form once, inside the total budget.
    defaults = 0
    for spec in reversed(specs):
        if not spec['optional']:
            break
        defaults += 1
    defaults = min(defaults, budget - 1)
    axes = [rng.sample(range(n), n) for n in sizes]
    cells = [tuple(axis[i % len(axis)] for axis in axes) for i in range(min(max(sizes), budget))]
    if len(cells) < budget:
        used = set(cells)
        remaining = [cell for cell in product(*axes) if cell not in used]
        cells.extend(rng.sample(remaining, budget - len(cells)))
    for i, cell in enumerate(cells):
        omit = max(0, i + 1 - (budget - defaults))
        params = {}
        for spec, index, size in zip(specs[:len(specs) - omit], cell, sizes):
            name = spec['name']
            fraction = (index + rng.uniform(0.01, 0.99)) / size
            if name == 'angle' and spin_arc is not None:
                bearing, half_width = spin_arc
                value = (bearing + (2 * fraction - 1) * half_width) % math.tau
            elif name == 'angle' and spec['min'] == 0 and spec['max'] >= math.tau:
                value = (math.tau * fraction + (math.pi if attack_left else 0)) % math.tau
            else:
                value = spec['min'] + (spec['max'] - spec['min']) * fraction
            params[name] = value
        yield params


class CandidateTests(unittest.TestCase):
    def test_sampling_order_and_rng(self):
        for names in [('angle',), ('dist', 'r'), ('angle', 'dist', 'r'), ('dist', 'angle')]:
            for left, arc, seed in product([True, False], [None, (2.2, 0.35), (0., 0.)], range(10)):
                specs = [dict(name=k, min=0, max=math.tau if k == 'angle' else 5,
                              optional=i > 0) for i, k in enumerate(names)]
                a, b = random.Random(seed), random.Random(seed)
                self.assertEqual(list(reference_samples(specs, a, arc, attack_left=left)),
                                 list(product_samples(specs, b, arc, attack_left=left)))
                self.assertEqual(a.getstate(), b.getstate())

    def compare_expansion(self, device):
        encoder = Encoder()
        for relative in (False, True):
            groups, expected = [], []
            for fixture in ('side_a', 'side_b'):
                state, feasible = encoder.load(FIXTURES / fixture)
                obs = dict(state=state, feasible=feasible, decision_side=None)
                kwargs = dict(uses_basket_relative=relative)
                a, b = random.Random(81), random.Random(81)
                with patch('policy.product_samples', reference_samples):
                    x, actions, _ = encode_candidates(obs, encoder, a, 'product', **kwargs)
                y, candidates, packed = encode_candidates(obs, encoder, b, 'product', compact=True, **kwargs)
                self.assertEqual(actions, candidates)
                self.assertEqual(a.getstate(), b.getstate())
                np.testing.assert_array_equal(x, y)
                dense = encoder.encode_actions(state, feasible, actions, **kwargs)
                np.testing.assert_array_equal(packed.numpy(), dense)
                np.testing.assert_array_equal(packed[len(actions)-1], dense[-1])
                groups.append(packed)
                expected.append(dense)
            result = action_tensor(groups, torch.device(device))
            torch.testing.assert_close(result.cpu(), torch.from_numpy(np.concatenate(expected)),
                                       rtol=0, atol=1e-7 if device == 'cuda' else 0)

    def test_cpu_expansion(self):
        self.compare_expansion('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires a CUDA runtime')
    def test_cuda_expansion(self):
        self.compare_expansion('cuda')
