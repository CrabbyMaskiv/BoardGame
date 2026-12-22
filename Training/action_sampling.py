"""Continuous parameter sampling shared by the neural policy and random opponent."""
from functools import lru_cache
from itertools import product
import math


def parse_sample_budget(value):
    """Accept a fixed draw count or a budget derived from each action's dimensions."""
    if value == 'product':
        return value
    count = int(value)
    if count < 1:
        raise ValueError('continuous_samples must be positive')
    return count


@lru_cache(maxsize=32)
def _layout(sizes, budget, defaults):
    """Indices into shuffled axes, in the same order as itertools.product."""
    import numpy as np
    head = [tuple(i % size for size in sizes) for i in range(min(max(sizes), budget))]
    used = set(head)
    tail = [row for row in product(*(range(size) for size in sizes)) if row not in used]
    widths = [len(sizes) - max(0, i + 1 - (budget - defaults)) for i in range(budget)]
    active = np.arange(len(sizes)) < np.asarray(widths)[:, None]
    return head, tail, widths, active, sum(widths)


def product_samples(specs, rng, spin_arc=None, *, attack_left=False):
    """Vectorize large grids while preserving the exact Random draw sequence."""
    import numpy as np
    names = [p['name'] for p in specs]
    angles = 12 if spin_arc is None else max(1, math.ceil(12 * spin_arc[1] / math.pi))
    limits = {'angle': angles, 'dist': 6 if 'r' in names and 'angle' not in names else 5, 'r': 4}
    sizes = tuple(limits[name] for name in names)
    budget = math.ceil(math.prod(sizes) / len(sizes))
    defaults = 0
    for spec in reversed(specs):
        if not spec['optional']:
            break
        defaults += 1
    head, tail, widths, active, count = _layout(sizes, budget, min(defaults, budget-1))
    axes = [rng.sample(range(n), n) for n in sizes]
    coords = np.asarray(head + rng.sample(tail, budget-len(head)) if tail else head)
    values = np.zeros(coords.shape, dtype=np.float64)
    values[active] = [rng.uniform(0.01, 0.99) for _ in range(count)]
    for col, (spec, axis) in enumerate(zip(specs, axes)):
        fraction = (np.asarray(axis)[coords[:, col]] + values[:, col]) / len(axis)
        if spec['name'] == 'angle' and spin_arc is not None:
            bearing, half_width = spin_arc
            value = (bearing + (2 * fraction - 1) * half_width) % math.tau
        elif spec['name'] == 'angle' and spec['min'] == 0 and spec['max'] >= math.tau:
            value = (math.tau * fraction + (math.pi if attack_left else 0)) % math.tau
        else:
            value = spec['min'] + (spec['max'] - spec['min']) * fraction
        values[:, col] = value
    for row, width in zip(values.tolist(), widths):
        yield dict(zip(names[:width], row))


def playable_templates(observation):
    """Yield each available template and its optional spin angle interval."""
    side = observation['decision_side']
    active = next(doc for doc in observation['feasible'] if doc['side'] == side)
    for template in active['actions']:
        if template['action_id'] != 'BoardGame.SpinMoveShotSkill':
            yield template, None
            continue
        actor = template['actor']
        team = next(t for t in observation['state']['teams'] if t['side'] == actor['side'])
        pos = team['players'][actor['index']]['position']
        # SpinMoveShotSkill checks the endpoint before clamping it to the court.
        dx = (40.75 if actor['side'] == 0 else -40.75) - pos['x']
        dy = -pos['y']
        distance = math.hypot(dx, dy)
        if distance > 10:
            continue
        # A five-foot spin must land within five feet, so cos(offset) >= distance/10.
        # Leave a small margin for the kernel's single-precision arithmetic.
        half_width = math.acos(distance / 10) * 0.999 if distance else math.pi
        bearing = math.atan2(dy, dx) if distance else actor['side'] * math.pi
        yield template, (bearing, half_width)


def sample_continuous(spec, rng, spin_arc=None, *, attack_left=False):
    if spin_arc is not None and spec['name'] == 'angle':
        bearing, half_width = spin_arc
        return (bearing + rng.uniform(-half_width, half_width)) % math.tau
    low, high = spec['min'], spec['max']
    if spec['name'] == 'angle' and low == 0 and high >= math.tau and spec['min_inclusive']:
        # Kernel templates round 2*pi to 6.2832. Sample one complete turn without duplicating zero.
        # Draw in the model's frame and return a world angle. Spin arcs above are already in world space.
        angle = math.tau * rng.random()
        return (angle + math.pi) % math.tau if attack_left else angle
    # Keep the existing margin for bounded distances, curvatures and open endpoints.
    return low + (high - low) * rng.uniform(0.1, 0.9)
