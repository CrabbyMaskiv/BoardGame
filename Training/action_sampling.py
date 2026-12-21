"""Continuous parameter sampling shared by the neural policy and random opponent."""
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


def product_samples(specs, rng, spin_arc=None, *, attack_left=False):
    """Sample distinct joint cells, covering each axis before filling the remaining budget."""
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
