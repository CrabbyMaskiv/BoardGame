"""Continuous parameter sampling shared by the neural policy and random opponent."""
import math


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
