"""Joint defense-focus plans; no changes to the underlying basketball rules."""
from itertools import product

FOCI = ['Mark', 'BoxOut', 'Help', 'Gamble']


def current_plan(state, spec):
    result = []
    for ref in spec['players']:
        p = next(t for t in state['teams'] if t['side'] == ref['side'])['players'][ref['index']]
        result.append({'side': ref['side'], 'index': ref['index'],
                       **{name: name in p['defense_foci'] for name in FOCI}})
    return result


def validate_plan(plan, spec):
    if not isinstance(plan, list) or len(plan) != len(spec['players']):
        raise ValueError('Focus plan must include all defenders')
    allowed = {(p['side'], p['index']): p for p in spec['players']}
    seen = set()
    for entry in plan:
        if not isinstance(entry, dict) or set(entry) != {'side', 'index', *FOCI}:
            raise ValueError('Malformed focus entry')
        if type(entry['side']) is not int or type(entry['index']) is not int:
            raise ValueError('Focus player references must be integers')
        key = (entry['side'], entry['index'])
        if key not in allowed or key in seen or any(type(entry[f]) is not bool for f in FOCI):
            raise ValueError('Invalid focus player or boolean')
        seen.add(key)
        for field in ('Help', 'Gamble'):
            if entry[field] and not allowed[key]['allow_'+field.lower()]:
                raise ValueError('Unavailable focus skill')
    return plan


def candidate_plans(state, spec, rng):
    base = current_plan(state, spec)
    bits = [(i, name) for i,p in enumerate(spec['players']) for name in FOCI
            if name in ('Mark', 'BoxOut') or p['allow_'+name.lower()]]
    def make(values):
        plan = [dict(p) for p in base]
        for (i,name),value in zip(bits, values):
            plan[i][name] = bool(value)
        return plan
    if len(bits) <= 6:
        return [make(values) for values in product((False, True), repeat=len(bits))]
    # Avoid an exponential 2^(4*5) expansion: current, uniform, single flips, random plans.
    original = [base[i][name] for i,name in bits]
    plans = [base, make([False]*len(bits)), make([True]*len(bits))]
    for j in range(len(bits)):
        values = original.copy()
        values[j] = not values[j]
        plans.append(make(values))
    plans += [make([rng.randrange(2) for _ in bits]) for _ in range(32)]
    return plans
