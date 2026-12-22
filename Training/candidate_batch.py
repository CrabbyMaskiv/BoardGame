"""Compact internal representation for concrete actions produced by the sampler."""
import math
import numpy as np
import torch

from stage_timing import expand_on_device
from encoder import _court_sign, _to_basket


class CandidateBatch:
    """Share discrete features across samples. NaN denotes an omitted parameter."""

    def __init__(self, prototypes, rows, offset, relative):
        self.prototypes = prototypes
        self.rows = rows
        self.offset = offset
        self.relative = relative

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # Only the selected action enters replay as a dense row.
        return self.numpy(self.rows[index][None])[0]

    def numpy(self, rows=None):
        rows = self.rows if rows is None else rows
        ids, dist, radius, angle, bearing, sign = rows.T
        result = self.prototypes[ids.astype(np.intp)]
        values = result[:, self.offset:self.offset+8]
        values[:, 0] = dist / 20
        values[:, 1] = radius / 0.1
        values[:, 2] = sign * np.sin(angle)
        values[:, 3] = sign * np.cos(angle)
        valid = ~np.isnan(values[:, :4])
        values[:, 4:] = valid
        np.copyto(values[:, :4], 0, where=~valid)
        if self.relative:
            delta = np.where(np.isnan(angle) | np.isnan(bearing), 0, angle - bearing)
            result[:, -2] = np.sin(delta)
            result[:, -1] = np.where(np.isnan(angle) | np.isnan(bearing), 0, np.cos(delta))
        return result


def pack_actions(encoder, state, feasible, actions, relative):
    """Validate templates once per discrete choice, and bounds for every draw."""
    own = state['current_turn_side']
    active = next(doc for doc in feasible if doc['side'] == own)
    templates = {}
    for template in active['actions']:
        actor = template['actor']
        if actor is not None:
            templates.setdefault((template['action_id'], encoder._slot(actor, own)), template)
    representatives, shared, records = [], {}, []
    sign = _court_sign(state)
    nan = math.nan
    for action in actions:
        params = action['parameters']
        actor = action['actor']
        bearing = nan
        # Reuse only templates whose entire parameter list is continuous.
        if actor is not None and ('angle' in params or 'dist' in params or 'r' in params):
            key = (action['action_id'], encoder._slot(actor, own))
            if key not in shared:
                template = templates[key]
                specs = template['parameters']
                if all(p['kind'] == 'continuous' for p in specs):
                    if relative and any(p['name'] == 'angle' for p in specs):
                        team = next(t for t in state['teams'] if t['side'] == actor['side'])
                        dx, dy = _to_basket(state, team['players'][actor['index']])
                        if dx or dy:
                            bearing = math.atan2(dy, dx)
                    shared[key] = len(representatives), bearing, specs
                    representatives.append(action)
                else:
                    shared[key] = None
            if shared[key] is not None:
                idx, bearing, specs = shared[key]
                for p in specs:
                    name = p['name']
                    if name not in params and p['optional']:
                        continue
                    v = params[name]
                    if not (p['min'] <= v <= p['max']) or (
                            v == p['min'] and not p['min_inclusive'] or
                            v == p['max'] and not p['max_inclusive']):
                        raise ValueError(f'Parameter outside template bounds: {name}')
                records.append((idx, params.get('dist', nan), params.get('r', nan),
                                params.get('angle', nan), bearing, sign))
                continue
        idx = len(representatives)
        representatives.append(action)
        if relative and 'angle' in params:
            team = next(t for t in state['teams'] if t['side'] == actor['side'])
            dx, dy = _to_basket(state, team['players'][actor['index']])
            if dx or dy:
                bearing = math.atan2(dy, dx)
        records.append((idx, params.get('dist', nan), params.get('r', nan),
                        params.get('angle', nan), bearing, sign))
    prototypes = encoder.encode_actions(state, feasible, representatives, uses_basket_relative=relative)
    offset = len(encoder.action_ids) + 3 * encoder.n + 2
    return CandidateBatch(prototypes, np.asarray(records, dtype=np.float64), offset, relative)


def action_tensor(groups, device):
    """Expand a whole rollout or replay batch in two transfers on CUDA."""
    if not isinstance(groups[0], CandidateBatch):
        array = groups[0] if len(groups) == 1 else np.concatenate(groups)
        return torch.from_numpy(array).to(device, non_blocking=True)
    first = groups[0]
    table = np.concatenate([g.prototypes for g in groups])
    raw = np.concatenate([g.rows for g in groups])
    start = base = 0
    for g in groups:
        raw[start:start+len(g), 0] += base
        start += len(g)
        base += len(g.prototypes)
    prototypes = torch.from_numpy(table).to(device, non_blocking=True)
    ids, dist, radius, angle, bearing, sign = torch.from_numpy(raw).to(device, non_blocking=True).unbind(1)
    return expand_on_device(_expand, first, prototypes, ids, dist, radius, angle, bearing, sign)


def _expand(first, prototypes, ids, dist, radius, angle, bearing, sign):
    result = prototypes.index_select(0, ids.long())
    # Keep float64 through angle conversion, just like the scalar math encoder.
    features = torch.stack((dist / 20, radius / 0.1, sign * angle.sin(), sign * angle.cos()), dim=1)
    block = result[:, first.offset:first.offset+8]
    block[:, :4] = features.nan_to_num()
    block[:, 4:] = ~features.isnan()
    if first.relative:
        delta = angle - bearing
        result[:, -2:] = torch.stack((delta.sin(), delta.cos()), dim=1).nan_to_num()
    return result
