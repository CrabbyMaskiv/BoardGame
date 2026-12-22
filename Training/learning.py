"""Zero-sum, acting-side Double DQN over sampled continuous-action candidates."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import copy
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn

from encoder import encode_observation_state
from policy import candidate_actions
from model import candidate_scores
from candidate_batch import CandidateBatch, action_tensor, pack_actions


@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    next_actions: np.ndarray | CandidateBatch
    same_side: bool
    terminated: bool
    truncated: bool
    shaping_reward: float = 0.0
    steps: int = 1
    one_step: Transition | None = None
    window: tuple[Transition, ...] | None = None

    @property
    def training_reward(self):
        return self.reward + self.shaping_reward

    def prefix(self, horizon, gamma):
        """Rebuild a shorter target from shared raw steps, including its own bootstrap."""
        if horizon < 1:
            raise ValueError('TD horizon must be positive')
        if horizon >= self.steps:
            return self
        if self.window is None:
            raise ValueError('Poisson TD requires stored command windows')
        if horizon == 1:
            return self.window[0]
        reward = shaping = 0.
        same = True
        last = self.window[horizon - 1]
        for i in range(horizon - 1, -1, -1):
            row = self.window[i]
            factor = gamma if row.same_side else -gamma
            reward = row.reward + factor * reward
            shaping = row.shaping_reward + factor * shaping
            same = row.same_side == same
        return Transition(self.state, self.action, reward, last.next_state, last.next_actions,
                          same, last.terminated, last.truncated, shaping, horizon)


class MultiStepReturns:
    """Build overlapping returns in the first actor's perspective, separately for each match."""
    def __init__(self, n_step, gamma, *, keep_one_step=False, keep_window=False):
        if n_step < 1 or not 0 <= gamma <= 1:
            raise ValueError('Invalid return horizon or discount')
        self.n_step, self.gamma = n_step, gamma
        self.keep_one_step = keep_one_step
        self.keep_window = keep_window
        self.pending = {}

    def observe(self, episode, transition, *, episode_ended):
        if self.n_step == 1:
            return [transition]
        if episode not in self.pending:
            self.pending[episode] = deque()
        window = self.pending[episode]
        window.append(transition)
        if len(window) < self.n_step and not episode_ended:
            return []
        # At a match boundary emit every shorter suffix, including at a training budget cutoff.
        last = window[-1]
        commands = tuple(window) if self.keep_window else None
        reward = shaping = 0.0
        same_side = True
        rows = []
        for steps, first in enumerate(reversed(window), 1):
            discount = self.gamma if first.same_side else -self.gamma
            reward = first.reward + discount * reward
            shaping = first.shaping_reward + discount * shaping
            same_side = first.same_side == same_side
            if episode_ended or steps == self.n_step:
                rows.append(Transition(first.state, first.action, reward, last.next_state, last.next_actions,
                                       same_side, last.terminated, last.truncated, shaping, steps,
                                       first if self.keep_one_step and steps > 1 else None,
                                       commands[-steps:] if commands else None))
        if episode_ended:
            del self.pending[episode]
        else:
            window.popleft()
        return rows[::-1]


class ReplayBuffer:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError('Replay capacity must be positive')
        self.capacity, self.items, self.position = capacity, [], 0

    def add(self, transition):
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, count, rng, *, excluding=()):
        if not excluding:
            return rng.sample(self.items, count)
        excluded_ids = {id(row) for row in excluding}
        # Sampling extra candidates then filtering preserves a uniform draw from eligible rows.
        candidates = rng.sample(self.items, min(len(self.items), count + len(excluded_ids)))
        return [row for row in candidates if id(row) not in excluded_ids][:count]

    def __len__(self):
        return len(self.items)


class EventReplay:
    """Share the original replay rows and track samples drawn from this archive."""
    def __init__(self, *, window, capacity, samples_per_batch, events_per_slot=0):
        if not 1 <= window <= capacity or samples_per_batch < 1 or events_per_slot < 0:
            raise ValueError('Invalid replay window, capacity, or sample count')
        self.events_per_slot = events_per_slot
        self.events = 0
        self.window = window
        self.samples_per_batch = samples_per_batch
        self.archive = ReplayBuffer(capacity)
        self.pending = {}
        self.samples_drawn = 0
        self.nonzero_samples_drawn = 0

    @property
    def quota(self):
        if not self.events_per_slot:
            return self.samples_per_batch
        return min(self.samples_per_batch, self.events // self.events_per_slot)

    def draw(self, rng, *, excluding=()):
        count = min(self.quota, len(self.archive))
        if not count:
            return []
        rows = self.archive.sample(count, rng, excluding=excluding)
        self.samples_drawn += len(rows)
        self.nonzero_samples_drawn += sum(row.reward != 0 for row in rows)
        return rows

    def metrics(self):
        return {'size': len(self.archive), 'quota': self.quota, 'samples_drawn': self.samples_drawn,
                'nonzero_samples_drawn': self.nonzero_samples_drawn}


class TerminalReplay(EventReplay):
    """Retain recent steps from true terminals, with an independent window per match."""
    @property
    def archived_episodes(self):
        return self.events

    def observe(self, episode, transition, *, episode_ended):
        if episode not in self.pending:
            self.pending[episode] = deque(maxlen=self.window)
        tail = self.pending[episode]
        tail.append(transition)
        if episode_ended:
            if transition.terminated and not transition.truncated:
                for row in tail:
                    self.archive.add(row)
                self.events += 1
            del self.pending[episode]

    def metrics(self):
        return {**super().metrics(), 'archived_episodes': self.archived_episodes}

    def sample(self, recent, count, rng):
        return sample_batch(recent, count, rng, terminal=self)


@dataclass
class _ScoringStep:
    row: Transition | None = None
    selected: bool = False


class ScoringReplay(EventReplay):
    """Join each scoring window to TD rows by command order within one match."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rows_added = 0

    @property
    def score_events(self):
        return self.events

    def observe(self, episode, rows, *, scored, episode_ended):
        # Each raw command eventually produces one TD row, possibly after the score.
        if episode not in self.pending:
            self.pending[episode] = (deque(maxlen=self.window), deque())
        recent, waiting = self.pending[episode]
        step = _ScoringStep()
        recent.append(step)
        waiting.append(step)
        if scored:
            self.events += 1
            for item in recent:
                item.selected = True
                if item.row is not None:
                    self.archive.add(item.row)
                    self.rows_added += 1
            recent.clear()  # Overlapping scores must never archive the same command twice.
        for row in rows:
            item = waiting.popleft()
            if item.selected:
                self.archive.add(row)
                self.rows_added += 1
            else:
                item.row = row
        if episode_ended:
            del self.pending[episode]

    def metrics(self):
        return {**super().metrics(), 'score_events': self.score_events, 'rows_added': self.rows_added}


def sample_batch(recent, count, rng, *, terminal=None, scoring=None):
    """Reserve terminal rows first and fill any unclaimed slots from ordinary replay."""
    endings = terminal.draw(rng) if terminal is not None else []
    scores = scoring.draw(rng, excluding=endings) if scoring is not None else []
    reserved = scores + endings
    return recent.sample(count - len(reserved), rng, excluding=reserved) + reserved


def td_targets(rewards, next_values, same_side, done, gamma):
    sign = torch.where(same_side, 1.0, -1.0)
    return rewards + gamma * (~done).float() * sign * next_values


def encode_candidates(observation, encoder, rng, samples, *, compact=False, timer=None, uses_match_clock=False, uses_phase_budget=False,
                      uses_shot_clock_urgency=False, uses_basket_relative=False):
    # At a time-limit cutoff decision_side is null, but final state/templates are retained.
    view = dict(observation, decision_side=observation['state']['current_turn_side'])
    state, feasible = view['state'], view['feasible']
    candidates = (timer.call('generation', candidate_actions, view, rng, samples) if timer
                  else candidate_actions(view, rng, samples))
    if timer:
        started = perf_counter()
    # Remove only provably redundant base focus setters, not tactics with delayed effects.
    filtered = []
    for action in candidates:
        if action['action_id'] == 'focus':
            actor = action['actor']
            player = next(t for t in state['teams'] if t['side'] == actor['side'])['players'][actor['index']]
            params = action['parameters']
            if (params['focus'] in player['defense_foci']) == params['enabled']:
                continue
        filtered.append(action)
    vector = encode_observation_state(view, encoder, uses_match_clock=uses_match_clock,
                                      uses_phase_budget=uses_phase_budget,
                                      uses_shot_clock_urgency=uses_shot_clock_urgency,
                                      uses_basket_relative=uses_basket_relative)
    if samples == 'product':
        packed = pack_actions(encoder, state, feasible, filtered, uses_basket_relative)
        actions = packed if compact else packed.numpy()
    else:
        actions = encoder.encode_actions(state, feasible, filtered, uses_basket_relative=uses_basket_relative)
    if timer:
        timer.seconds['encoding'] += perf_counter() - started
    return vector, filtered, actions


def exploration_index(candidates, rng, epsilon):
    """Explore uniformly by actor, action type, target and finally parameter set."""
    if rng.random() >= epsilon:
        return None

    # Proceed is a team decision. Its focus plans share one probability budget.
    proceed = [i for i, a in enumerate(candidates) if a['action_id'] == 'proceed']
    if proceed and (len(proceed) == len(candidates) or rng.random() < 0.3):
        return rng.choice(proceed)

    actors = {}
    for i, action in enumerate(candidates):
        if action['action_id'] == 'proceed':
            continue
        actor = action['actor']
        types = actors.setdefault((actor['side'], actor['index']), {})
        types.setdefault(action['action_id'], []).append(i)
    types = rng.choice(list(actors.values()))
    indices = rng.choice(list(types.values()))

    # These are the three player-reference fields emitted by SnapshotWriter.
    targets = {}
    for i in indices:
        params = candidates[i]['parameters']
        player = params.get('j') or params.get('target') or params.get('defender')
        key = (player['side'], player['index']) if player else None
        targets.setdefault(key, []).append(i)
    if len(targets) > 1:
        indices = rng.choice(list(targets.values()))
    # Reuse the legal draws already encoded for this state, including optional defaults.
    return rng.choice(indices)


def _group_argmax(scores, lengths, *, absolute=False):
    """Return first-max indices without a host round trip per group."""
    if len(lengths) == 1:
        return scores.argmax().reshape(1)
    sizes = torch.as_tensor(lengths, device=scores.device)
    ends = sizes.cumsum(0)
    starts = ends - sizes
    # Repeat the final legal score for padding. Argmax selects the first tie.
    columns = torch.arange(max(lengths), device=scores.device)
    positions = torch.minimum(starts[:, None] + columns, (ends - 1)[:, None])
    best = scores[positions].argmax(1)
    return best + starts if absolute else best


def _greedy_indices(scores, lengths):
    if scores.is_cuda:
        indices = _group_argmax(scores, lengths)
        # Transfer the validity flag alongside the decisions for the CPU simulator.
        valid, *choices = torch.cat((scores.isfinite().all().reshape(1).long(), indices)).tolist()
        if not valid:
            raise ValueError('Non-finite action scores')
        return choices
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite action scores')
    return [int(group.argmax()) for group in scores.split(lengths)]


def choose_index(model, state, candidates, vectors, rng, epsilon):
    index = exploration_index(candidates, rng, epsilon)
    if index is not None:
        return index
    device = next(model.parameters()).device
    with torch.no_grad():
        actions = action_tensor([vectors], device)
        states = torch.from_numpy(state).to(device, non_blocking=True).unsqueeze(0)
        values = candidate_scores(model, states, actions, [len(vectors)])
        return _greedy_indices(values, [len(vectors)])[0]


@torch.no_grad()
def choose_indices(model, observations, rng, epsilons):
    """Draw exploration in slot order, then batch the remaining greedy decisions."""
    indices = [exploration_index(candidates, rng, epsilon)
               for (_, candidates, _), epsilon in zip(observations, epsilons, strict=True)]
    greedy = [i for i, index in enumerate(indices) if index is None]
    if greedy:
        device = next(model.parameters()).device
        states = torch.from_numpy(np.stack([observations[i][0] for i in greedy])).to(device, non_blocking=True)
        groups = [observations[i][2] for i in greedy]
        actions = action_tensor(groups, device)
        lengths = [len(group) for group in groups]
        scores = candidate_scores(model, states, actions, lengths)
        for i, choice in zip(greedy, _greedy_indices(scores, lengths), strict=True):
            indices[i] = choice
    return indices


class DoubleDQN:
    def __init__(self, model, *, gamma=0.99, learning_rate=1e-4, target_interval=250, gradient_clip=10,
                 terminal_on_truncation=False, one_step_weight=0.0, horizon_seed=None, poisson_mean=None):
        if not 0 <= one_step_weight <= 1:
            raise ValueError('One-step weight must be in [0, 1]')
        self.one_step_weight = one_step_weight
        if poisson_mean is not None and (not 1 <= poisson_mean <= 512 or one_step_weight):
            raise ValueError('Poisson TD requires a mean in [1, 512] and no mixed loss')
        self.poisson_mean = poisson_mean
        self.poisson_rng = np.random.default_rng(horizon_seed) if poisson_mean is not None else None
        self.horizons = Counter()
        self.horizon_rng = random.Random(horizon_seed) if horizon_seed is not None else None
        self.short_draws = self.long_draws = 0
        if not 0 <= gamma <= 1 or learning_rate <= 0 or target_interval < 1 or gradient_clip <= 0:
            raise ValueError('Invalid learner hyperparameters')
        self.online = model.train()
        self.target = copy.deepcopy(model).eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.gamma, self.target_interval, self.gradient_clip = gamma, target_interval, gradient_clip
        self.terminal_on_truncation = terminal_on_truncation
        self.updates = 0

    def is_terminal(self, transition):
        return transition.terminated or (self.terminal_on_truncation and transition.truncated)

    def next_values(self, batch):
        """Online argmax, target evaluation; each sample has its own legal candidate set."""
        device = next(self.online.parameters()).device
        values = torch.zeros(len(batch), device=device)
        live = [i for i, row in enumerate(batch) if not self.is_terminal(row)]
        if not live:
            return values
        lengths = [len(batch[i].next_actions) for i in live]
        if min(lengths) < 1:
            raise ValueError('Non-terminal transition has no bootstrap candidates')
        states = torch.from_numpy(np.stack([batch[i].next_state for i in live])).to(device, non_blocking=True)
        actions = action_tensor([batch[i].next_actions for i in live], device)
        with torch.no_grad():
            scores = candidate_scores(self.online, states, actions, lengths)
            if scores.is_cuda:
                best = _group_argmax(scores, lengths, absolute=True)
                chosen = actions.index_select(0, best)
            else:
                best, offset = [], 0
                for length in lengths:
                    best.append(offset + int(scores[offset:offset+length].argmax()))
                    offset += length
                chosen = actions[best]
            values[live] = self.target(states, chosen)
        return values

    def targets(self, batch):
        device = next(self.online.parameters()).device
        # Stage all four fields in a single host buffer for one GPU transfer.
        fields = np.asarray([(t.training_reward, t.same_side, self.is_terminal(t), self.gamma ** t.steps)
                             for t in batch], dtype=np.float32)
        rewards, same, done, discounts = torch.from_numpy(fields).to(device, non_blocking=True).unbind(1)
        return td_targets(rewards, self.next_values(batch), same.bool(), done.bool(), discounts).detach()

    def _sampled_loss(self, predicted, batch, metrics):
        # Select a whole transition so the sign, terminal flag, reward, and bootstrap all agree.
        short = [self.horizon_rng.random() < self.one_step_weight for _ in batch]
        selected = [(row.one_step or row) if use_short else row for row, use_short in zip(batch, short)]
        targets = self.targets(selected)
        losses = nn.functional.smooth_l1_loss(predicted, targets, reduction='none')
        count = sum(short)
        self.short_draws += count
        self.long_draws += len(batch) - count
        metrics.update(one_step_draws=count, n_step_draws=len(batch) - count)
        mask = torch.as_tensor(short, device=predicted.device)
        if count:
            metrics['one_step_loss'] = float(losses.detach()[mask].mean())
        if count < len(batch):
            metrics['n_step_loss'] = float(losses.detach()[~mask].mean())
        # Sampling already weights the losses. Each row contributes exactly once.
        return targets, losses.mean()

    def update(self, batch):
        device = next(self.online.parameters()).device
        states = torch.from_numpy(np.stack([t.state for t in batch])).to(device, non_blocking=True)
        actions = torch.from_numpy(np.stack([t.action for t in batch])).to(device, non_blocking=True)
        predicted = self.online(states, actions)
        weight = self.one_step_weight
        metrics = {}
        if weight and any(t.steps > 1 and t.one_step is None for t in batch):
            raise ValueError('Mixed TD requires the original one-step transitions')
        if self.poisson_rng is not None:
            draws = self.poisson_rng.poisson(self.poisson_mean, len(batch))
            while (zero := draws == 0).any():
                draws[zero] = self.poisson_rng.poisson(self.poisson_mean, int(zero.sum()))
            selected = [row.prefix(int(n), self.gamma) for row, n in zip(batch, draws, strict=True)]
            self.horizons.update(row.steps for row in selected)
            targets = self.targets(selected)
            loss = nn.functional.smooth_l1_loss(predicted, targets)
            metrics['mean_td_steps'] = sum(row.steps for row in selected) / len(selected)
        elif self.horizon_rng is not None:
            targets, loss = self._sampled_loss(predicted, batch, metrics)
        elif weight < 1:
            targets = self.targets(batch)
            loss = nn.functional.smooth_l1_loss(predicted, targets)
            metrics['n_step_loss'] = float(loss.detach())
        if weight and self.horizon_rng is None:
            short_targets = self.targets([t.one_step or t for t in batch])
            short_loss = nn.functional.smooth_l1_loss(predicted, short_targets)
            metrics['one_step_loss'] = float(short_loss.detach())
            if weight == 1:
                targets, loss = short_targets, short_loss
            else:
                # Combine losses, not targets. The blended target is only for diagnostics.
                loss = (1 - weight) * loss + weight * short_loss
                targets = torch.lerp(targets, short_targets, weight)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite TD loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        diagnostics = torch.stack((loss.detach(), predicted.detach().mean(), targets.mean(),
                                   (targets-predicted.detach()).abs().mean(), norm)).tolist()
        metrics.update(zip(('loss', 'q_mean', 'target_mean', 'td_abs_mean', 'gradient_norm_before_clip'),
                           diagnostics, strict=True))
        return {**metrics, 'updates': self.updates}
