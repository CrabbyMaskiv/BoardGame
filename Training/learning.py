"""Zero-sum, acting-side Double DQN over sampled continuous-action candidates."""
from collections import deque
from dataclasses import dataclass
import copy
import random

import numpy as np
import torch
from torch import nn

from encoder import encode_observation_state
from policy import candidate_actions


@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    next_actions: np.ndarray
    same_side: bool
    terminated: bool
    truncated: bool
    shaping_reward: float = 0.0

    @property
    def training_reward(self):
        return self.reward + self.shaping_reward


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


class TerminalReplay:
    """Retain recent steps from true terminals, with an independent window per match."""
    def __init__(self, *, window, capacity, samples_per_batch):
        if not 1 <= window <= capacity or samples_per_batch < 1:
            raise ValueError('Invalid terminal replay window, capacity, or sample count')
        self.window = window
        self.samples_per_batch = samples_per_batch
        self.archive = ReplayBuffer(capacity)
        self.pending = {}
        self.archived_episodes = 0
        self.samples_drawn = 0
        self.nonzero_samples_drawn = 0

    def observe(self, episode, transition, *, episode_ended):
        if episode not in self.pending:
            self.pending[episode] = deque(maxlen=self.window)
        tail = self.pending[episode]
        tail.append(transition)
        if episode_ended:
            if transition.terminated and not transition.truncated:
                for row in tail:
                    self.archive.add(row)
                self.archived_episodes += 1
            del self.pending[episode]

    def sample(self, recent, count, rng):
        terminal_count = min(self.samples_per_batch, len(self.archive))
        terminal = self.archive.sample(terminal_count, rng)
        regular = recent.sample(count - terminal_count, rng, excluding=terminal)
        self.samples_drawn += terminal_count
        self.nonzero_samples_drawn += sum(row.reward != 0 for row in terminal)
        return regular + terminal

    def metrics(self):
        return {'size': len(self.archive), 'archived_episodes': self.archived_episodes,
                'samples_drawn': self.samples_drawn, 'nonzero_samples_drawn': self.nonzero_samples_drawn}


def td_targets(rewards, next_values, same_side, done, gamma):
    sign = torch.where(same_side, 1.0, -1.0)
    return rewards + gamma * (~done).float() * sign * next_values


def encode_candidates(observation, encoder, rng, samples, *, uses_match_clock=False, uses_phase_budget=False):
    # At a time-limit cutoff decision_side is null, but final state/templates are retained.
    view = dict(observation, decision_side=observation['state']['current_turn_side'])
    state, feasible = view['state'], view['feasible']
    candidates = candidate_actions(view, rng, samples)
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
                                      uses_phase_budget=uses_phase_budget)
    actions = np.stack([encoder.encode_action(state, feasible, action) for action in filtered])
    return vector, filtered, actions


def choose_index(model, state, candidates, vectors, rng, epsilon):
    if rng.random() < epsilon:
        # Random exploration deliberately advances phases often enough to obtain outcomes.
        if rng.random() < 0.3:
            return rng.choice([i for i, a in enumerate(candidates) if a['action_id'] == 'proceed'])
        return rng.randrange(len(candidates))
    device = next(model.parameters()).device
    with torch.no_grad():
        actions = torch.from_numpy(vectors).to(device)
        states = torch.from_numpy(state).to(device).unsqueeze(0).expand(len(vectors), -1)
        values = model(states, actions)
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite action scores')
        return int(values.argmax().item())


class DoubleDQN:
    def __init__(self, model, *, gamma=0.99, learning_rate=1e-4, target_interval=250, gradient_clip=10,
                 terminal_on_truncation=False):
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
        states = torch.from_numpy(np.stack([batch[i].next_state for i in live])).to(device)
        actions = torch.from_numpy(np.concatenate([batch[i].next_actions for i in live])).to(device)
        expanded = states.repeat_interleave(torch.tensor(lengths, device=device), dim=0)
        with torch.no_grad():
            # Bound temporary activation memory when many discrete targets are legal.
            scores = torch.cat([self.online(expanded[j:j+512], actions[j:j+512])
                                for j in range(0, len(actions), 512)])
            best, offset = [], 0
            for length in lengths:
                best.append(offset + int(scores[offset:offset+length].argmax()))
                offset += length
            values[live] = self.target(states, actions[best])
        return values

    def update(self, batch):
        device = next(self.online.parameters()).device
        states = torch.from_numpy(np.stack([t.state for t in batch])).to(device)
        actions = torch.from_numpy(np.stack([t.action for t in batch])).to(device)
        rewards = torch.tensor([t.training_reward for t in batch], dtype=torch.float32, device=device)
        same = torch.tensor([t.same_side for t in batch], dtype=torch.bool, device=device)
        done = torch.tensor([self.is_terminal(t) for t in batch], dtype=torch.bool, device=device)
        targets = td_targets(rewards, self.next_values(batch), same, done, self.gamma).detach()
        predicted = self.online(states, actions)
        loss = nn.functional.smooth_l1_loss(predicted, targets)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite TD loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.online.parameters(), self.gradient_clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {'loss': float(loss.detach()), 'q_mean': float(predicted.detach().mean()),
                'target_mean': float(targets.mean()), 'td_abs_mean': float((targets-predicted.detach()).abs().mean()),
                'gradient_norm_before_clip': float(norm), 'updates': self.updates}
