"""Collect self-play transitions from independent Kernel processes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import math
import random

import numpy as np

from encoder import _to_basket, encode_observation_state, observation_options
from environment import GameEnvironment
from stage_timing import StageTimer
from match_report import MatchLog
from opponents import Matchup
from learning import Transition, choose_index, choose_indices, encode_candidates


HYBRID_POINT_VALUE = 0.02
HYBRID_WIN_BONUS = 1.0


def hybrid_reward(net_points, timed_reward, *, outcome):
    """Reward net points and add a signed bonus only for a target-score finish.

    Use the same perspective for all inputs. Outcome is +1 for a win, -1
    for a loss, and zero during play or on truncation. With gamma=1 this
    also computes the episode return from the final margin and timed payoff.
    """
    reward = HYBRID_POINT_VALUE * net_points
    if outcome:
        reward += outcome * HYBRID_WIN_BONUS + timed_reward
    return reward


@dataclass(frozen=True)
class Potentials:
    position_weight: float = 0
    distance_decay: float = 20
    shot_weight: float = 0
    neutral_points: float = .9

    def values(self, state, side):
        """Evaluate both components from the same team's perspective across turn changes."""
        offense = state['current_offense_side']
        sign = 1 if offense == side else -1
        players = next(t['players'] for t in state['teams'] if t['side'] == offense)
        shooter = next((p for p in players if p and p['is_shooting']), None)
        handler = shooter or next((p for p in players if p and p['has_ball']), None)
        position = shot = 0.0
        if self.position_weight and handler:
            dx, dy = _to_basket(state, handler)
            if (dx if offense == 0 else -dx) >= 0:
                position = self.position_weight * math.exp(-math.hypot(dx, dy) / self.distance_decay)
        if self.shot_weight and shooter:
            estimate = shooter.get('shot_estimate')
            if estimate is None:
                raise ValueError('Missing pending shot estimate. Rebuild Kernel and enable include_shot_estimates.')
            shot = self.shot_weight * (estimate['expected_points'] - self.neutral_points)
        return sign * position, sign * shot

    def shaping(self, before, after, actor, gamma, terminal):
        if not (self.position_weight or self.shot_weight):
            return 0., 0.
        p, s = self.values(before, actor)
        next_position, next_shot = (0., 0.) if terminal else self.values(after, actor)
        return gamma * next_position - p, gamma * next_shot - s


@dataclass
class Episode:
    number: int
    observation: dict
    encoded: tuple
    rosters: list
    log: MatchLog | None = None
    matchup: Matchup | None = None
    reward_a: float = 0
    score_events: int = 0
    forced_proceeds: int = 0
    position_abs: float = 0
    shot_abs: float = 0
    actions: Counter = field(default_factory=Counter)


def match_config(config, seed, *, swap=False):
    rosters = config['rosters']
    if config.get('randomize_setup'):
        first, second = rosters
        pool = first + second
        random.Random(seed ^ 0x29FA5351).shuffle(pool)
        rosters = [pool[:len(first)], pool[len(first):]]
    return dict(config, rosters=rosters[::-1] if swap else rosters)


def reset_episode(env, config, seed, number, policy=None):
    episode_seed = seed + number
    if policy is not None:
        env.setup_policy = policy.for_game(episode_seed)
    setup = match_config(config, episode_seed, swap=number % 2 == 1)
    obs, _ = env.reset(seed=episode_seed, config=setup)
    return obs, setup['rosters']


def score_shaping(before, after, acting_side, finished, scale):
    """Potential difference for gamma=1, measured from the pre-action team's perspective."""
    opponent = 1 - acting_side
    previous_margin = before[acting_side] - before[opponent]
    next_margin = 0 if finished else after[acting_side] - after[opponent]
    return scale * (next_margin - previous_margin)


def collect_transitions(model, encoder, config, args, candidate_rng, behavior_rng, setup=None, history=None, timer=None):
    """Step environments concurrently and ingest results in fixed slot order."""
    compact = next(model.parameters()).is_cuda
    if timer is None:
        from time import perf_counter
        timer = StageTimer(perf_counter(), False)
    workers = min(args.env_workers, args.steps)
    features = observation_options(model)
    potentials = Potentials(args.position_potential, args.position_decay_ft,
                            args.shot_potential, args.shot_neutral_points)
    check_net_reward = config.get('win_reward_half_life_seconds') is None

    def encode(obs):
        return encode_candidates(obs, encoder, candidate_rng, args.continuous_samples, compact=compact, timer=timer, **features)

    with ExitStack() as stack:
        envs = [stack.enter_context(GameEnvironment()) for _ in range(workers)]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers)) if workers > 1 else None
        slots = [None] * workers
        logs = [stack.enter_context(ExitStack()) for _ in range(workers)] if args.match_logs else None
        next_episode = 0
        for start in range(0, args.steps, workers):
            batch_size = min(workers, args.steps - start)
            resets = []
            for slot in range(batch_size):
                if slots[slot] is None:
                    reset_args = (envs[slot], config, args.seed, next_episode, setup)
                    result = (timer.call('reset', pool.submit, reset_episode, *reset_args) if pool
                              else timer.call('reset', reset_episode, *reset_args))
                    resets.append((slot, next_episode, result))
                    next_episode += 1
            for slot, number, result in resets:
                obs, rosters = timer.call("reset", result.result) if pool else result
                matchup = history.draw() if history else None
                slots[slot] = Episode(number, obs, encode(obs), rosters, matchup=matchup)
                if logs:
                    slots[slot].log = logs[slot].enter_context(MatchLog(
                        args.output_dir/'matches'/'training', obs, number, args.seed + number, rosters,
                        learner_side=matchup.learner_side if matchup else None))

            observations = [game.encoded for game in slots[:batch_size]]
            epsilons = [args.epsilon_start + (args.epsilon_end - args.epsilon_start) * min(
                1, (start + slot) / max(1, args.epsilon_decay_steps - 1)) for slot in range(batch_size)]
            # Freeze the opposing seat for the whole game. Both seats feed zero-sum replay.
            groups = {}
            for slot, game in enumerate(slots[:batch_size]):
                policy = model
                if game.matchup and game.observation['decision_side'] != game.matchup.learner_side:
                    policy = game.matchup.policy
                    epsilons[slot] = 0.
                groups.setdefault(policy, []).append(slot)
            indices = [None] * batch_size
            for policy, seats in groups.items():
                if len(seats) == 1:
                    i = seats[0]
                    indices[i] = timer.call("inference", choose_index, policy, *observations[i], behavior_rng, epsilons[i])
                else:
                    choices = timer.call("inference", choose_indices, policy, [observations[i] for i in seats], behavior_rng,
                                             [epsilons[i] for i in seats])
                    for i, choice in zip(seats, choices, strict=True):
                        indices[i] = choice
            pending = []
            for slot, (epsilon, index) in enumerate(zip(epsilons, indices)):
                action = observations[slot][1][index]
                result = (timer.call('simulation_wait', pool.submit, envs[slot].step, action) if pool
                          else timer.call('simulation_wait', envs[slot].step, action))
                pending.append((slot, epsilon, index, result))

            for slot, epsilon, index, result in pending:
                game = slots[slot]
                step = start + slot + 1
                next_obs, rewards, terminated, truncated, info = timer.call("simulation_wait", result.result) if pool else result
                state, candidates, vectors = game.encoded
                before, after = game.observation['state']['score'], next_obs['state']['score']
                delta = (after[0] - before[0]) - (after[1] - before[1])
                if check_net_reward and list(rewards) != [delta, -delta]:
                    raise ValueError('Environment reward differs from net-score changes')
                terminal = terminated or (model.uses_match_clock and truncated)
                if terminal:
                    next_state = encode_observation_state(next_obs, encoder, **features)
                    next_encoded = (next_state, [], np.empty((0, model.ACTION_DIM), np.float32))
                else:
                    next_encoded = encode(next_obs)
                acting_side = game.observation['state']['current_turn_side']
                finished = terminated or truncated
                reward_a = rewards[0]
                if args.hybrid_reward:
                    outcome_a = (1 if after[0] > after[1] else -1) if terminated else 0
                    reward_a = hybrid_reward(delta, reward_a, outcome=outcome_a)
                acting_reward = reward_a if acting_side == 0 else -reward_a
                position, shot = potentials.shaping(game.observation['state'], next_obs['state'],
                                                     acting_side, args.gamma, terminal)
                game.position_abs += abs(position)
                game.shot_abs += abs(shot)
                transition = Transition(state, vectors[index], float(acting_reward), next_encoded[0],
                    next_encoded[2], acting_side == next_obs['state']['current_turn_side'], terminated, truncated,
                    shaping_reward=score_shaping(before, after, acting_side, finished, args.score_shaping)
                                   + position + shot)
                scored = int(delta != 0)
                game.score_events += scored
                game.reward_a += reward_a
                game.forced_proceeds += info['forced_proceed']
                game.actions[candidates[index]['action_id']] += 1
                report = None
                if game.log:
                    game.log.log(game.observation, candidates[index], next_obs, info, rewards, terminated, truncated,
                                 cutoff=not finished and step + workers > args.steps, training_step=step,
                                 epsilon=epsilon, reward=transition.reward, training_reward=transition.training_reward,
                                 position_shaping=position, shot_shaping=shot)
                if finished or step + workers > args.steps:
                    if logs:
                        logs[slot].close()
                    report = {'type': 'episode', 'episode': game.number, 'seed': args.seed + game.number,
                        'step': step, 'episode_steps': info['step_id'], 'score': after, 'reward_a_sum': game.reward_a,
                        'position_shaping_abs_sum': game.position_abs, 'shot_shaping_abs_sum': game.shot_abs,
                        'match_seconds': next_obs['match_clock']['elapsed_seconds'], 'forced_proceeds': game.forced_proceeds,
                        'termination_reason': info['termination_reason'], 'terminated': terminated, 'truncated': truncated,
                        'budget_cutoff': not finished, 'score_events': game.score_events, 'action_counts': dict(game.actions)}
                    if config.get('randomize_setup'):
                        report['rosters'] = game.rosters
                    if game.matchup:
                        report.update(opponent=game.matchup.name, learner_side=game.matchup.learner_side,
                                      opponent_probability=game.matchup.probability,
                                      learner_result=history.finish(game.matchup, after, terminated))
                    slots[slot] = None
                else:
                    game.observation, game.encoded = next_obs, next_encoded
                yield step, epsilon, game.number, transition, scored, report
