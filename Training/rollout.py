"""Collect self-play transitions from independent Kernel processes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import random

import numpy as np

from encoder import encode_observation_state
from environment import GameEnvironment
from learning import Transition, choose_index, encode_candidates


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


@dataclass
class Episode:
    number: int
    observation: dict
    encoded: tuple
    rosters: list
    reward_a: float = 0
    score_events: int = 0
    forced_proceeds: int = 0
    actions: Counter = field(default_factory=Counter)


def match_config(config, seed, *, swap=False):
    rosters = config['rosters']
    if config.get('randomize_setup'):
        first, second = rosters
        pool = first + second
        random.Random(seed ^ 0x29FA5351).shuffle(pool)
        rosters = [pool[:len(first)], pool[len(first):]]
    return dict(config, rosters=rosters[::-1] if swap else rosters)


def reset_episode(env, config, seed, number):
    episode_seed = seed + number
    setup = match_config(config, episode_seed, swap=number % 2 == 1)
    obs, _ = env.reset(seed=episode_seed, config=setup)
    return obs, setup['rosters']


def score_shaping(before, after, acting_side, finished, scale):
    """Potential difference for gamma=1, measured from the pre-action team's perspective."""
    opponent = 1 - acting_side
    previous_margin = before[acting_side] - before[opponent]
    next_margin = 0 if finished else after[acting_side] - after[opponent]
    return scale * (next_margin - previous_margin)


def collect_transitions(model, encoder, config, args, candidate_rng, behavior_rng):
    """Step environments concurrently and ingest results in fixed slot order."""
    workers = min(args.env_workers, args.steps)
    features = {'uses_match_clock': model.uses_match_clock, 'uses_phase_budget': model.uses_phase_budget}
    check_net_reward = config.get('win_reward_half_life_seconds') is None

    def encode(obs):
        return encode_candidates(obs, encoder, candidate_rng, args.continuous_samples, **features)

    with ExitStack() as stack:
        envs = [stack.enter_context(GameEnvironment()) for _ in range(workers)]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers)) if workers > 1 else None
        slots = [None] * workers
        next_episode = 0
        for start in range(0, args.steps, workers):
            batch_size = min(workers, args.steps - start)
            resets = []
            for slot in range(batch_size):
                if slots[slot] is None:
                    reset_args = (envs[slot], config, args.seed, next_episode)
                    result = pool.submit(reset_episode, *reset_args) if pool else reset_episode(*reset_args)
                    resets.append((slot, next_episode, result))
                    next_episode += 1
            for slot, number, result in resets:
                obs, rosters = result.result() if pool else result
                slots[slot] = Episode(number, obs, encode(obs), rosters)

            pending = []
            for slot in range(batch_size):
                game = slots[slot]
                step = start + slot + 1
                epsilon = args.epsilon_start + (args.epsilon_end - args.epsilon_start) * min(
                    1, (step - 1) / args.epsilon_decay_steps)
                state, candidates, vectors = game.encoded
                index = choose_index(model, state, candidates, vectors, behavior_rng, epsilon)
                action = candidates[index]
                result = pool.submit(envs[slot].step, action) if pool else envs[slot].step(action)
                pending.append((slot, epsilon, index, result))

            for slot, epsilon, index, result in pending:
                game = slots[slot]
                step = start + slot + 1
                next_obs, rewards, terminated, truncated, info = result.result() if pool else result
                state, candidates, vectors = game.encoded
                before, after = game.observation['state']['score'], next_obs['state']['score']
                delta = (after[0] - before[0]) - (after[1] - before[1])
                if check_net_reward and list(rewards) != [delta, -delta]:
                    raise ValueError('Environment reward differs from net-score changes')
                if terminated or (model.uses_match_clock and truncated):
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
                transition = Transition(state, vectors[index], float(acting_reward), next_encoded[0],
                    next_encoded[2], acting_side == next_obs['state']['current_turn_side'], terminated, truncated,
                    shaping_reward=score_shaping(before, after, acting_side, finished, args.score_shaping))
                scored = int(delta != 0)
                game.score_events += scored
                game.reward_a += reward_a
                game.forced_proceeds += info['forced_proceed']
                game.actions[candidates[index]['action_id']] += 1
                report = None
                if finished or step + workers > args.steps:
                    report = {'type': 'episode', 'episode': game.number, 'seed': args.seed + game.number,
                        'step': step, 'episode_steps': info['step_id'], 'score': after, 'reward_a_sum': game.reward_a,
                        'match_seconds': next_obs['match_clock']['elapsed_seconds'], 'forced_proceeds': game.forced_proceeds,
                        'termination_reason': info['termination_reason'], 'terminated': terminated, 'truncated': truncated,
                        'budget_cutoff': not finished, 'score_events': game.score_events, 'action_counts': dict(game.actions)}
                    if config.get('randomize_setup'):
                        report['rosters'] = game.rosters
                    slots[slot] = None
                else:
                    game.observation, game.encoded = next_obs, next_encoded
                yield step, epsilon, game.number, transition, scored, report
