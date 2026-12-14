"""Train a state-action Q network by zero-sum self-play."""
import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from encoder import Encoder
from environment import GameEnvironment
from learning import DoubleDQN, ReplayBuffer, TerminalReplay, encode_candidates, choose_index
from model import create_model, load_model, checkpoint_metadata
from rollout import HYBRID_POINT_VALUE, HYBRID_WIN_BONUS, collect_transitions, hybrid_reward, match_config
from train import choose_action as random_action


def save_checkpoint(path, learner, encoder, step, manifest):
    temporary = path.with_suffix('.tmp')
    torch.save({'metadata': checkpoint_metadata(encoder, learner.online), 'state_dict': learner.online.state_dict(),
                'target_state_dict': learner.target.state_dict(), 'optimizer_state_dict': learner.optimizer.state_dict(),
                'training': {'step': step, 'updates': learner.updates, 'manifest': manifest,
                             'replay_saved': False, 'resume_mode': 'weights-only warm start via --checkpoint'}}, temporary)
    temporary.replace(path)


def evaluate(model, encoder, config, *, games, max_steps, seed, samples, hybrid=False):
    """Fixed random opponent, paired A/B seats; evaluation never updates weights."""
    rows = []
    with GameEnvironment() as env:
        for game in range(games):
            learner_side = game % 2
            episode_seed = seed + game // 2
            game_config = match_config(config, episode_seed, swap=learner_side == 1)
            if max_steps is not None:
                game_config['max_steps'] = max_steps
            obs, _ = env.reset(seed=episode_seed, config=game_config)
            candidate_rng, opponent_rng = random.Random(episode_seed+21), random.Random(episode_seed+22)
            forced_proceeds = 0
            episode_return = 0.0
            while True:
                if obs['decision_side'] == learner_side:
                    state, actions, vectors = encode_candidates(obs, encoder, candidate_rng, samples,
                        uses_match_clock=model.uses_match_clock, uses_phase_budget=model.uses_phase_budget)
                    action = actions[choose_index(model, state, actions, vectors, candidate_rng, 0)]
                else:
                    action = random_action(obs, opponent_rng)
                obs, rewards, terminated, truncated, info = env.step(action)
                forced_proceeds += int(info['forced_proceed'])
                episode_return += rewards[learner_side]
                if terminated or truncated:
                    score = obs['state']['score']
                    net = score[learner_side] - score[1-learner_side]
                    terminal_reward = rewards[learner_side]
                    if hybrid:
                        outcome = (1 if net > 0 else -1) if terminated else 0
                        episode_return = hybrid_reward(net, terminal_reward, outcome=outcome)
                        terminal_reward = hybrid_reward(0, terminal_reward, outcome=outcome)
                    rows.append({'seed': episode_seed, 'learner_side': learner_side, 'score': score,
                                 'net_score': net, 'steps': info['step_id'], 'terminated': terminated,
                                 'match_seconds': obs['match_clock']['elapsed_seconds'],
                                 'forced_proceeds': forced_proceeds,
                                 'termination_reason': info['termination_reason'],
                                 'terminal_reward': terminal_reward, 'episode_return': episode_return,
                                 'truncated': truncated, 'win': terminated and net > 0,
                                 'loss': terminated and net < 0})
                    if config.get('randomize_setup'):
                        rows[-1]['rosters'] = game_config['rosters']
                    break
    win_times = [r['match_seconds'] for r in rows if r['win']]
    return {'games': rows, 'wins': len(win_times), 'losses': sum(r['loss'] for r in rows),
            'truncated': sum(r['truncated'] for r in rows),
            'mean_episode_return': float(np.mean([r['episode_return'] for r in rows])) if rows else None,
            'mean_win_seconds': sum(win_times) / len(win_times) if win_times else None,
            'mean_net_score': float(np.mean([r['net_score'] for r in rows])) if rows else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('examples') / 'race_to_11_config.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--model-seed', type=int, default=0)
    parser.add_argument('--checkpoint', type=Path, help='Weights-only warm start, not exact training resume')
    parser.add_argument('--gamma', type=float, help='Per-command discount, defaults to 1 for a timed win reward')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--warmup', type=int, default=512)
    parser.add_argument('--replay-capacity', type=int, default=10000)
    parser.add_argument('--terminal-replay-samples', type=int, default=0,
                        help='Samples reserved for true-terminal experience per batch (0 disables)')
    parser.add_argument('--terminal-replay-window', type=int, default=32,
                        help='Keep up to this many final steps from each match that reaches the target score')
    parser.add_argument('--terminal-replay-capacity', type=int, default=4096,
                        help='Maximum number of transitions retained in the terminal replay pool')
    parser.add_argument('--update-every', type=int, default=4)
    parser.add_argument('--target-interval', type=int, default=250)
    parser.add_argument('--epsilon-start', type=float, default=1.0)
    parser.add_argument('--epsilon-end', type=float, default=0.1)
    parser.add_argument('--epsilon-decay-steps', type=int, default=10000)
    parser.add_argument('--continuous-samples', type=int, default=4)
    parser.add_argument('--checkpoint-every', type=int, default=2000)
    parser.add_argument('--eval-games', type=int, default=4)
    parser.add_argument('--eval-max-steps', type=int, help='Override the evaluation command cap')
    parser.add_argument('--torch-threads', type=int, default=1)
    parser.add_argument('--env-workers', type=int, default=1, help='Concurrent Kernel matches during training')
    parser.add_argument('--randomize-setup', action='store_true',
                        help='Redraft both teams and randomize half-court positions and matchups by episode seed')
    parser.add_argument('--timeout-score-pace-reward', action='store_true',
                        help='Reward the leader at the game clock limit using projected time to the target score')
    parser.add_argument('--score-shaping', type=float, default=0.0, metavar='SCALE',
                        help='Training reward per point of score margin, offset at game end (timed win, gamma=1)')
    parser.add_argument('--hybrid-reward', action='store_true',
                        help='Keep net-point rewards and add a signed win bonus plus the timed payoff at target score')
    args = parser.parse_args(argv)
    for name in ('steps', 'batch_size', 'warmup', 'replay_capacity', 'update_every', 'target_interval',
                 'epsilon_decay_steps', 'continuous_samples', 'checkpoint_every', 'torch_threads', 'env_workers',
                 'terminal_replay_window', 'terminal_replay_capacity'):
        if getattr(args, name) < 1:
            parser.error(f'{name} must be positive')
    if args.eval_max_steps is not None and args.eval_max_steps < 1:
        parser.error('eval-max-steps must be positive')
    if not 0 <= args.epsilon_end <= args.epsilon_start <= 1:
        parser.error('Expected 0 <= epsilon_end <= epsilon_start <= 1')
    if args.learning_rate <= 0 or args.batch_size > args.replay_capacity or args.warmup > args.replay_capacity:
        parser.error('Invalid learning rate or replay/warmup/batch sizes')
    if not 0 <= args.terminal_replay_samples < args.batch_size:
        parser.error('terminal-replay-samples must be nonnegative and smaller than batch-size')
    if args.terminal_replay_samples and args.terminal_replay_capacity < args.terminal_replay_window:
        parser.error('terminal-replay-capacity must be at least terminal-replay-window')
    if args.eval_games < 0 or args.eval_games % 2:
        parser.error('eval-games must be a nonnegative even number for paired seats')
    if not 0 <= args.seed <= 2**31 - args.steps - args.eval_games - 1000001:
        parser.error('seed out of range for training and held-out evaluations')
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if 'rosters' not in config:
        parser.error('Training config must explicitly specify rosters')
    if args.randomize_setup:
        config['randomize_setup'] = True
    if config.get('randomize_setup'):
        rosters = config['rosters']
        if (not isinstance(rosters, list) or len(rosters) != 2
                or any(not isinstance(team, list) or not 1 <= len(team) <= 5 for team in rosters)):
            parser.error('Randomized setup needs two rosters of 1 to 5 players')
        pool = [path for team in rosters for path in team]
        if any(not isinstance(path, str) or not path.strip() for path in pool):
            parser.error('Randomized setup requires explicit player config paths')
        kernel_dir = Path(__file__).resolve().parent.parent / 'Kernel'
        if len({(kernel_dir / path).resolve() for path in pool}) != len(pool):
            parser.error('Randomized setup requires distinct player configs across both rosters')
    timed_match = config.get('max_game_seconds') is not None
    phase_limit = config.get('max_actions_per_phase')
    if phase_limit is not None and (type(phase_limit) is not int or phase_limit < 1):
        parser.error('max_actions_per_phase must be a positive integer')
    uses_phase_budget = phase_limit is not None
    half_life = config.get('win_reward_half_life_seconds')
    if args.timeout_score_pace_reward:
        config['timeout_score_pace_reward'] = True
    if config.get('timeout_score_pace_reward') and half_life is None:
        parser.error('timeout-score-pace-reward requires a timed win reward')
    if half_life is not None and (not timed_match or type(half_life) not in (int, float)
                                 or not math.isfinite(half_life) or half_life <= 0):
        parser.error('win_reward_half_life_seconds requires max_game_seconds and a positive finite half-life')
    if args.gamma is None:
        args.gamma = 1.0 if half_life is not None else 0.99
    if not 0 <= args.gamma <= 1:
        parser.error('Expected 0 <= gamma <= 1')
    if not math.isfinite(args.score_shaping) or args.score_shaping < 0:
        parser.error('score-shaping must be finite and nonnegative')
    if args.score_shaping and (half_life is None or args.gamma != 1):
        parser.error('score-shaping requires a timed win reward and gamma=1')
    if args.hybrid_reward:
        if half_life is None or args.gamma != 1:
            parser.error('hybrid-reward requires a timed win reward and gamma=1')
        if args.score_shaping or config.get('timeout_score_pace_reward'):
            parser.error('hybrid-reward is incompatible with score-shaping and timeout-score-pace-reward')
    if args.eval_max_steps is None and not timed_match:
        args.eval_max_steps = 400
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.model_seed)
    encoder = Encoder()
    model = (load_model(args.checkpoint, encoder, add_phase_budget=uses_phase_budget) if args.checkpoint
             else create_model(args.model_seed, uses_match_clock=timed_match, uses_phase_budget=uses_phase_budget))
    if model.uses_match_clock != timed_match:
        parser.error('Checkpoint match-clock inputs do not match this training config')
    if model.uses_phase_budget != uses_phase_budget:
        parser.error('Checkpoint phase-budget input does not match this training config')
    learner = DoubleDQN(model, gamma=args.gamma, learning_rate=args.learning_rate,
                        target_interval=args.target_interval, terminal_on_truncation=timed_match)
    replay = ReplayBuffer(args.replay_capacity)
    terminal_replay = (TerminalReplay(window=args.terminal_replay_window, capacity=args.terminal_replay_capacity,
        samples_per_batch=args.terminal_replay_samples) if args.terminal_replay_samples else None)
    candidate_rng, behavior_rng, replay_rng = [random.Random(args.seed+i) for i in (11, 12, 13)]
    args.output_dir.mkdir(parents=True, exist_ok=False)  # Never replace another experiment.
    kernel = Path(__file__).resolve().parent.parent / 'Kernel'
    sources = list(Path(__file__).parent.glob('*.py')) + list((kernel/'src').rglob('*.cs'))
    sources += [Path(__file__).with_name('vocabulary.json'), kernel/'bin/Debug/net8.0-windows/BoardGame.dll']
    for roster in config['rosters']:
        sources += [kernel/path for path in roster if path]
    reward_spec = 'delta_score_own - delta_score_opponent' if half_life is None else {
        'win': 'exp(-a * match_elapsed_seconds)', 'loss': '-exp(-a * match_elapsed_seconds)',
        'otherwise': 0, 'a_per_second': math.log(2) / half_life,
    }
    if config.get('timeout_score_pace_reward'):
        reward_spec['clock_timeout_with_leader'] = 'sign(score_own - score_opponent) * exp(-a * match_elapsed_seconds * target_score / max(score_own, score_opponent))'
    if args.score_shaping:
        reward_spec['scheme'] = 'potential_based'
        reward_spec['training_shaping'] = 'score_shaping * (next_margin - margin) for acting team, next_margin=0 at game end'
    if args.hybrid_reward:
        reward_spec = {
            'scheme': 'hybrid',
            'point_value': HYBRID_POINT_VALUE,
            'win_bonus': HYBRID_WIN_BONUS,
            'a_per_second': math.log(2) / half_life,
            'per_step': 'point_value * (delta_score_own - delta_score_opponent)',
            'win_adjustment': 'win_bonus + exp(-a * match_elapsed_seconds)',
            'loss_adjustment': '-win_bonus - exp(-a * match_elapsed_seconds)',
            'truncation_bonus': 0,
        }
    manifest = {'algorithm': 'sampled-candidate zero-sum Double DQN', 'reward': reward_spec,
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'environment': config, 'model': checkpoint_metadata(encoder, model), 'torch': str(torch.__version__),
                'python': platform.python_version(), 'device': 'cpu',
                'source_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save_checkpoint(args.output_dir/'initial.pt', learner, encoder, 0, manifest)
    started = time.monotonic()
    print(f'Training CPU Double DQN: {args.steps} steps, {min(args.env_workers, args.steps)} concurrent matches, '
          f'{sum(p.numel() for p in model.parameters()):,} parameters', flush=True)
    print('Evaluating initial weights against the fixed random baseline...', flush=True)
    baseline = evaluate(model, encoder, config, games=args.eval_games, max_steps=args.eval_max_steps,
                        seed=args.seed+1000000, samples=args.continuous_samples, hybrid=args.hybrid_reward)
    (args.output_dir/'evaluation_before.json').write_text(json.dumps(baseline, indent=2), encoding='utf-8')
    print(f'Initial evaluation: {baseline}', flush=True)
    step, episodes, score_events, reward_events, training_reward_events = 0, 0, 0, 0, 0
    latest_update, status = None, 'running'
    try:
        transitions = collect_transitions(model, encoder, config, args, candidate_rng, behavior_rng)
        with (args.output_dir/'metrics.jsonl').open('x', encoding='utf-8') as metrics, closing(transitions):
            for step, epsilon, episode, transition, scored, report in transitions:
                replay.add(transition)
                if terminal_replay is not None:
                    terminal_replay.observe(episode, transition, episode_ended=report is not None)
                score_events += scored
                reward_events += int(transition.reward != 0)
                training_reward_events += int(transition.training_reward != 0)
                if len(replay) >= max(args.warmup, args.batch_size) and step % args.update_every == 0:
                    batch = (terminal_replay.sample(replay, args.batch_size, replay_rng) if terminal_replay is not None
                             else replay.sample(args.batch_size, replay_rng))
                    latest_update = learner.update(batch)
                    metrics.write(json.dumps({'type':'update', 'step':step, **latest_update})+'\n')
                if step % 250 == 0:
                    row = {'type':'progress', 'step':step, 'episode':episode, 'epsilon':epsilon,
                           'replay_size':len(replay), 'score_events':score_events, 'nonzero_reward_transitions':reward_events,
                           'nonzero_training_reward_transitions':training_reward_events,
                           'elapsed_seconds':time.monotonic()-started, 'last_update':latest_update}
                    if terminal_replay is not None:
                        row['terminal_replay'] = terminal_replay.metrics()
                    metrics.write(json.dumps(row)+'\n')
                    metrics.flush()
                    print(json.dumps(row), flush=True)
                if step % args.checkpoint_every == 0:
                    save_checkpoint(args.output_dir/f'step_{step:07d}.pt', learner, encoder, step, manifest)
                if report is not None:
                    episodes += 1
                    metrics.write(json.dumps(report)+'\n')
                    metrics.flush()
                    print(json.dumps(report), flush=True)
        status = 'completed'
    except BaseException as error:
        status = f'failed: {type(error).__name__}: {error}'
        raise
    finally:
        save_checkpoint(args.output_dir/'latest.pt', learner, encoder, step, manifest)
        summary = {'status':status, 'steps':step, 'updates':learner.updates, 'episodes':episodes,
                   'nonzero_reward_transitions':reward_events, 'score_events':score_events,
                   'nonzero_training_reward_transitions':training_reward_events,
                   'elapsed_seconds':time.monotonic()-started,
                   'last_update':latest_update}
        if terminal_replay is not None:
            summary['terminal_replay'] = terminal_replay.metrics()
        (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Evaluating trained weights on the same held-out seeds...', flush=True)
    after_eval = evaluate(model, encoder, config, games=args.eval_games, max_steps=args.eval_max_steps,
                          seed=args.seed+1000000, samples=args.continuous_samples, hybrid=args.hybrid_reward)
    (args.output_dir/'evaluation_after.json').write_text(json.dumps(after_eval, indent=2), encoding='utf-8')
    print(f'Final evaluation: {after_eval}', flush=True)
    print(f'Weights saved to {args.output_dir / "latest.pt"}', flush=True)


if __name__ == '__main__':
    main()
