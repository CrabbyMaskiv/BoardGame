"""Collect completed 5v5 games and fit Q-values to their Monte Carlo returns."""
import argparse
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from encoder import Encoder, observation_options
from environment import GameEnvironment
from learning import choose_index, encode_candidates
from match_report import MatchReport, balance_summary, court_snapshot
from model import checkpoint_metadata, load_model, save_model


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def collect(args, parser):
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if (len(config.get('rosters', [])) != 2 or any(len(team) != 5 for team in config['rosters'])
            or config.get('max_game_seconds') is None or config.get('win_reward_half_life_seconds') is None):
        parser.error('Collection requires a timed 5v5 config with a terminal win reward')
    if config.get('timeout_score_pace_reward'):
        parser.error('This dataset format expects zero reward on timeouts')
    if not 0 <= args.epsilon <= 1 or not 0 <= args.keep_timeout <= 1:
        parser.error('epsilon and keep-timeout must be in [0, 1]')
    if not -(2**31) <= args.seed <= 2**31 - args.games:
        parser.error('Collection seeds must fit int32')
    encoder = Encoder()
    model = load_model(args.checkpoint, encoder).to(args.device).eval()
    if not model.uses_match_clock or model.uses_phase_budget != (config.get('max_actions_per_phase') is not None):
        parser.error('Checkpoint time and phase budget features must match the collection config')
    encode_options = observation_options(model)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {'format': 'board-game-mc-v1', 'model': checkpoint_metadata(encoder, model), 'environment': config,
                'checkpoint': str(args.checkpoint.resolve()), 'seed': args.seed, 'games': args.games,
                'epsilon': args.epsilon, 'keep_timeout': args.keep_timeout,
                'continuous_samples': args.continuous_samples, 'gamma': 1, 'log_steps': args.log_steps}
    write_json(args.output_dir / 'manifest.json', manifest)
    retention_rng = random.Random(args.seed + 1000000)
    kept, matches = [], []
    step_log = (args.output_dir / 'match_steps.jsonl').open('x', encoding='utf-8') if args.log_steps else nullcontext()
    with step_log as details, (args.output_dir / 'matches.jsonl').open('x', encoding='utf-8') as reports, GameEnvironment() as env:
        for game in range(args.games):
            seed = args.seed + game
            game_config = dict(config, rosters=config['rosters'][::-1]) if game % 2 else config
            obs, _ = env.reset(seed=seed, config=game_config)
            report = MatchReport(obs, game=game+1, seed=seed, lineup_by_side=[game % 2, 1-game % 2])
            candidate_rng, behavior_rng = random.Random(seed + 21), random.Random(seed + 22)
            states, actions, acting_sides = [], [], []
            while True:
                state, candidates, vectors = encode_candidates(obs, encoder, candidate_rng,
                                                               args.continuous_samples, **encode_options)
                index = choose_index(model, state, candidates, vectors, behavior_rng, args.epsilon)
                acting_sides.append(obs['decision_side'])
                states.append(state)
                actions.append(vectors[index].copy())
                action, before = candidates[index], obs
                obs, rewards, terminated, truncated, info = env.step(action)
                if not terminated and any(reward != 0 for reward in rewards):
                    raise ValueError('Monte Carlo capture expects zero rewards before a decisive ending')
                report.record(before, action, obs, info, ended=terminated or truncated)
                if details is not None:
                    row = {'game': game+1, 'seed': seed, 'step': info['step_id'],
                           'acting_side': before['decision_side'], 'action': action,
                           'match_seconds_before': before['match_clock']['elapsed_seconds'],
                           'match_seconds_after': obs['match_clock']['elapsed_seconds'],
                           'before': court_snapshot(before['state']), 'after': court_snapshot(obs['state']),
                           'events': info['events'], 'forced_proceed': info['forced_proceed'],
                           'terminal_output': info['terminal_output'], 'rewards': rewards,
                           'termination_reason': info['termination_reason']}
                    details.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                if terminated or truncated:
                    break
            retained = terminated or retention_rng.random() < args.keep_timeout
            if retained:
                filename = f'game_{game:06d}.npz'
                np.savez_compressed(args.output_dir / filename, states=np.stack(states), actions=np.stack(actions),
                                    acting_sides=np.asarray(acting_sides, dtype=np.int8),
                                    terminal_rewards=np.asarray(rewards, dtype=np.float32))
                kept.append({'file': filename, 'seed': seed, 'steps': len(states), 'terminated': terminated,
                             'score': obs['state']['score'], 'match_seconds': obs['match_clock']['elapsed_seconds'],
                             'termination_reason': info['termination_reason']})
            match = report.finish(obs, info, rewards, terminated=terminated, retained=retained)
            matches.append(match)
            reports.write(json.dumps(match, ensure_ascii=False, allow_nan=False) + '\n')
            reports.flush()
            if details is not None:
                details.flush()
            print(f'game={game+1}/{args.games} seed={seed} A/B lineups={match["lineup_by_side"]} '
                  f'score={match["score"]} seconds={match["match_seconds"]} '
                  f'end={match["termination_reason"]} retained={retained}', flush=True)
    wins = sum(row['terminated'] for row in kept)
    write_json(args.output_dir / 'summary.json', {'retained': kept, 'decisive_games': wins,
               'timeout_games': len(kept) - wins, 'samples': sum(row['steps'] for row in kept)})
    write_json(args.output_dir / 'balance.json', balance_summary(matches))
    print(f'Retained {wins} decisive and {len(kept)-wins} timeout games in {args.output_dir}', flush=True)


def split_games(games, fraction, rng):
    """Keep every complete game in only one partition, stratified by ending type."""
    train, validation = [], []
    for outcome in (True, False):
        group = [game for game in games if game['terminated'] == outcome]
        rng.shuffle(group)
        count = min(len(group) - 1, max(1, round(len(group) * fraction))) if len(group) >= 2 else 0
        validation.extend(group[:count])
        train.extend(group[count:])
    return train, validation


def load_game(path, game, model):
    with np.load(path / game['file'], allow_pickle=False) as data:
        states, actions = data['states'], data['actions']
        sides, rewards = data['acting_sides'], data['terminal_rewards']
    count = game['steps']
    if (count < 1 or states.shape != (count, model.STATE_DIM) or actions.shape != (count, model.ACTION_DIM)
            or any(array.dtype != np.float32 for array in (states, actions, rewards))
            or sides.shape != (count,) or not np.isin(sides, [0, 1]).all() or not np.issubdtype(sides.dtype, np.integer)
            or rewards.shape != (2,) or not np.isfinite(rewards).all() or rewards[0] != -rewards[1]
            or bool(rewards[0]) != game['terminated']):
        raise ValueError(f'Invalid trajectory: {game["file"]}')
    # With gamma=1 and terminal-only rewards, each label is the ending payoff for its acting side.
    return states, actions, rewards[sides]


def fit_epoch(model, dataset, games, batch_size, rng, optimizer=None):
    device = next(model.parameters()).device
    model.train(optimizer is not None)
    ordered = list(games)
    if optimizer is not None:
        rng.shuffle(ordered)
    loss_sum = error_sum = count = 0
    # Shuffle across several games at a time while keeping memory bounded.
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(ordered), 4):
            block = [load_game(dataset, game, model) for game in ordered[start:start+4]]
            states, actions, targets = (np.concatenate(parts) for parts in zip(*block))
            rows = rng.permutation(len(targets)) if optimizer is not None else np.arange(len(targets))
            for offset in range(0, len(rows), batch_size):
                index = rows[offset:offset+batch_size]
                y = torch.from_numpy(targets[index]).to(device)
                prediction = model(torch.from_numpy(states[index]).to(device), torch.from_numpy(actions[index]).to(device))
                loss = nn.functional.smooth_l1_loss(prediction, y)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite Monte Carlo loss')
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                    optimizer.step()
                loss_sum += loss.detach().item() * len(index)
                error_sum += (prediction.detach() - y).abs().sum().item()
                count += len(index)
    return {'loss': loss_sum / count, 'mae': error_sum / count, 'samples': count}


def fit(args, parser):
    dataset = args.dataset
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((dataset / 'summary.json').read_text(encoding='utf-8'))
    if manifest.get('format') != 'board-game-mc-v1' or manifest.get('gamma') != 1:
        parser.error('Unsupported Monte Carlo dataset')
    if not 0 < args.validation_fraction < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Invalid validation fraction or learning rate')
    encoder = Encoder()
    model = load_model(args.checkpoint, encoder).to(args.device)
    if checkpoint_metadata(encoder, model) != manifest['model']:
        parser.error('Dataset encoding does not match checkpoint')
    games = summary['retained']
    if sum(game['terminated'] for game in games) < 2:
        parser.error('Collect at least two decisive games before fitting')
    training, validation = split_games(games, args.validation_fraction, random.Random(args.seed))
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    baseline = fit_epoch(model, dataset, validation, args.batch_size, rng)
    print(f'Validation before fitting: {baseline}', flush=True)
    history = []
    best_loss = math.inf
    for epoch in range(1, args.epochs + 1):
        train_metrics = fit_epoch(model, dataset, training, args.batch_size, rng, optimizer)
        val_metrics = fit_epoch(model, dataset, validation, args.batch_size, rng)
        row = {'epoch': epoch, 'training': train_metrics, 'validation': val_metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_metrics['loss'] < best_loss:
            best_loss, best_epoch = val_metrics['loss'], epoch
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    save_model(args.output_dir / 'latest.pt', model, encoder)
    write_json(args.output_dir / 'summary.json', {'dataset': str(dataset.resolve()),
        'checkpoint': str(args.checkpoint.resolve()), 'seed': args.seed, 'batch_size': args.batch_size,
        'learning_rate': args.learning_rate, 'validation_fraction': args.validation_fraction,
        'training_seeds': [game['seed'] for game in training], 'validation_seeds': [game['seed'] for game in validation],
        'validation_before': baseline, 'epochs': history, 'best_epoch': best_epoch})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    capture = commands.add_parser('collect', help='Collect complete fixed-policy games')
    capture.add_argument('--config', type=Path, default=Path(__file__).with_name('examples') / 'race_to_11_5v5_config.json')
    capture.add_argument('--games', type=int, default=80)
    capture.add_argument('--seed', type=int, default=20261511)
    capture.add_argument('--epsilon', type=float, default=.1)
    capture.add_argument('--keep-timeout', type=float, default=.25)
    capture.add_argument('--continuous-samples', type=int, default=4)
    capture.add_argument('--log-steps', action='store_true', help='Write a detailed match_steps.jsonl for all games')
    train = commands.add_parser('fit', help='Fit Q-values to recorded returns')
    train.add_argument('--dataset', type=Path, required=True)
    train.add_argument('--epochs', type=int, default=5)
    train.add_argument('--batch-size', type=int, default=256)
    train.add_argument('--learning-rate', type=float, default=3e-5)
    train.add_argument('--validation-fraction', type=float, default=.2)
    train.add_argument('--seed', type=int, default=42)
    for command in (capture, train):
        command.add_argument('--checkpoint', type=Path, required=True)
        command.add_argument('--output-dir', type=Path, required=True)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
        command.add_argument('--torch-threads', type=int, default=1)
    args = parser.parse_args(argv)
    if args.torch_threads < 1:
        parser.error('torch-threads must be positive')
    if args.command == 'collect' and min(args.games, args.continuous_samples) < 1:
        parser.error('games and continuous-samples must be positive')
    if args.command == 'fit' and (min(args.epochs, args.batch_size) < 1 or args.seed < 0):
        parser.error('epochs and batch-size must be positive; seed must be nonnegative')
    from training_device import select_device
    args.device = str(select_device(args.device))
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    (collect if args.command == 'collect' else fit)(args, parser)


if __name__ == '__main__':
    main()
