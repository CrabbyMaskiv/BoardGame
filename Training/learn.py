"""Train a state-action Q network by zero-sum self-play."""
import argparse
import copy
import multiprocessing
from stage_timing import StageTimer
from training_device import select_device
from contextlib import closing, ExitStack
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from action_sampling import parse_sample_budget
from encoder import Encoder, observation_options
from environment import GameEnvironment
from match_report import MatchLog
from learning import (DoubleDQN, MultiStepReturns, ReplayBuffer, ScoringReplay, TerminalReplay,
                      encode_candidates, choose_index, sample_batch)
from model import upgrade_buff_weights, NETWORKS, create_model, load_model, checkpoint_metadata
from opponents import DEFAULT_POOL, DATABASE, OpponentPool
from rollout import HYBRID_POINT_VALUE, HYBRID_WIN_BONUS, collect_transitions, hybrid_reward, match_config
from train import choose_action as random_action


def save_checkpoint(path, learner, encoder, step, manifest):
    temporary = path.with_suffix('.tmp')
    torch.save({'metadata': checkpoint_metadata(encoder, learner.online), 'state_dict': learner.online.state_dict(),
                'target_state_dict': learner.target.state_dict(), 'optimizer_state_dict': learner.optimizer.state_dict(),
                'training': {'step': step, 'updates': learner.updates, 'manifest': manifest,
                             'replay_saved': False, 'resume_mode': 'weights-only warm start via --checkpoint'}}, temporary)
    temporary.replace(path)


def _init_eval_worker():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _evaluate_game(game, *, model, encoder, config, max_steps, seed, samples, hybrid, log_dir=None, setup=None):
    features = observation_options(model)
    with GameEnvironment() as env, ExitStack() as logs:
        learner_side = game % 2
        episode_seed = seed + game // 2
        if setup is not None:
            env.setup_policy = setup.for_game(episode_seed)
        game_config = match_config(config, episode_seed, swap=learner_side == 1)
        if max_steps is not None:
            game_config['max_steps'] = max_steps
        obs, _ = env.reset(seed=episode_seed, config=game_config)
        if log_dir:
            log = logs.enter_context(MatchLog(log_dir, obs, game, episode_seed, game_config['rosters'], learner_side))
        candidate_rng, opponent_rng = random.Random(episode_seed+21), random.Random(episode_seed+22)
        forced_proceeds = 0
        episode_return = 0.0
        while True:
            if obs['decision_side'] == learner_side:
                state, actions, vectors = encode_candidates(obs, encoder, candidate_rng, samples, compact=next(model.parameters()).is_cuda, **features)
                action = actions[choose_index(model, state, actions, vectors, candidate_rng, 0)]
            else:
                action = random_action(obs, opponent_rng)
            before = obs
            obs, rewards, terminated, truncated, info = env.step(action)
            if log_dir:
                log.log(before, action, obs, info, rewards, terminated, truncated)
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
                row = {'seed': episode_seed, 'learner_side': learner_side, 'score': score,
                       'net_score': net, 'steps': info['step_id'], 'terminated': terminated,
                       'match_seconds': obs['match_clock']['elapsed_seconds'],
                       'forced_proceeds': forced_proceeds,
                       'termination_reason': info['termination_reason'],
                       'terminal_reward': terminal_reward, 'episode_return': episode_return,
                       'truncated': truncated, 'win': terminated and net > 0,
                       'loss': terminated and net < 0}
                if config.get('randomize_setup'):
                    row['rosters'] = game_config['rosters']
                return row


def evaluate(model, encoder, config, *, games, max_steps, seed, samples, hybrid=False, pool=None, log_dir=None,
             setup=None):
    """Evaluate a frozen policy in seed and seat order, regardless of completion order."""
    play = partial(_evaluate_game, model=model, encoder=encoder, config=config, max_steps=max_steps,
                   seed=seed, samples=samples, hybrid=hybrid, log_dir=log_dir, setup=setup)
    rows = list(pool.map(play, range(games)) if pool else map(play, range(games)))
    win_times = [r['match_seconds'] for r in rows if r['win']]
    return {'games': rows, 'wins': len(win_times), 'losses': sum(r['loss'] for r in rows),
            'truncated': sum(r['truncated'] for r in rows),
            'mean_episode_return': float(np.mean([r['episode_return'] for r in rows])) if rows else None,
            'mean_win_seconds': sum(win_times) / len(win_times) if win_times else None,
            'mean_net_score': float(np.mean([r['net_score'] for r in rows])) if rows else None}


def main(argv=None):
    with ExitStack() as resources:
        _train(argv, resources)


def training_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('examples') / 'race_to_11_config.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--history-pool', type=Path, help='Persistent opponent directory')
    parser.add_argument('--history-rate', type=float, help='Historical episode probability (0 disables)')
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--model-seed', type=int, default=0)
    parser.add_argument('--architecture', choices=NETWORKS,
                        help='Fresh network (default mlp). Use attention to upgrade a roles checkpoint.')
    parser.add_argument('--checkpoint', type=Path, help='Weights-only warm start, not exact training resume')
    parser.add_argument('--restore-learner', action='store_true',
                        help='Also restore target weights, Adam state and update counter. Replay starts empty.')
    parser.add_argument('--eval-seed', type=int, help='First evaluation seed, defaults to training seed + 1000000')
    parser.add_argument('--gamma', type=float, help='Per-command discount, defaults to 1 for a timed win reward')
    parser.add_argument('--shot-clock-urgency', action=argparse.BooleanOptionalAction, default=False,
                        help='Add 1/(shot_clock+1) to the state, preserving existing checkpoint weights')
    parser.add_argument('--basket-relative', action=argparse.BooleanOptionalAction, default=False,
                        help='Add player distances and explicit action angles relative to the attacked basket')
    parser.add_argument('--n-step', type=int, help='Poisson rate or fixed TD horizon in commands')
    parser.add_argument('--td-mode', choices=('poisson', 'legacy'),
                        help='Sample positive Poisson horizons or use the original one/n-step scheme')
    parser.add_argument('--td-max-steps', type=int, help='Poisson replay lookahead cap (default max(32, 2*n))')
    parser.add_argument('--one-step-weight', type=float,
                        help='Fraction of TD loss from one-step targets, remainder from --n-step')
    parser.add_argument('--position-potential', type=float, default=0., help='Ball position weight (0 disables)')
    parser.add_argument('--position-decay-ft', type=float, default=20., help='Position exponential decay length')
    parser.add_argument('--shot-potential', type=float, default=0., help='Expected field goal points weight (0 disables)')
    parser.add_argument('--shot-neutral-points', type=float, default=.9, help='Expected points for zero shot potential')
    parser.add_argument('--include-shot-estimates', action='store_true',
                        help='Request Kernel shot estimates even with shot shaping disabled')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--warmup', type=int, default=512)
    parser.add_argument('--replay-capacity', type=int, default=10000)
    parser.add_argument('--scoring-replay-samples', type=int, default=0,
                        help='Samples per batch from scoring windows (0 disables)')
    parser.add_argument('--scoring-events-per-slot', type=int, default=0,
                        help='Unlock one scoring sample per N scoring events (0 uses fixed quota)')
    parser.add_argument('--scoring-replay-window', type=int, default=14,
                        help='Commands per scoring window, including the command that resolves the score')
    parser.add_argument('--scoring-replay-capacity', type=int, default=4096,
                        help='Maximum number of transitions retained in the scoring pool')
    parser.add_argument('--terminal-replay-samples', type=int, default=0,
                        help='Samples reserved for true-terminal experience per batch (0 disables)')
    parser.add_argument('--terminal-games-per-slot', type=int, default=0,
                        help='Unlock one terminal sample per N decisive games (0 uses fixed quota)')
    parser.add_argument('--terminal-replay-window', type=int, default=32,
                        help='Keep up to this many final steps from each match that reaches the target score')
    parser.add_argument('--terminal-replay-capacity', type=int, default=4096,
                        help='Maximum number of transitions retained in the terminal replay pool')
    parser.add_argument('--update-every', type=int, default=4)
    parser.add_argument('--target-interval', type=int, default=250)
    parser.add_argument('--epsilon-start', type=float, default=1.0)
    parser.add_argument('--epsilon-end', type=float, default=0.2)
    parser.add_argument('--epsilon-decay-steps', type=int, default=10000)
    parser.add_argument('--continuous-samples', type=parse_sample_budget, default=4,
                        help='Positive joint draw count or product for dimension-based sampling')
    parser.add_argument('--checkpoint-every', type=int, default=2000)
    parser.add_argument('--match-logs', action=argparse.BooleanOptionalAction, default=False,
                        help='Save per-game statistics and compressed command logs for training and evaluation')
    parser.add_argument('--eval-games', type=int, default=4,
                        help='Paired games at initialization, each checkpoint and the end (0 disables)')
    parser.add_argument('--eval-max-steps', type=int, help='Override the evaluation command cap')
    parser.add_argument('--fast-training', action=argparse.BooleanOptionalAction, default=False,
                        help='Use sampled TD and four trainer threads unless overridden')
    parser.add_argument('--sample-td', action=argparse.BooleanOptionalAction, default=None,
                        help='Sample one TD horizon per replay draw')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--torch-threads', type=int)
    parser.add_argument('--eval-workers', type=int, help='Parallel evaluation games (defaults to env-workers)')
    parser.add_argument('--env-workers', type=int, default=1, help='Concurrent Kernel matches during training')
    parser.add_argument('--setup-defense', type=Path, help='Frozen 5v5 post-setup value checkpoint')
    parser.add_argument('--setup-offense', type=Path, help='Optional frozen offensive proposal checkpoint')
    parser.add_argument('--setup-rounds', type=int, default=0, help='Alternating ascent and defensive response rounds')
    parser.add_argument('--randomize-setup', action=argparse.BooleanOptionalAction, default=False,
                        help='Redraft both teams and randomize half-court positions and matchups by episode seed')
    parser.add_argument('--timeout-score-pace-reward', action='store_true',
                        help='Reward the leader at the game clock limit using projected time to the target score')
    parser.add_argument('--score-shaping', type=float, default=0.0, metavar='SCALE',
                        help='Training reward per point of score margin, offset at game end (timed win, gamma=1)')
    parser.add_argument('--hybrid-reward', action=argparse.BooleanOptionalAction, default=False,
                        help='Keep net-point rewards and add a signed win bonus plus the timed payoff at target score')
    return parser, parser.parse_args(argv)


def _train(argv, resources):
    parser, args = training_arguments(argv)
    if args.restore_learner and not args.checkpoint:
        parser.error('--restore-learner requires --checkpoint')
    if args.eval_seed is None:
        args.eval_seed = args.seed + 1000000
    if not 0 <= args.eval_seed <= 2**31 - max(1, args.eval_games):
        parser.error('Evaluation seed out of range')
    if args.torch_threads is None:
        args.torch_threads = 4 if args.fast_training else 1
    if args.sample_td is None:
        args.sample_td = args.fast_training or args.td_mode == 'poisson'
    if args.eval_workers is None:
        args.eval_workers = args.env_workers
    if args.n_step is None:
        args.n_step = 14 if args.hybrid_reward or args.sample_td or args.fast_training else 1
    if args.td_mode is None:
        args.td_mode = ('poisson' if args.sample_td and args.n_step > 1 and args.one_step_weight is None
                        else 'legacy')
    poisson = args.td_mode == 'poisson'
    if poisson:
        if not args.sample_td or args.one_step_weight is not None:
            parser.error('Poisson TD is incompatible with --no-sample-td or --one-step-weight')
        if args.td_max_steps is None:
            args.td_max_steps = max(32, 2 * args.n_step)
        if not 1 <= args.n_step <= args.td_max_steps <= 512:
            parser.error('Expected 1 <= n-step <= td-max-steps <= 512')
        args.one_step_weight = 0.
    elif args.td_max_steps is not None:
        parser.error('--td-max-steps requires Poisson TD')
    if args.one_step_weight is None:
        args.one_step_weight = .3 if args.sample_td and args.n_step > 1 else 0.
    if not 0 <= args.one_step_weight <= 1:
        parser.error('one-step-weight must be in [0, 1]')
    if not all(math.isfinite(x) and x >= 0 for x in (args.position_potential, args.shot_potential)):
        parser.error('Potential weights must be finite and nonnegative')
    if not math.isfinite(args.position_decay_ft) or args.position_decay_ft <= 0:
        parser.error('position-decay-ft must be finite and positive')
    if not 0 <= args.shot_neutral_points <= 3:
        parser.error('shot-neutral-points must be in [0, 3]')
    for name in ('steps', 'n_step', 'batch_size', 'warmup', 'replay_capacity', 'update_every', 'target_interval',
                 'epsilon_decay_steps', 'checkpoint_every', 'torch_threads', 'env_workers', 'eval_workers',
                 'terminal_replay_window', 'terminal_replay_capacity',
                 'scoring_replay_window', 'scoring_replay_capacity'):
        if getattr(args, name) < 1:
            parser.error(f'{name} must be positive')
    if args.eval_max_steps is not None and args.eval_max_steps < 1:
        parser.error('eval-max-steps must be positive')
    if not 0 <= args.epsilon_end <= args.epsilon_start <= 1:
        parser.error('Expected 0 <= epsilon_end <= epsilon_start <= 1')
    if args.learning_rate <= 0 or args.batch_size > args.replay_capacity or args.warmup > args.replay_capacity:
        parser.error('Invalid learning rate or replay/warmup/batch sizes')
    if min(args.terminal_games_per_slot, args.scoring_events_per_slot) < 0:
        parser.error('Replay events per slot must be nonnegative')
    if not 0 <= args.terminal_replay_samples < args.batch_size:
        parser.error('terminal-replay-samples must be nonnegative and smaller than batch-size')
    if args.terminal_replay_samples and args.terminal_replay_capacity < args.terminal_replay_window:
        parser.error('terminal-replay-capacity must be at least terminal-replay-window')
    if args.scoring_replay_samples < 0 or args.scoring_replay_samples + args.terminal_replay_samples > args.batch_size:
        parser.error('scoring-replay-samples must be nonnegative and fit the batch with terminal-replay-samples')
    if args.scoring_replay_samples and args.scoring_replay_capacity < args.scoring_replay_window:
        parser.error('scoring-replay-capacity must be at least scoring-replay-window')
    if args.eval_games < 0 or args.eval_games % 2:
        parser.error('eval-games must be a nonnegative even number for paired seats')
    if not 0 <= args.seed <= 2**31 - args.steps - args.eval_games - 1000001:
        parser.error('seed out of range for training and held-out evaluations')
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if args.shot_potential or args.include_shot_estimates:
        config['include_shot_estimates'] = True
    if 'rosters' not in config:
        parser.error('Training config must explicitly specify rosters')
    if (args.setup_offense or args.setup_rounds) and not args.setup_defense:
        parser.error('Learned setup needs --setup-defense')
    if args.setup_defense and (args.setup_rounds < 0 or [len(t) for t in config['rosters']] != [5, 5]):
        parser.error('Learned setup requires 5v5 and nonnegative --setup-rounds')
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
        if half_life is None:
            parser.error('hybrid-reward requires a timed win reward')
        if args.score_shaping or config.get('timeout_score_pace_reward'):
            parser.error('hybrid-reward is incompatible with score-shaping and timeout-score-pace-reward')
    if args.eval_max_steps is None and not timed_match:
        args.eval_max_steps = 400
    device = select_device(args.device)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(device), flush=True)
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.model_seed)
    setup = None
    if args.setup_defense:
        from formation import FormationPolicy
        with torch.random.fork_rng(devices=[]):
            setup = FormationPolicy(args.setup_defense, args.setup_offense, args.setup_rounds)
    encoder = Encoder()
    if args.checkpoint:
        model = load_model(args.checkpoint, encoder, add_phase_budget=uses_phase_budget,
                           add_shot_clock_urgency=args.shot_clock_urgency, add_basket_relative=args.basket_relative,
                           add_attention=args.architecture == 'attention' and not args.restore_learner,
                           seed=args.model_seed)
        if not args.restore_learner:
            upgrade_buff_weights(model)
    else:
        model = create_model(args.model_seed, architecture=args.architecture or 'mlp',
                             uses_match_clock=timed_match, uses_phase_budget=uses_phase_budget,
                             uses_shot_clock_urgency=args.shot_clock_urgency, uses_basket_relative=args.basket_relative)
    if args.architecture and model.architecture != NETWORKS[args.architecture].architecture:
        if args.restore_learner and args.architecture == 'attention':
            parser.error('Upgrading to attention requires a fresh optimizer. Omit --restore-learner.')
        parser.error('Requested architecture does not match checkpoint')
    args.architecture = next(name for name, cls in NETWORKS.items() if model.architecture == cls.architecture)
    model.to(device)
    if args.history_rate is None:
        eligible = (args.architecture in ('roles', 'attention') and model.uses_basket_relative
                    and model.uses_shot_clock_urgency and model.uses_phase_budget and model.uses_match_clock
                    and [len(t) for t in config['rosters']] == [5, 5])
        args.history_rate = .2 if args.history_pool or (eligible and (DEFAULT_POOL / DATABASE).exists()) else 0.
    if not 0 <= args.history_rate <= 1:
        parser.error('--history-rate must be between 0 and 1')
    history = None
    if args.history_rate:
        args.history_pool = (args.history_pool or DEFAULT_POOL).resolve()
        history = OpponentPool(args.history_pool, args.history_rate, args.seed + 15, encoder, model)
        added = history.import_completed(args.output_dir.resolve().parent)
        print(f'Historical opponents: {len(history.probabilities())} models ({added} imported), '
              f'{args.history_rate:.0%} of episodes')
    if model.uses_match_clock != timed_match:
        parser.error('Checkpoint match-clock inputs do not match this training config')
    if model.uses_phase_budget != uses_phase_budget:
        parser.error('Checkpoint phase-budget input does not match this training config')
    learner = DoubleDQN(model, gamma=args.gamma, learning_rate=args.learning_rate,
                        target_interval=args.target_interval, terminal_on_truncation=timed_match,
                        one_step_weight=args.one_step_weight,
                        poisson_mean=args.n_step if poisson else None,
                        horizon_seed=args.seed + 14 if args.sample_td else None)
    if args.restore_learner:
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if not {'target_state_dict', 'optimizer_state_dict', 'training'} <= saved.keys():
            parser.error('--restore-learner requires a training checkpoint')
        learner.target.load_state_dict(saved['target_state_dict'], strict=True)
        learner.optimizer.load_state_dict(saved['optimizer_state_dict'])
        for group in learner.optimizer.param_groups:
            group['lr'] = args.learning_rate
        learner.updates = saved['training']['updates']
        print(f"Restored learner at step {saved['training']['step']} after {learner.updates} updates. Replay starts empty.", flush=True)
        del saved
    replay = ReplayBuffer(args.replay_capacity)
    returns = MultiStepReturns(args.td_max_steps if poisson else args.n_step, args.gamma,
                               keep_one_step=args.one_step_weight > 0, keep_window=poisson)
    scoring_replay = (ScoringReplay(window=args.scoring_replay_window, capacity=args.scoring_replay_capacity,
        events_per_slot=args.scoring_events_per_slot,
        samples_per_batch=args.scoring_replay_samples) if args.scoring_replay_samples else None)
    terminal_replay = (TerminalReplay(window=args.terminal_replay_window, capacity=args.terminal_replay_capacity,
        events_per_slot=args.terminal_games_per_slot,
        samples_per_batch=args.terminal_replay_samples) if args.terminal_replay_samples else None)
    candidate_rng, behavior_rng, replay_rng = [random.Random(args.seed+i) for i in (11, 12, 13)]
    args.output_dir.mkdir(parents=True, exist_ok=False)  # Never replace another experiment.
    kernel = Path(__file__).resolve().parent.parent / 'Kernel'
    sources = list(Path(__file__).parent.glob('*.py')) + list((kernel/'src').rglob('*.cs'))
    sources += [Path(__file__).with_name('vocabulary.json'), kernel/'bin/Debug/net8.0-windows/BoardGame.dll']
    sources += [p for p in (args.setup_defense, args.setup_offense) if p]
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
                'python': platform.python_version(), 'device': str(device),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'source_sha256': {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    if history:
        manifest['initial_opponent_probabilities'] = history.probabilities()
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    save_checkpoint(args.output_dir/'initial.pt', learner, encoder, 0, manifest)
    started = time.monotonic()
    timer = StageTimer(time.perf_counter(), device.type == "cuda")
    print(f'Training {device.type.upper()} Double DQN: {args.steps} steps, {min(args.env_workers, args.steps)} concurrent matches, '
          f'{sum(p.numel() for p in model.parameters()):,} parameters', flush=True)

    workers = min(args.eval_workers, args.eval_games)
    pool = None
    if workers > 1:
        # Reuse processes across checkpoints. Each evaluation finishes before the next update.
        pool = resources.enter_context(ProcessPoolExecutor(max_workers=workers, initializer=_init_eval_worker,
            mp_context=multiprocessing.get_context("spawn") if device.type == "cuda" else None))

    def evaluate_weights(label):
        print(f'Evaluating {label} against the fixed random opponent...', flush=True)
        eval_model = copy.deepcopy(model).cpu() if pool and device.type == "cuda" else model
        result = evaluate(eval_model, encoder, config, games=args.eval_games, max_steps=args.eval_max_steps,
                          seed=args.eval_seed, samples=args.continuous_samples, hybrid=args.hybrid_reward, pool=pool, setup=setup,
                          log_dir=args.output_dir/'matches'/'evaluation'/label if args.match_logs else None)
        (args.output_dir/f'evaluation_{label}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(f"Evaluation {label}  W/L/T={result['wins']}/{result['losses']}/{result['truncated']} "
              f"net={result['mean_net_score']:+.2f} return={result['mean_episode_return']:+.3f}", flush=True)
        if label != 'before' and history and learner.updates:
            if history.add(learner.online, args.output_dir, step, result):
                print(f'Added historical opponent at step {step}', flush=True)

    if args.eval_games:
        timer.call('evaluation', evaluate_weights, 'before')
    step, episodes, score_events, reward_events, training_reward_events = 0, 0, 0, 0, 0
    replay_rows = nonzero_returns = 0
    samples_drawn = nonzero_samples_drawn = 0

    def replay_metrics():
        result = {'samples_drawn': samples_drawn, 'nonzero_samples_drawn': nonzero_samples_drawn}
        if poisson:
            result['td_horizon_draws'] = dict(sorted(learner.horizons.items()))
        elif args.sample_td:
            result['td_horizon_draws'] = {'one_step': learner.short_draws, 'n_step': learner.long_draws}
        if scoring_replay is not None:
            result['scoring_replay'] = scoring_replay.metrics()
        if terminal_replay is not None:
            result['terminal_replay'] = terminal_replay.metrics()
        return result

    latest_update, status = None, 'running'
    try:
        transitions = collect_transitions(model, encoder, config, args, candidate_rng, behavior_rng,
                                          setup=setup, history=history, timer=timer)
        with (args.output_dir/'metrics.jsonl').open('x', encoding='utf-8') as metrics, closing(transitions):
            for step, epsilon, episode, transition, scored, report in transitions:
                rows = returns.observe(episode, transition, episode_ended=report is not None)
                if scoring_replay is not None:
                    scoring_replay.observe(episode, rows, scored=scored, episode_ended=report is not None)
                for row in rows:
                    replay.add(row)
                    replay_rows += 1
                    nonzero_returns += int(row.training_reward != 0)
                    if terminal_replay is not None:
                        terminal_replay.observe(episode, row, episode_ended=report is not None and row is rows[-1])
                score_events += scored
                reward_events += int(transition.reward != 0)
                training_reward_events += int(transition.training_reward != 0)
                if len(replay) >= max(args.warmup, args.batch_size) and step % args.update_every == 0:
                    batch = timer.call('sampling', sample_batch, replay, args.batch_size, replay_rng,
                                         terminal=terminal_replay, scoring=scoring_replay)
                    latest_update = timer.call('update', learner.update, batch)
                    samples_drawn += len(batch)
                    nonzero_samples_drawn += sum(item.reward != 0 for item in batch)
                    metrics.write(json.dumps({'type':'update', 'step':step, **latest_update})+'\n')
                if step % 250 == 0:
                    row = {'type':'progress', 'step':step, 'episode':episode, 'epsilon':epsilon,
                           'replay_size':len(replay), 'score_events':score_events, 'nonzero_reward_transitions':reward_events,
                           'nonzero_training_reward_transitions':training_reward_events,
                           'replay_rows_added':replay_rows, 'nonzero_replay_returns':nonzero_returns,
                           'elapsed_seconds':time.monotonic()-started, 'last_update':latest_update}
                    row['timing'] = timer.snapshot()
                    row.update(replay_metrics())
                    metrics.write(json.dumps(row)+'\n')
                    metrics.flush()
                    print(json.dumps(row), flush=True)
                checkpoint_due = step % args.checkpoint_every == 0
                if checkpoint_due:
                    timing_path = args.output_dir/f'timing_{step:07d}.json'
                    timing_path.write_text(json.dumps(dict(step=step, **timer.snapshot()), indent=2), encoding='utf-8')
                    timer.call('checkpoint', save_checkpoint, args.output_dir/f'step_{step:07d}.pt', learner, encoder, step, manifest)
                if checkpoint_due and args.eval_games and step < args.steps:
                    timer.call('evaluation', evaluate_weights, f'step_{step:07d}')
                if report is not None:
                    episodes += 1
                    metrics.write(json.dumps(report)+'\n')
                    metrics.flush()
                    print(json.dumps(report), flush=True)
        if args.eval_games:
            timer.call('evaluation', evaluate_weights, 'after')
        status = 'completed'
    except BaseException as error:
        status = f'failed: {type(error).__name__}: {error}'
        raise
    finally:
        timer.call('checkpoint', save_checkpoint, args.output_dir/'latest.pt', learner, encoder, step, manifest)
        summary = {'device':str(device), 'status':status, 'steps':step, 'updates':learner.updates, 'episodes':episodes,
                   'nonzero_reward_transitions':reward_events, 'score_events':score_events,
                   'nonzero_training_reward_transitions':training_reward_events,
                   'replay_rows_added':replay_rows, 'nonzero_replay_returns':nonzero_returns,
                   'elapsed_seconds':time.monotonic()-started,
                   'last_update':latest_update}
        summary['timing'] = timer.snapshot()
        summary.update(replay_metrics())
        if history:
            summary['opponent_probabilities'] = history.probabilities()
            summary['auto_enrollment'] = True
        (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Weights saved to {args.output_dir / "latest.pt"}', flush=True)


if __name__ == '__main__':
    main()
