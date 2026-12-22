"""Distill the two half-court value functions and time end-to-end placement."""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from encoder import COURT_FRAME, Encoder, observation_options
from environment import GameEnvironment
from formation import (MATCHUPS, VERSION, SHARED_VERSION, IntrinsicPlayer, SetupValue, context, defend, load_head, move, optimize,
                       place_defense, responses, starting_attacks, vocabulary, wire)
from learning import encode_candidates
from model import AttentionQNetwork, candidate_scores, load_model
from rollout import match_config

CONFIG = Path(__file__).parent / 'examples/race_to_11_5v5_config.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings(seed):
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    return match_config(dict(config, randomize_setup=True, include_shot_estimates=True), seed)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding='utf-8')


def random_plan(generator, *, concentrated=False):
    """Vary the handler, spacing and coverage, including many-to-one assignments."""
    h = int(torch.randint(5, (), generator=generator))
    attack = starting_attacks(generator)[h:h+1]
    others = [i for i in range(5) if i != h]
    attack[0, others] = attack[0, others][torch.randperm(4, generator=generator)]
    attack[0, h, 1] *= 5
    if concentrated:
        # Search often visits triple teams and heavier coverage, rare under uniform sampling.
        targets = torch.randperm(5, generator=generator)
        targets[:int(torch.randint(3, 6, (), generator=generator))] = int(targets[0])
        index = sum(int(v) * 5**i for i, v in enumerate(targets[torch.randperm(5, generator=generator)]))
    elif torch.rand((), generator=generator) < .5:
        index = int(torch.randint(len(MATCHUPS), (), generator=generator))
    else:
        index = sum(int(v) * 5**i for i, v in enumerate(torch.randperm(5, generator=generator)))
    guards = place_defense(attack, torch.tensor([[index]]))[:, 0]
    guards = move(guards, torch.randn(guards.shape, generator=generator), 5., fixed=attack)
    return wire(attack[0], h, guards[0], MATCHUPS[index])


class Teacher:
    def __init__(self, path, samples):
        self.encoder = Encoder()
        self.model = load_model(path, self.encoder).eval().requires_grad_(False)
        self.options = observation_options(self.model)
        self.samples = samples

    @torch.no_grad()
    def greedy(self, obs, rng):
        state, actions, vectors = encode_candidates(obs, self.encoder, rng, self.samples, **self.options)
        scores = candidate_scores(self.model, torch.from_numpy(state)[None], torch.from_numpy(vectors),
                                  [len(actions)])
        if not torch.isfinite(scores).all():
            raise ValueError('Non-finite teacher prediction')
        i = int(scores.argmax())
        return float(scores[i]), actions[i]


def collect(args, teacher):
    generator = torch.Generator().manual_seed(args.seed)
    rows = []
    pending = []

    def choose(request):
        plan = random_plan(generator, concentrated=len(rows) % 4 == 3)
        pending.append((*context(request), torch.tensor(plan['offense']), torch.tensor(plan['handler']),
                        torch.tensor(plan['defense']), torch.tensor(plan['matchups'])))
        return plan

    def record(value, group):
        if len(pending) != 1:
            raise RuntimeError('Expected one setup for the next offensive decision')
        rows.append((*pending.pop(), torch.tensor(value), torch.tensor(group)))

    with GameEnvironment(setup_policy=choose) as env:
        for group in range(args.openings):
            seed = args.seed + group
            config = settings(seed)
            for _ in range(args.variants):
                obs = env.sample_setup(seed=seed, config=config)
                value, _ = teacher.greedy(obs, random.Random(seed))
                record(value, group)
            if (group + 1) % 256 == 0:
                print(f'{group+1} opening seeds, {len(rows)} labels', flush=True)

        # Optional real possessions add fatigue, changing scores, clock and active effects.
        for game in range(args.games):
            group = args.openings + game
            seed = args.seed + group
            rng = random.Random(seed)
            obs, _ = env.reset(seed=seed, config=settings(seed))
            while True:
                value, action = teacher.greedy(obs, rng)
                if pending:
                    if obs['decision_side'] != obs['state']['current_offense_side']:
                        raise RuntimeError('Expected offense after setup')
                    record(value, group)
                obs, _, done, cutoff, _ = env.step(action)
                if done or cutoff:
                    pending.clear()
                    break
    return tuple(torch.stack(col) for col in zip(*rows))


def distill(rows, defense, args):
    players, glob, attack, handler = rows[:4]
    targets = []
    for i in range(0, len(attack), 4):
        part = slice(i, i+4)
        ctx = (players[part], glob[part])
        if all(torch.equal(x, x[:1].expand_as(x)) for x in ctx):
            ctx = tuple(x[:1] for x in ctx)
        _, _, q = responses(defense, ctx, attack[part], handler[part], top=args.top, steps=args.steps)
        targets.append(q.amin(1))
        if (i+4) % 256 == 0:
            print(f'{min(i+4, len(attack))} defensive responses', flush=True)
    return players, glob, attack, handler, torch.cat(targets), rows[-1]


def fit(role, rows, args, source, intrinsic=None):
    *features, targets, groups = rows
    # The same frozen Q weights can produce different labels under different input frames.
    teacher_info = dict(teacher_sha256=source)
    if role == 'defense':
        teacher_info['q_court_frame'] = COURT_FRAME
    # Keep all alternatives of one opening and all possessions from one game together.
    validation = groups % 5 == 0
    train = (~validation).nonzero().flatten()
    if not train.numel() or not validation.any():
        raise ValueError('Need independent training and validation groups')
    x_val = [x[validation] for x in features]
    y_val = targets[validation]
    mean = targets[train].mean()
    scale = targets[train].std(unbiased=False).clamp_min(1e-5)
    device = getattr(args, 'device', 'cpu')
    model = SetupValue(role, intrinsic).to(device)
    x_val = [x.to(device) for x in x_val]
    y_val = y_val.to(device)
    mean, scale = mean.to(device), scale.to(device)
    version = SHARED_VERSION if intrinsic is not None else VERSION
    model.center.copy_(mean)
    model.scale.copy_(scale)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    best = float('inf')
    start = time.perf_counter()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in train[torch.randperm(len(train))].split(args.batch):
            prediction = model(*(x[idx].to(device) for x in features))
            loss = F.smooth_l1_loss((prediction - targets[idx].to(device))/scale, torch.zeros_like(prediction))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        with torch.no_grad():
            model.eval()
            pred = torch.cat([model(*xs) for xs in zip(*(x.split(512) for x in x_val))])
            mae = (pred-y_val).abs().mean().item()
        history.append(mae)
        if mae < best:
            best = mae
            best_epoch = epoch
            torch.save(dict(role=role, version=version, vocabulary=vocabulary()[2], weights=model.state_dict(),
                            **teacher_info, epoch=epoch, validation_mae=mae), args.out / 'best.pt')
    elapsed = time.perf_counter() - start
    return dict(**teacher_info, parameters=sum(p.numel() for p in model.parameters()),
                frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                train=len(train), validation=len(y_val),
                baseline_mae=float((mean-y_val).abs().mean()), best_mae=best, epoch=best_epoch,
                fit_seconds=elapsed, examples_per_second=len(train)*args.epochs/elapsed, validation_history=history)


def train(args):
    start = time.perf_counter()
    if args.mode == 'defense':
        source = digest(args.q)
        teacher = Teacher(args.q, args.samples)
        rows = collect(args, teacher)
        intrinsic = (IntrinsicPlayer.from_gameplay(teacher.model.player)
                     if isinstance(teacher.model, AttentionQNetwork) else None)
    else:
        checkpoint = args.defense / 'best.pt'
        defense = load_head(checkpoint, 'defense')
        intrinsic = defense.intrinsic
        source = digest(checkpoint)
        rows = torch.load(args.defense / 'examples.pt', map_location='cpu', weights_only=True)
        rows = distill(rows, defense, args)
    label_time = time.perf_counter()-start
    torch.save(rows, args.out / 'examples.pt')
    stats = fit(args.mode, rows, args, source, intrinsic)
    stats.update(label_seconds=label_time, labels_per_second=len(rows[-1])/label_time,
                 total_seconds=time.perf_counter()-start)
    save_json(args.out / 'metrics.json', stats)
    print(json.dumps({k:v for k,v in stats.items() if k != 'validation_history'}, indent=2))


def possession(teacher, config, seed, plan):
    """Play through the first change of possession with the frozen Q policy on both sides."""
    rng = random.Random(seed)
    with GameEnvironment(setup_policy=lambda _: plan) as env:
        obs, _ = env.reset(seed=seed, config=config)
        side = obs['decision_side']
        while True:
            _, action = teacher.greedy(obs, rng)
            obs, _, done, cutoff, info = env.step(action)
            if done or cutoff or obs['state']['current_offense_side'] != side:
                return dict(points=obs['state']['score'][side], steps=info['step_id'], cutoff=cutoff)


def benchmark(args):
    """Measure paired opening searches and ask the unmodified Q teacher to check each plan."""
    teacher = Teacher(args.q, args.samples)
    for folder, source in ((args.defense, args.q), (args.offense, args.defense / 'best.pt')):
        if digest(source) != json.loads((folder/'metrics.json').read_text())['teacher_sha256']:
            raise ValueError(f'Teacher does not match {folder}')
    d = load_head(args.defense / 'best.pt', 'defense')
    o = load_head(args.offense / 'best.pt', 'offense')
    search = dict(top=args.top, steps=args.steps)
    elapsed = {name: [] for name in ('defense', 'alternating', 'distilled', 'verify')}
    records = []
    started = time.perf_counter()

    def measure(name, operation):
        start = time.perf_counter()
        result = operation()
        elapsed[name].append(1000*(time.perf_counter()-start))
        return result

    live = []
    with GameEnvironment() as env:
        for trial in range(-1, args.trials):
            seed = args.seed + 1_000_000 + trial
            rng = torch.Generator().manual_seed(seed)
            config = settings(seed)
            baseline = random_plan(rng)
            starts = starting_attacks(rng)
            h = baseline['handler']
            starts[h] = torch.tensor(baseline['offense'])
            inputs = []

            def choose(request):
                if not inputs:
                    inputs.extend(x[None] for x in context(request))
                return plan

            def verify():
                obs = env.sample_setup(seed=seed, config=config)
                return teacher.greedy(obs, random.Random(seed))[0]

            env.setup_policy = choose
            plan = baseline
            original = verify()
            plan = measure('defense', lambda: defend(d, inputs, starts[h], h, **search))
            defended = measure('verify', verify)
            plans = {'baseline': baseline, 'defended': plan}
            plan, _ = measure('alternating', lambda: optimize(d, inputs, starts, rounds=args.rounds, **search))
            alternating = verify()
            plans['alternating'] = plan
            plan, _ = measure('distilled', lambda: optimize(d, inputs, starts, offense=o, rounds=0, **search))
            distilled = verify()
            plans['distilled'] = plan
            if trial >= 0:
                records.append(dict(seed=seed, baseline=original, defended=defended,
                                    alternating=alternating, distilled=distilled))
                if trial < args.possessions:
                    live.append((seed, config, plans))
    report = dict(trials=args.trials, total_seconds=time.perf_counter()-started,
                  median_ms={k:statistics.median(v[1:]) for k,v in elapsed.items()},
                  mean_legal_q={k:statistics.mean(r[k] for r in records)
                                for k in ('baseline','defended','alternating','distilled')})
    save_json(args.out / 'trials.json', records)
    if live:
        start = time.perf_counter()
        games = []
        for seed, config, plans in live:
            games.append({name: possession(teacher, config, seed, plan) for name, plan in plans.items()})
        save_json(args.out / 'possessions.json', games)
        report['possession_seconds'] = time.perf_counter() - start
        report['points_per_possession'] = {name: statistics.mean(g[name]['points'] for g in games)
                                           for name in games[0]}
    save_json(args.out / 'metrics.json', report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['defense', 'offense', 'benchmark'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--q', type=Path, help='Frozen gameplay checkpoint')
    parser.add_argument('--defense', type=Path, help='Defense training directory')
    parser.add_argument('--offense', type=Path, help='Offense training directory')
    parser.add_argument('--seed', type=int, default=365100)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--openings', type=int, default=256, help='Number of independent opening seeds')
    parser.add_argument('--variants', type=int, default=4, help='Alternatives per seed')
    parser.add_argument('--games', type=int, default=0, help='Extra live self-play games')
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--top', type=int, default=16, help='Assignments to refine after scoring all 3125')
    parser.add_argument('--steps', type=int, default=4, help='Defensive gradient steps')
    parser.add_argument('--rounds', type=int, default=1, help='Alternating offensive steps')
    parser.add_argument('--trials', type=int, default=24)
    parser.add_argument('--possessions', type=int, default=0, help='Paired openings to play out per method')
    args = parser.parse_args()
    if not 0 <= args.possessions <= args.trials:
        parser.error('Use between zero and --trials possessions')
    required = {'defense':['q'], 'offense':['defense'], 'benchmark':['q','defense','offense']}
    for key in required[args.mode]:
        if not getattr(args, key):
            parser.error(f'--{key} required')
    if min(args.threads, args.variants, args.samples, args.epochs, args.batch, args.top, args.trials) < 1 or (
            args.top > len(MATCHUPS) or min(args.steps, args.rounds, args.games, args.openings) < 0 or
            args.lr <= 0 or args.openings+args.games < 2):
        parser.error('Invalid search or training budget')
    if args.mode != 'benchmark':
        from training_device import select_device
        args.device = str(select_device(args.device))
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / 'settings.json', vars(args))
    if args.mode == 'benchmark':
        benchmark(args)
    else:
        train(args)


if __name__ == '__main__':
    main()
