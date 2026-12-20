"""Capture fixed offensive decisions and compare online Q scores across checkpoints."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

import torch

from encoder import Encoder, _to_basket, encode_observation_state, observation_options
from environment import GameEnvironment
from learning import choose_index, encode_candidates
from model import candidate_scores, load_model
from rollout import match_config
from train import choose_action

ROOT = Path(__file__).resolve().parent
BANDS = ('under20', '20-30', '30-40', '40plus')


def capture(run, step, encoder, count=10):
    manifest = json.loads((run / 'manifest.json').read_text())
    args = manifest['arguments']
    model = load_model(run / f'step_{step:07}.pt', encoder).eval()
    buckets = {band: [] for band in BANDS}
    for game in range(4):
        limit = (game + 1) * count
        seed = args['eval_seed'] + 1000 + game
        side = game % 2
        rng, opponent = random.Random(seed + 21), random.Random(seed + 22)
        config = match_config(manifest['environment'], seed, swap=bool(side))
        seen = set()
        with GameEnvironment() as env:
            obs, _ = env.reset(seed=seed, config=config)
            for turn in range(config['max_steps']):
                if obs['decision_side'] == side:
                    vector, actions, vectors = encode_candidates(
                        obs, encoder, rng, args['continuous_samples'], **observation_options(model))
                    state = obs['state']
                    shoot = next((a for a in actions if a['action_id'] == 'shoot'), None)
                    if shoot and any(a['action_id'] == 'pass' for a in actions) and any(
                            a['action_id'] == 'move' and a['actor'] == shoot['actor'] for a in actions):
                        team = next(t for t in state['teams'] if t['side'] == side)
                        player = team['players'][shoot['actor']['index']]
                        ft = math.hypot(*_to_basket(state, player))
                        band = BANDS[sum(ft >= bound for bound in (20, 30, 40))]
                        key = (obs['match_clock']['elapsed_seconds'], band)
                        if key not in seen and len(buckets[band]) < limit:
                            seen.add(key)
                            buckets[band].append(dict(seed=seed, turn=turn, band=band, feet=ft,
                                player=player['name'], observation=obs, actions=actions))
                    action = actions[choose_index(model, vector, actions, vectors, rng, 0)]
                else:
                    action = choose_action(obs, opponent)
                obs, _, done, cutoff, _ = env.step(action)
                if done or cutoff or all(len(b) == limit for b in buckets.values()):
                    break
        print(seed, {k: len(v) for k, v in buckets.items()}, flush=True)
    if any(not b for b in buckets.values()):
        raise ValueError('Missing distance band. Try a different capture checkpoint.')
    return dict(source=run.name, step=step, cases=sum(buckets.values(), []))


def summarize(actions, values):
    ids = [a['action_id'] for a in actions]
    actor = actions[ids.index('shoot')]['actor']
    shots = {'shoot', 'BoardGame.PullUpShotSkill', 'BoardGame.StepbackShotSkill',
             'BoardGame.SpinMoveShotSkill', 'BoardGame.ToughShotSkill', 'BoardGame.PostUpFadeSkill'}
    best = max(range(len(values)), key=values.__getitem__)
    shoot = max(q for q, name in zip(values, ids) if name == 'shoot')
    shot = max(q for q, name in zip(values, ids) if name in shots)
    other = max(q for q, name in zip(values, ids) if name not in shots)
    return dict(shoot=shoot, best_pass=max(q for q, name in zip(values, ids) if name == 'pass'),
                best_move=max(q for q, a in zip(values, actions)
                              if a['actor'] == actor and a['action_id'] == 'move'),
                best_shot=shot, best_nonshot=other, margin=shot-other,
                shot_selected=int(ids[best] in shots), winner=ids[best], winner_index=best)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def compare(run, suite, output, encoder):
    args = json.loads((run / 'manifest.json').read_text())['arguments']
    paths = [(int(p.stem.split('_')[1]), p) for p in sorted(run.glob('step_*.pt'))]
    if args.get('checkpoint'):
        paths.insert(0, (0, ROOT / args['checkpoint']))
    if not paths:
        raise ValueError('No numbered checkpoints found')
    with gzip.open(suite, 'rb') as stream:
        raw = stream.read()
    cases = json.loads(raw)['cases']
    output.mkdir(parents=True, exist_ok=True)
    rows, summary, previous = [], [], {}
    with gzip.open(output / 'scores.jsonl.gz', 'wt') as scores:
        for step, path in paths:
            model = load_model(path, encoder).eval()
            options = observation_options(model)
            current = []
            for i, case in enumerate(cases):
                obs, actions = case['observation'], case['actions']
                state = encode_observation_state(obs, encoder, **options)
                vectors = encoder.encode_actions(obs['state'], obs['feasible'], actions,
                                                uses_basket_relative=options['uses_basket_relative'])
                q = candidate_scores(model, torch.from_numpy(state)[None], torch.from_numpy(vectors), [len(actions)])
                if not torch.isfinite(q).all():
                    raise ValueError(f'Non-finite Q at {step}, case {i}')
                values = q.tolist()
                print(json.dumps(dict(step=step, case=i, values=values)), file=scores)
                row = dict(step=step, case=i, band=case['band'], feet=case['feet'], player=case['player'],
                           clock=obs['state']['shot_clock'], **summarize(actions, values))
                current.append(row)
            rows.extend(current)
            for band in (*BANDS, 'all'):
                group = [r for r in current if band == 'all' or r['band'] == band]
                means = {key: mean(r[key] for r in group) for key in
                         ('shoot', 'best_pass', 'best_move', 'best_shot', 'best_nonshot', 'margin', 'shot_selected')}
                summary.append(dict(step=step, band=band, n=len(group), **means,
                                    delta_margin=means['margin']-previous[band] if band in previous else None))
                previous[band] = means['margin']
    write_csv(output / 'cases.csv', rows)
    write_csv(output / 'summary.csv', summary)
    (output / 'inputs.json').write_text(json.dumps(dict(suite_sha256=hashlib.sha256(raw).hexdigest(),
        checkpoints={step: str(path) for step, path in paths}), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('suite', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capture-step', type=int, help='Create a new frozen suite before scoring')
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = Encoder()
    if args.capture_step is not None:
        data = capture(args.run, args.capture_step, encoder)
        args.suite.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.suite, 'xt') as stream:
            json.dump(data, stream)
    compare(args.run, args.suite, args.output, encoder)
