"""Persistent historical opponents for 5v5 self-play (OpenAI Five, equation 14)."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import mean

import torch

from encoder import Encoder, observation_options
from model import load_model, save_model

ROOT = Path(__file__).resolve().parent
DEFAULT_POOL = ROOT / 'artifacts' / 'opponents'
DATABASE = 'pool.sqlite3'


def ranked_checkpoints(runs):
    """Compare updated snapshots on identical seed/side pairs using current game rules."""
    kernel = ROOT.parent / 'Kernel'
    rules = [p for folder in ('Core', 'Skills', 'Buffs', 'Transform')
             for p in (kernel / 'src' / folder).rglob('*.cs')]
    candidates = []
    environment = None
    for run in runs:
        manifest = json.loads((run / 'manifest.json').read_text())
        config = manifest['environment']
        args = manifest['arguments']
        files = rules + [kernel / path for team in config['rosters'] for path in team]
        hashes = {Path(k).name: v for k, v in manifest['source_sha256'].items()}
        if any(hashes.get(p.name) != hashlib.sha256(p.read_bytes()).hexdigest() for p in files):
            raise ValueError(f'Gameplay rules or roster changed since {run}')
        if not args['hybrid_reward'] or (environment is not None and config != environment):
            raise ValueError('Use comparable hybrid-reward runs with the same environment')
        environment = config
        for path in sorted(run.glob('step_*.pt')):
            step = int(path.stem[5:])
            label = 'after' if step == args['steps'] else path.stem
            evaluation = run / f'evaluation_{label}.json'
            if evaluation.exists():
                games = json.loads(evaluation.read_text())['games']
                candidates.append((path, {(g['seed'], g['learner_side']): g for g in games}))
    if not candidates:
        raise ValueError('No evaluated checkpoints')
    common = set.intersection(*(set(g) for _, g in candidates))
    if not common or any((s, 1-side) not in common for s, side in common):
        raise ValueError('No common paired evaluation set')
    for key in common:
        if any(g[key].get('rosters') != candidates[0][1][key].get('rosters') for _, g in candidates):
            raise ValueError('Mismatched evaluation rosters')
    def score(games):
        return tuple(mean(games[k][metric] for k in common) for metric in ('episode_return', 'net_score'))
    return sorted(((score(g), path, len(common)) for path, g in candidates), reverse=True)


def initialize(directory, runs):
    if (directory / DATABASE).exists():
        raise FileExistsError('Pool already initialized. Use a new directory to reseed.')
    encoder = Encoder()
    selected = {}
    for (value, net), path, count in ranked_checkpoints(runs):
        record = torch.load(path, map_location='cpu', weights_only=True)
        if not record['training']['updates']:
            continue
        digest = hashlib.sha256()
        for name, tensor in sorted(record['state_dict'].items()):
            digest.update(name.encode())
            digest.update(tensor.numpy().tobytes())
        selected.setdefault(digest.hexdigest(), (path, value, net, count))
        if len(selected) == 5:
            break
    if len(selected) != 5:
        raise ValueError('Need five distinct trained checkpoints')
    directory.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(directory / DATABASE)) as db, db:
        db.execute('''CREATE TABLE opponents (
            name TEXT PRIMARY KEY, digest TEXT UNIQUE, mean_return REAL, net REAL, games INTEGER,
            quality REAL DEFAULT 0, learner_wins INTEGER DEFAULT 0, learner_losses INTEGER DEFAULT 0)''')
        for digest, (path, value, net, count) in selected.items():
            name = path.parent.name + '_' + path.stem
            save_model(directory / (name + '.pt'), load_model(path, encoder), encoder)
            db.execute('INSERT INTO opponents(name,digest,mean_return,net,games) VALUES(?,?,?,?,?)',
                       (name, digest, value, net, count))
            print(name, count, round(value, 6), net)


@dataclass(frozen=True)
class Matchup:
    name: str
    learner_side: int
    probability: float
    size: int


class OpponentPool:
    def __init__(self, directory, rate, seed, encoder, learner):
        self.rate = rate
        self.rng = random.Random(seed)
        self.path = directory / DATABASE
        if not self.path.is_file():
            raise FileNotFoundError(f'Initialize historical opponents first: {self.path}')
        self.models = {}
        with torch.random.fork_rng(devices=[]):
            for name in self.probabilities():
                model = load_model(directory / (name + '.pt'), encoder)
                if observation_options(model) != observation_options(learner):
                    raise ValueError(f'Incompatible historical opponent inputs: {name}')
                self.models[name] = model.eval().requires_grad_(False)

    def probabilities(self):
        with closing(sqlite3.connect(self.path)) as db:
            scores = dict(db.execute('SELECT name, quality FROM opponents ORDER BY name'))
        high = max(scores.values())
        weights = {k: math.exp(q - high) for k, q in scores.items()}
        total = sum(weights.values())
        return {k: w / total for k, w in weights.items()}

    def draw(self):
        if self.rng.random() >= self.rate:
            return None
        probs = self.probabilities()
        name = self.rng.choices(list(probs), weights=list(probs.values()))[0]
        return Matchup(name, self.rng.randrange(2), probs[name], len(probs))

    def finish(self, match, score, terminated):
        if not terminated or score[0] == score[1]:
            return 'unrated'
        won = score[match.learner_side] > score[1-match.learner_side]
        penalty = .01 / (match.size * match.probability) if won else 0.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('''UPDATE opponents SET quality=quality-?, learner_wins=learner_wins+?,
                          learner_losses=learner_losses+? WHERE name=?''',
                       (penalty, int(won), int(not won), match.name))
        return 'win' if won else 'loss'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--pool', type=Path, default=DEFAULT_POOL)
    options = parser.parse_args()
    initialize(options.pool, options.runs)
