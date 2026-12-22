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
DEFEAT_PENALTY = 0.2
MIN_RELATIVE_WEIGHT = .01
MIN_NET_SCORE = 4.0


def qualifies(evaluation):
    """Require a completed random-opponent evaluation, including timeout margins."""
    if not evaluation or not evaluation.get('games'):
        return False
    net = evaluation.get('mean_net_score')
    return isinstance(net, (int, float)) and math.isfinite(net) and net >= MIN_NET_SCORE


def weight_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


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
                result = json.loads(evaluation.read_text())
                if not qualifies(result):
                    continue
                games = result['games']
                candidates.append((path, {(g['seed'], g['learner_side']): g for g in games}))
    if not candidates:
        raise ValueError('No checkpoints with a random-opponent mean net score of at least +4')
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
        selected.setdefault(weight_digest(record['state_dict']), (path, value, net, count))
        if len(selected) == 5:
            break
    if len(selected) != 5:
        raise ValueError('Need five distinct trained checkpoints qualifying at +4 or higher')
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
    policy: torch.nn.Module | None = None


class OpponentPool:
    def __init__(self, directory, rate, seed, encoder, learner):
        self.rate = rate
        self.rng = random.Random(seed)
        self.path = directory / DATABASE
        if not self.path.is_file():
            raise FileNotFoundError(f'Initialize historical opponents first: {self.path}')
        self.encoder = encoder
        self.device = next(learner.parameters()).device
        self.features = observation_options(learner)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS retired (digest TEXT PRIMARY KEY)')
            db.execute('CREATE TABLE IF NOT EXISTS imported (run TEXT PRIMARY KEY)')
        self.prune()

    def _file(self, name):
        path = self.path.parent / (name + '.pt')
        if path.parent != self.path.parent or path.is_symlink():
            raise ValueError(f'Invalid pool filename: {name}')
        return path

    def add(self, model, run, step, evaluation):
        """Publish one distinct online policy. Serialize membership changes with draws."""
        if not qualifies(evaluation):
            return False
        if observation_options(model) != self.features:
            raise ValueError('Incompatible historical opponent inputs')
        digest = weight_digest(model.state_dict())
        name = f'{Path(run).name}_step_{step:07d}_{digest[:12]}'
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT digest FROM opponents WHERE digest=? UNION SELECT digest FROM retired WHERE digest=?',
                          (digest, digest)).fetchone():
                return False
            path = self._file(name)
            db.execute('''INSERT INTO opponents(name,digest,mean_return,net,games,quality)
                          SELECT ?,?,?,?,?,MAX(quality) FROM opponents''',
                       (name, digest, evaluation.get('mean_episode_return'),
                        evaluation['mean_net_score'], len(evaluation['games'])))
            save_model(path, model, self.encoder)
        return True

    def import_completed(self, root):
        """Catch up completed runs from before automatic enrollment, once per pool."""
        added = 0
        for summary in sorted(root.glob('*/summary.json')):
            run = summary.parent
            manifest = run / 'manifest.json'
            if not manifest.exists():
                continue
            args = json.loads(manifest.read_text(encoding='utf-8')).get('arguments', {})
            if not args.get('history_pool') or Path(args['history_pool']).resolve() != self.path.parent.resolve():
                continue
            result = json.loads(summary.read_text(encoding='utf-8'))
            if result.get('status') != 'completed' or result.get('auto_enrollment'):
                continue
            with closing(sqlite3.connect(self.path)) as db, db:
                if db.execute('SELECT 1 FROM imported WHERE run=?', (run.name,)).fetchone():
                    continue
                with torch.random.fork_rng(devices=[]):
                    for path in [*sorted(run.glob('step_*.pt')), run / 'latest.pt']:
                        if not path.is_file():
                            continue
                        label = 'after' if path.stem == 'latest' else path.stem
                        if label == f"step_{result['steps']:07d}":
                            label = 'after'
                        report = run / f'evaluation_{label}.json'
                        if not report.is_file():
                            continue
                        evaluation = json.loads(report.read_text(encoding='utf-8'))
                        if not qualifies(evaluation):
                            continue
                        record = torch.load(path, map_location='cpu', weights_only=True)
                        if record['training']['updates']:
                            added += self.add(load_model(path, self.encoder), run, record['training']['step'], evaluation)
                db.execute('INSERT OR IGNORE INTO imported VALUES(?)', (run.name,))
        return added

    def prune(self):
        """Remove only pool copies below 1% of the maximum softmax weight."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            stale = db.execute('''SELECT name,digest FROM opponents
                                  WHERE quality < (SELECT MAX(quality) FROM opponents) + ?''',
                               (math.log(MIN_RELATIVE_WEIGHT),)).fetchall()
            files = [self._file(name) for name, _ in stale]
            for name, digest in stale:
                db.execute('INSERT INTO retired VALUES(?)', (digest,))
                db.execute('DELETE FROM opponents WHERE name=?', (name,))
        for path in files:
            path.unlink(missing_ok=True)
        return len(files)

    def probabilities(self):
        with closing(sqlite3.connect(self.path)) as db:
            return self._probabilities(db)

    @staticmethod
    def _probabilities(db):
        scores = dict(db.execute('SELECT name, quality FROM opponents ORDER BY name'))
        high = max(scores.values())
        weights = {k: math.exp(q - high) for k, q in scores.items()}
        total = sum(weights.values())
        return {k: w / total for k, w in weights.items()}

    def draw(self):
        if self.rng.random() >= self.rate:
            return None
        # Hold one frozen policy per active match, even if a later win retires it.
        with closing(sqlite3.connect(self.path)) as db, db, torch.random.fork_rng(devices=[]):
            db.execute('BEGIN IMMEDIATE')
            probs = self._probabilities(db)
            name = self.rng.choices(list(probs), weights=list(probs.values()))[0]
            model = load_model(self._file(name), self.encoder)
            if observation_options(model) != self.features:
                raise ValueError(f'Incompatible historical opponent inputs: {name}')
        return Matchup(name, self.rng.randrange(2), probs[name], len(probs), model.eval().requires_grad_(False).to(self.device))

    def finish(self, match, score, terminated):
        if not terminated or score[0] == score[1]:
            return 'unrated'
        won = score[match.learner_side] > score[1-match.learner_side]
        penalty = DEFEAT_PENALTY / (match.size * match.probability) if won else 0.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('''UPDATE opponents SET quality=quality-?, learner_wins=learner_wins+?,
                          learner_losses=learner_losses+? WHERE name=?''',
                       (penalty, int(won), int(not won), match.name))
        if won:
            self.prune()
        return 'win' if won else 'loss'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--pool', type=Path, default=DEFAULT_POOL)
    options = parser.parse_args()
    initialize(options.pool, options.runs)
