import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from encoder import Encoder
from learn import main
from model import create_model
from opponents import Matchup, OpponentPool, initialize
from tests.paths import TEST_OUTPUT


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=TEST_OUTPUT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = self.root / 'pool'
        self.encoder = Encoder()
        features = dict(uses_match_clock=True, uses_phase_budget=True)
        self.model = create_model(**features)
        from model import save_model
        ranked = []
        for i in range(6):
            path = self.root / f'step_{i}.pt'
            save_model(path, create_model(seed=max(i, 1), **features), self.encoder)
            data = torch.load(path, weights_only=True)
            torch.save(dict(data, training={'updates': 1}), path)
            ranked.append(((6-i, 4), path, 16))
        with patch('opponents.ranked_checkpoints', return_value=ranked):
            initialize(self.pool, [])

    def load(self, rate=1):
        return OpponentPool(self.pool, rate, 123, self.encoder, self.model)

    def test_persistent_softmax_and_seat(self):
        pool = self.load()
        self.assertEqual(len(pool.probabilities()), 5)
        self.assertIsNone(self.load(0).draw())
        match = pool.draw()
        self.assertEqual(match.probability, .2)
        self.assertFalse(any(p.requires_grad for p in match.policy.parameters()))
        match = Matchup(match.name, 1, .2, 5)
        self.assertEqual(pool.finish(match, [4, 2], True), 'loss')
        self.assertEqual(pool.finish(match, [4, 8], False), 'unrated')
        self.assertEqual(pool.probabilities()[match.name], .2)
        pool.finish(match, [2, 11], True)
        pool.finish(match, [2, 11], True)  # Both slots sampled before either result.
        self.assertAlmostEqual(self.load().probabilities()[match.name], 1/(1+4*math.exp(.4)))
        # A fresh draw after two defeats has lower probability and a larger penalty.
        p = pool.probabilities()[match.name]
        pool.finish(Matchup(match.name, 1, p, 5), [2, 11], True)
        self.assertAlmostEqual(pool.probabilities()[match.name], 1/(1+4*math.exp(.4 + .2/(5*p))))
        with self.assertRaises(FileExistsError):
            initialize(self.pool, [])

    def test_training_routes_frozen_seat_and_keeps_replay(self):
        output = self.root/'run'
        from learning import choose_index
        with patch('rollout.choose_index', wraps=choose_index) as calls:
            main(['--steps', '20', '--history-pool', str(self.pool), '--history-rate', '1',
                  '--eval-games', '0', '--output-dir', str(output)])
        episode = json.loads((output/'metrics.jsonl').read_text().splitlines()[-1])
        self.assertEqual(episode['learner_result'], 'unrated')
        frozen = [c for c in calls.call_args_list if not next(c.args[0].parameters()).requires_grad]
        self.assertTrue(0 < len(frozen) < 20)
        self.assertTrue(all(c.args[-1] == 0 for c in frozen))
        self.assertEqual(json.loads((output/'summary.json').read_text())['replay_rows_added'], 20)

    def test_enrollment_and_retirement_preserve_live_match(self):
        pool = self.load()
        match = pool.draw()
        with closing(sqlite3.connect(pool.path)) as db, db:
            db.execute('UPDATE opponents SET quality=-8')
            db.execute('UPDATE opponents SET quality=-9 WHERE name=?', (match.name,))
        self.assertEqual(pool.prune(), 0)
        with torch.no_grad():
            next(self.model.parameters()).add_(1)
        old = pool.probabilities()
        qualified = dict(mean_net_score=4, games=[{}, {}])
        for result in (None, {}, dict(qualified, mean_net_score=3.999),
                       dict(qualified, mean_net_score=float('nan')), dict(qualified, games=[])):
            self.assertFalse(pool.add(self.model, 'run', 10, result))
        self.assertTrue(pool.add(self.model, 'run', 15, qualified))
        self.assertFalse(pool.add(self.model, 'run', 20, qualified))
        probs = self.load().probabilities()
        new, = set(probs) - set(old)
        self.assertEqual(probs[new], max(probs[k] for k in old))
        with closing(sqlite3.connect(pool.path)) as db, db:
            db.execute('UPDATE opponents SET quality=-13 WHERE name=?', (match.name,))
        self.assertEqual(pool.prune(), 1)
        self.assertFalse((self.pool / (match.name + '.pt')).exists())
        self.assertNotIn(match.name, self.load().probabilities())
        self.assertFalse(pool.add(match.policy, 'again', 5, qualified))
        self.assertFalse(match.policy.training)
        self.assertEqual(pool.finish(match, [11, 0], True), 'win' if match.learner_side == 0 else 'loss')

    def test_checkpoint_and_off_cycle_final_and_backfill(self):
        output = self.root/'run'
        def result(net):
            return dict(mean_net_score=net, mean_episode_return=.5, games=[{}, {}],
                        wins=1, losses=0, truncated=1)
        with patch('learn.evaluate', side_effect=[result(6), result(3.99), result(4), result(5)]):
            main(['--steps', '9', '--checkpoint-every', '4', '--warmup', '1', '--batch-size', '1',
                  '--update-every', '1', '--eval-games', '2', '--model-seed', '42',
                  '--history-pool', str(self.pool), '--history-rate', '1', '--output-dir', str(output)])
        pool = self.load()
        names = pool.probabilities()
        self.assertEqual(len(names), 7)
        for step in (8, 9):
            self.assertTrue(any(k.startswith(f'run_step_{step:07d}_') for k in names))
        self.assertEqual(pool.import_completed(self.root), 0)
        legacy = self.root/'old'
        legacy.mkdir()
        (legacy/'manifest.json').write_bytes((output/'manifest.json').read_bytes())
        checkpoint = torch.load(output/'latest.pt', weights_only=True)
        next(iter(checkpoint['state_dict'].values())).add_(1)
        torch.save(checkpoint, legacy/'latest.pt')
        self.assertEqual(pool.import_completed(self.root), 0)
        (legacy/'summary.json').write_text('{"status":"completed","steps":9}')
        (legacy/'evaluation_after.json').write_text(json.dumps(result(4)))
        (legacy/'step_0000004.pt').write_bytes((output/'step_0000004.pt').read_bytes())
        (legacy/'evaluation_step_0000004.json').write_text(json.dumps(result(3.99)))
        self.assertEqual(pool.import_completed(self.root), 1)
        self.assertEqual(pool.import_completed(self.root), 0)
        self.assertEqual(len(pool.probabilities()), 8)
