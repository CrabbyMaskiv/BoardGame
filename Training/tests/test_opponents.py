import json
import math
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
            ranked.append(((6-i, 0), path, 16))
        with patch('opponents.ranked_checkpoints', return_value=ranked):
            initialize(self.pool, [])

    def load(self, rate=1):
        return OpponentPool(self.pool, rate, 123, self.encoder, self.model)

    def test_persistent_softmax_and_seat(self):
        pool = self.load()
        self.assertEqual(len(pool.models), 5)
        self.assertIsNone(self.load(0).draw())
        match = pool.draw()
        self.assertEqual(match.probability, .2)
        self.assertFalse(any(p.requires_grad for p in pool.models[match.name].parameters()))
        match = Matchup(match.name, 1, .2, 5)
        self.assertEqual(pool.finish(match, [4, 2], True), 'loss')
        self.assertEqual(pool.finish(match, [4, 8], False), 'unrated')
        self.assertEqual(pool.probabilities()[match.name], .2)
        pool.finish(match, [2, 11], True)
        pool.finish(match, [2, 11], True)  # Both slots sampled before either result.
        self.assertAlmostEqual(self.load().probabilities()[match.name], 1/(1+4*math.exp(.02)))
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
