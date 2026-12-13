import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from encoder import Encoder
from model import create_model, load_model, save_model
from pretrain import load_game, main
from tests.paths import TEST_OUTPUT, TRAINING_ROOT


class MonteCarloPretrainTests(unittest.TestCase):
    def test_collect_and_fit_completed_games_with_fixed_shooter(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            root = Path(directory)
            shooter = root / 'shooter.json'
            shooter.write_text(json.dumps({'Name': 'Shooter', 'Shooting': 100, 'Handling': 100,
                                           'Vertical': 100, 'StaminaMax': 50}))
            config = json.loads((TRAINING_ROOT / 'examples/race_to_11_5v5_config.json').read_text())
            config.update(rosters=[[str(shooter), None, None, None, None] for _ in range(2)],
                          target_score=1, max_game_seconds=1)
            config_path = root / 'config.json'
            config_path.write_text(json.dumps(config))
            encoder = Encoder()
            model = create_model(uses_match_clock=True, uses_phase_budget=True)
            checkpoint = root / 'initial.pt'
            save_model(checkpoint, model, encoder)
            dataset = root / 'games'
            choices = iter(['shoot', 'proceed', 'proceed'] * 2 + ['proceed'] * 4)

            def fixed_action(model, state, actions, vectors, rng, epsilon):
                name = next(choices)
                return next(i for i, action in enumerate(actions) if action['action_id'] == name)

            with patch('pretrain.choose_index', side_effect=fixed_action):
                main(['collect', '--config', str(config_path), '--checkpoint', str(checkpoint),
                      '--output-dir', str(dataset), '--games', '4', '--seed', '123', '--keep-timeout', '.5', '--log-steps'])
            summary = json.loads((dataset / 'summary.json').read_text())
            self.assertEqual(summary['decisive_games'], 2)
            self.assertEqual(summary['timeout_games'], 1)
            payoff = 2 ** (-1 / 150)
            for game in summary['retained'][:2]:
                _, _, targets = load_game(dataset, game, model)
                np.testing.assert_allclose(targets, [payoff, payoff, -payoff])
            _, _, targets = load_game(dataset, summary['retained'][2], model)
            np.testing.assert_array_equal(targets, [0, 0])
            matches = [json.loads(line) for line in (dataset / 'matches.jsonl').read_text().splitlines()]
            self.assertEqual([game['retained'] for game in matches], [True, True, True, False])
            self.assertEqual([game['lineup_by_side'] for game in matches], [[0, 1], [1, 0]] * 2)
            self.assertEqual(sum(matches[0]['possessions_started']), 1)
            self.assertEqual(matches[0]['scoring'][0]['points'], 3)
            balance = json.loads((dataset / 'balance.json').read_text())
            self.assertEqual(balance['games'], 4)
            self.assertEqual(balance['by_side'][0]['points'], 6)
            self.assertEqual(balance['by_lineup'][0]['wins'], 1)
            self.assertEqual(balance['by_lineup_and_side'][0][1]['games'], 2)
            steps = [json.loads(line) for line in (dataset / 'match_steps.jsonl').read_text().splitlines()]
            self.assertEqual(len(steps), 10)
            self.assertEqual(steps[-1]['game'], 4)
            self.assertEqual(steps[-1]['termination_reason'], 'max_game_seconds')
            self.assertEqual(steps[-1]['after']['score'], [0, 0])
            self.assertEqual(len(steps[-1]['after']['players']), 10)

            output = root / 'fit'
            main(['fit', '--dataset', str(dataset), '--checkpoint', str(checkpoint),
                  '--output-dir', str(output), '--epochs', '1'])
            report = json.loads((output / 'summary.json').read_text())
            self.assertFalse(set(report['training_seeds']) & set(report['validation_seeds']))
            self.assertEqual(report['validation_before']['samples'], 3)
            fitted = load_model(output / 'latest.pt', encoder)
            self.assertTrue(any(not np.array_equal(a.detach().numpy(), b.detach().numpy())
                                for a, b in zip(model.parameters(), fitted.parameters())))
