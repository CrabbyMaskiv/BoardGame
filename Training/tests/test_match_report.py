import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from match_report import MatchLog
from tests.paths import TEST_OUTPUT


class ShotLoggingTests(unittest.TestCase):
    def log_shot(self, pending):
        player = dict(side=1, index=0, name='Klay Thompson', position=dict(x=-30.75, y=0),
                      is_shooting=pending, shot_estimate=None, has_ball=False, mobility=0,
                      matchup_target=None, pass_target=None, buffs=[])
        teams = [dict(side=0, players=[None]), dict(side=1, players=[player])]
        state = dict(current_offense_side=0, teams=teams, score=[0, 0], shot_clock=5)
        before = dict(state=state, decision_side=1, match_clock=dict(elapsed_seconds=1))
        after = dict(before, state=dict(state, current_offense_side=1))
        info = dict(step_id=1908, forced_proceed=False, termination_reason=None, events=[],
                    terminal_output='Ball out of bounds, possession changes\r\n'
                                    'Klay Thompson preparing to shoot...\r\nKlay Thompson misses')
        with TemporaryDirectory(dir=TEST_OUTPUT) as directory:
            with MatchLog(Path(directory), before, 15, 123, []) as log:
                log.log(before, dict(action_id='proceed'), after, info, [0, 0], False, False, cutoff=True)
            with gzip.open(log.path.with_suffix('.jsonl.gz'), 'rt', encoding='utf-8') as stream:
                return json.load(stream), json.loads(log.path.with_suffix('.json').read_text(encoding='utf-8'))

    def test_pass_changes_possession_before_shot(self):
        row, report = self.log_shot(True)
        shot = row['resolved_shot']
        self.assertEqual((shot['side'], shot['index'], shot['distance_ft']), (1, 0, 10))
        self.assertEqual([team['attempts'] for team in report['shooting']], [0, 1])

    def test_missing_shooter_preserves_log_without_guessing(self):
        row, report = self.log_shot(False)
        self.assertEqual(row['unattributed_shot'], 'Klay Thompson')
        self.assertEqual(report['shots'], [])
