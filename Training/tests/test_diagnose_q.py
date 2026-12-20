import unittest

from diagnose_q import summarize


class DiagnosticTests(unittest.TestCase):
    def test_specialist_and_off_ball_options(self):
        actions = [dict(action_id=name, actor=actor) for name, actor in (
            ('shoot', 1), ('pass', 1), ('pass', 1), ('move', 1), ('move', 2),
            ('BoardGame.PullUpShotSkill', 1))]
        row = summarize(actions, [1, 2, 3, 4, 5, 6])
        self.assertEqual((row['shoot'], row['best_pass'], row['best_move']), (1, 3, 4))
        self.assertEqual((row['margin'], row['shot_selected']), (1, 1))
        tied = summarize(actions, [-3, -2, -2, -2, -1, -1])
        self.assertEqual((tied['winner_index'], tied['shot_selected']), (4, 0))
