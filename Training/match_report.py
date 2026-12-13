"""Record 5v5 matchup statistics independently of dataset retention."""
from collections import Counter


def court_snapshot(state):
    return {'score': state['score'], 'offense_side': state['current_offense_side'],
            'shot_clock': state['shot_clock'],
            'players': [{'side': p['side'], 'index': p['index'], 'position': p['position'],
                         'has_ball': p['has_ball']}
                        for team in state['teams'] for p in team['players'] if p is not None]}


class MatchReport:
    def __init__(self, observation, *, game, seed, lineup_by_side):
        state = observation['state']
        self.game = game
        self.seed = seed
        self.lineup_by_side = lineup_by_side
        self.players_by_side = [[p['name'] if p else None for p in team['players']]
                                for team in sorted(state['teams'], key=lambda team: team['side'])]
        self.opening_offense_side = state['current_offense_side']
        self.possessions = [0, 0]
        self.possessions[self.opening_offense_side] = 1
        self.actions = [{role: Counter() for role in ('offense', 'defense')} for _ in range(2)]
        self.forced_proceeds = [0, 0]
        self.scoring = []

    def record(self, before, action, after, info, *, ended):
        acting_side = before['decision_side']
        role = 'offense' if acting_side == before['state']['current_offense_side'] else 'defense'
        self.actions[acting_side][role][action['action_id']] += 1
        self.forced_proceeds[acting_side] += int(info['forced_proceed'])
        for event in info['events']:
            if event['type'] == 'OffenseStartedEvent' and not ended:
                self.possessions[event['data']['offense_team']] += 1
            if event['type'] == 'ScoreChangedEvent':
                self.scoring.append({'step': info['step_id'], 'match_seconds': after['match_clock']['elapsed_seconds'],
                                     **event['data']})

    def finish(self, obs, info, rewards, *, terminated, retained):
        score = obs['state']['score']
        winner = (0 if rewards[0] > 0 else 1) if terminated else None
        return {'game': self.game, 'seed': self.seed, 'lineup_by_side': self.lineup_by_side,
                'players_by_side': self.players_by_side, 'opening_offense_side': self.opening_offense_side,
                'score': score, 'match_seconds': obs['match_clock']['elapsed_seconds'], 'steps': info['step_id'],
                'termination_reason': info['termination_reason'], 'winner_side': winner,
                'winner_lineup': self.lineup_by_side[winner] if winner is not None else None,
                'terminal_rewards': rewards, 'retained': retained, 'possessions_started': self.possessions,
                'forced_proceeds': self.forced_proceeds, 'action_counts': self.actions, 'scoring': self.scoring}


def balance_summary(matches):
    def summarize(entries):
        games = len(entries)
        wins = sum(m['winner_side'] == side for m, side in entries)
        losses = sum(m['winner_side'] == 1-side for m, side in entries)
        points = sum(m['score'][side] for m, side in entries)
        conceded = sum(m['score'][1-side] for m, side in entries)
        seconds = sum(m['match_seconds'] for m, _ in entries)
        possessions = sum(m['possessions_started'][side] for m, side in entries)
        defended = sum(m['possessions_started'][1-side] for m, side in entries)
        return {'games': games, 'wins': wins, 'losses': losses, 'timeouts': games-wins-losses,
                'win_rate': wins/games if games else None,
                'win_rate_decisive': wins/(wins+losses) if wins+losses else None,
                'points': points, 'points_conceded': conceded,
                'mean_score_margin': (points-conceded)/games if games else None,
                'points_per_100_seconds': 100*points/seconds if seconds else None,
                'conceded_per_100_seconds': 100*conceded/seconds if seconds else None,
                'possessions_started': possessions,
                'points_per_possession_started': points/possessions if possessions else None,
                'conceded_per_opponent_possession_started': conceded/defended if defended else None}

    return {'games': len(matches),
            'end_reasons': Counter(m['termination_reason'] for m in matches),
            'by_lineup': [summarize([(m, m['lineup_by_side'].index(i)) for m in matches]) for i in (0, 1)],
            'by_side': [summarize([(m, i) for m in matches]) for i in (0, 1)],
            'by_lineup_and_side': [[summarize([(m, side) for m in matches if m['lineup_by_side'][side] == i])
                                    for side in (0, 1)] for i in (0, 1)]}
