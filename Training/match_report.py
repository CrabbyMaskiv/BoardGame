"""Record 5v5 matchup statistics independently of dataset retention."""
from collections import Counter
import gzip
import json
import math

from encoder import _to_basket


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
        return dict(self.summary(obs, info, rewards, terminated=terminated), retained=retained)

    def summary(self, obs, info, rewards, *, terminated):
        score = obs['state']['score']
        winner = (0 if rewards[0] > 0 else 1) if terminated else None
        return {'game': self.game, 'seed': self.seed, 'lineup_by_side': self.lineup_by_side,
                'players_by_side': self.players_by_side, 'opening_offense_side': self.opening_offense_side,
                'score': score, 'match_seconds': obs['match_clock']['elapsed_seconds'], 'steps': info['step_id'],
                'termination_reason': info['termination_reason'], 'winner_side': winner,
                'winner_lineup': self.lineup_by_side[winner] if winner is not None else None,
                'terminal_rewards': rewards, 'possessions_started': self.possessions,
                'forced_proceeds': self.forced_proceeds, 'action_counts': self.actions, 'scoring': self.scoring}


def _snapshot(obs):
    state = obs['state']
    players = [{key: p[key] for key in ('side', 'index', 'position', 'has_ball', 'mobility',
                'matchup_target', 'pass_target', 'is_shooting', 'shot_estimate', 'buffs')}
               for team in state['teams'] for p in team['players'] if p]
    return dict(score=state['score'], shot_clock=state['shot_clock'], players=players,
                offense_side=state['current_offense_side'], seconds=obs['match_clock']['elapsed_seconds'])


class MatchLog(MatchReport):
    """One isolated stream per game. Each command starts at the previous snapshot."""

    def __init__(self, directory, obs, game, seed, rosters, learner_side=None):
        first = game % 2 if learner_side is None else learner_side
        super().__init__(obs, game=game, seed=seed, lineup_by_side=[first, 1-first])
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f'game_{game:06d}'
        self.learner_side = learner_side
        self.rosters = rosters
        self.shots = []
        self.violations = [0, 0]
        self.initial = _snapshot(obs)

    def __enter__(self):
        self.stream = gzip.open(self.path.with_suffix('.jsonl.gz'), 'xt', encoding='utf-8', compresslevel=1)
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def log(self, before, action, after, info, rewards, terminated, truncated, *, cutoff=False, **extra):
        self.record(before, action, after, info, ended=terminated or truncated)
        state = before['state']
        side = state['current_offense_side']
        output = info['terminal_output']
        self.violations[side] += 'Shot clock violation' in output
        row = dict(step=info['step_id'], acting_side=before['decision_side'], action=action,
                   forced_proceed=info['forced_proceed'], events=info['events'], terminal_output=output,
                   kernel_rewards=rewards, after=_snapshot(after), **extra)
        if info['step_id'] == 1:
            row.update(initial=self.initial, players_by_side=self.players_by_side, seed=self.seed)
        # A defensive proceed can resolve a shot, award free throws or cancel a pending shot.
        marker = ' preparing to shoot...'
        if marker in output:
            # The Kernel resolves passes before shots. Possession can change within one proceed.
            name = output.partition(marker)[0].rpartition('\n')[2]
            candidates = [p for team in state['teams'] for p in team['players']
                          if p and p['is_shooting'] and p['name'] == name]
            if len(candidates) == 1:
                shooter = candidates[0]
                shot_state = dict(state, current_offense_side=shooter['side'])
                shot = dict(step=info['step_id'], side=shooter['side'], index=shooter['index'], name=name,
                            distance_ft=math.hypot(*_to_basket(shot_state, shooter)), shot_clock=state['shot_clock'],
                            estimate=shooter['shot_estimate'], made='scores! Possession changes' in output,
                            blocked='blocks the shot!' in output, airball='shoots an airball' in output)
                self.shots.append(shot)
                row['resolved_shot'] = shot
            else:
                row['unattributed_shot'] = name
        self.stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        if terminated or truncated or cutoff:
            self.stream.close()
            stats = self.summary(after, info, rewards, terminated=terminated)
            shooting = []
            for team in range(2):
                attempts = [s for s in self.shots if s['side'] == team]
                n = len(attempts)
                made = sum(s['made'] for s in attempts)
                shooting.append(dict(attempts=n, made=made, fg_rate=made/n if n else None,
                    mean_distance_ft=sum(s['distance_ft'] for s in attempts)/n if n else None,
                    airballs=sum(s['airball'] for s in attempts), blocked=sum(s['blocked'] for s in attempts)))
            stats.update(learner_side=self.learner_side, rosters=self.rosters, shots=self.shots,
                         shooting=shooting, shot_clock_violations=self.violations,
                         terminated=terminated, truncated=truncated, budget_cutoff=cutoff,
                         end_training_step=extra.get('training_step'))
            self.path.with_suffix('.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False,
                                                                allow_nan=False), encoding='utf-8')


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
