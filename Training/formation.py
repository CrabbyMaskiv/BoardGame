"""Half-court setup values and constrained searches. All values favor the offense."""
from functools import lru_cache
from itertools import product
import math
import torch
from torch import nn
from torch.nn import functional as F

from encoder import Encoder, PLAYER_FEATURES

# All spatial computations use feet in a canonical court attacking toward positive X.
GAP = 3.05  # Leave a small margin over the strict 3-foot Kernel diameter.
MATCHUPS = torch.tensor(list(product(range(5), repeat=5)))
# Each successive defender covering the same attacker occupies a different slot.
SLOTS = 5 * MATCHUPS + (F.one_hot(MATCHUPS, 5).cumsum(1).gather(2, MATCHUPS[..., None]).squeeze(2) - 1)
GRID = torch.cartesian_prod(torch.arange(2., 46., 4.), torch.arange(-22., 23., 4.))
BASKET = torch.tensor([40.75, 0.])
SPOTS = torch.tensor([[0., 0.], [16., 12.], [16., -12.], [30., 16.], [30., -16.]])
VERSION = 1
SHARED_VERSION = 2


@lru_cache(maxsize=1)
def vocabulary():
    encoder = Encoder()
    return ({name: i for i, name in enumerate(encoder.skill_ids)},
            {name: i for i, name in enumerate(encoder.buff_ids)}, encoder.legacy_fingerprint)


def context(request):
    """Build pre-placement inputs without consulting feasibility or previous geometry."""
    skills, buffs, _ = vocabulary()
    roster = request['roster']
    players = []
    for player in roster['players']:
        owned = [0.] * len(skills)
        effects = [0.] * (3 * len(buffs))
        for name in player['skills']:
            owned[skills[name]] = 1.
        for buff in player['buffs']:
            i = 3 * buffs[buff['name']]
            effects[i] += 1
            effects[i+1] += (buff['stacks'] or 0) / 3
            effects[i+2] = max(effects[i+2], (buff['turns'] or 0) / 10)
        players.append([v / 10 for v in player['ratings']] +
                       [player['stamina']/50, player['max_stamina']/50, player['imbalance']/5] + owned + effects)
    clock = [request['elapsed']/300, (request['limit'] or 0)/300, request['steps_left']/6000]
    glob = [v/11 for v in roster['score']] + [request['target']/11] + clock
    return torch.tensor(players, dtype=torch.float32), torch.tensor(glob, dtype=torch.float32)


def spatial(xy):
    return torch.cat((xy / 46, (xy - BASKET.to(xy)).norm(dim=-1, keepdim=True) / 46), -1)


class IntrinsicPlayer(nn.Sequential):
    """Frozen restriction of the Q player encoder to information known at setup."""
    def __init__(self):
        skills, buffs, _ = vocabulary()
        super().__init__(nn.Linear(10 + len(skills) + 3*len(buffs), 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU())
        self.requires_grad_(False)

    @classmethod
    @torch.no_grad()
    def from_gameplay(cls, player):
        # Selecting columns is equivalent to zeroing every unknown input before the first ReLU.
        skills, buffs, _ = vocabulary()
        fields = ('shooting/10', 'vertical/10', 'lateral/10', 'physicality/10', 'handling/10',
                  'speed/10', 'stamina/100', 'stamina_max/100', 'off_balance/5')
        indices = [PLAYER_FEATURES.index(f) for f in fields]
        start = len(PLAYER_FEATURES)
        indices.extend(start + 2*i for i in range(len(skills)))  # Ownership only.
        start += 2*len(skills)
        if player[0].in_features == start + 5*len(buffs) + 1:
            indices.extend(start + 5*i + j for i in range(len(buffs)) for j in (0, 2, 4))
            indices.append(PLAYER_FEATURES.index('stamina_fraction'))
            result = cls()
            result[0].weight.copy_(player[0].weight[:, indices])
            result[0].weight[:, 6:8].mul_(.5)
            result[0].bias.copy_(player[0].bias)
            result[2].load_state_dict(player[2].state_dict())
            return result
        # Preserve setup inputs. Pre-placement geometry cannot predict activation.
        result = cls()
        w = result[0].weight
        w.zero_()
        w[:, :len(indices)].copy_(player[0].weight[:, indices])
        w[:, len(indices):-1:3].copy_(player[0].weight[:, start:start+2*len(buffs):2])
        streak = buffs['BoardGame.Buffs.StreakShooterBuff']
        w[:, len(indices)+3*streak+1].copy_(3 * player[0].weight[:, start+2*streak+1])
        w[:, -1].copy_(player[0].weight[:, PLAYER_FEATURES.index('stamina_fraction')])
        result[0].weight[:, 6:8].mul_(.5)  # Setup stores stamina / 50, gameplay uses / 100.
        result[0].bias.copy_(player[0].bias)
        result[2].load_state_dict(player[2].state_dict())
        return result

    def forward(self, players):
        fraction = players[..., 6:7] / players[..., 7:8].clamp_min(1e-8)
        return super().forward(torch.cat((players, fraction), -1))


class SetupValue(nn.Module):
    """Shared player weights within each head. No player-index embeddings."""
    def __init__(self, role, intrinsic=None):
        super().__init__()
        if role not in ('defense', 'offense'):
            raise ValueError('Expected defense or offense')
        self.role = role
        self.register_buffer('center', torch.tensor(0.))
        self.register_buffer('scale', torch.tensor(1.))
        skills, buffs, _ = vocabulary()
        self.player = nn.Sequential(nn.Linear(9 + len(skills) + 3*len(buffs), 64), nn.SiLU(), nn.Linear(64, 32))
        self.attack = nn.Sequential(nn.Linear(32 + 3 + 1 + 1, 32), nn.SiLU())
        if role == 'defense':
            self.pair = nn.Sequential(nn.Linear(32 + 32 + 3 + 3, 32), nn.SiLU())
            self.cover = nn.Sequential(nn.Linear(32 + 32 + 1 + 1, 32), nn.SiLU())
        self.value = nn.Sequential(nn.Linear(32*3 + 6, 64), nn.SiLU(), nn.Linear(64, 1))
        self.intrinsic = intrinsic
        if intrinsic is not None:
            self.adapter = nn.Linear(128, 32, bias=False)
            nn.init.zeros_(self.adapter.weight)

    def encode_players(self, players):
        encoded = self.player(players)
        if self.intrinsic is not None:
            encoded = encoded + self.adapter(self.intrinsic(players))
        return encoded

    def forward(self, players, glob, attack, handler, defense=None, matchups=None):
        return self.score(self.encode_players(players), glob, attack, handler, defense, matchups)

    def score(self, encoded, glob, attack, handler, defense=None, matchups=None):
        allies, opponents = encoded.split(5, dim=1)
        n = len(attack)
        ball = F.one_hot(handler, 5).unsqueeze(-1).float()
        spacing = torch.cdist(attack, attack).mean(2, keepdim=True) / 46
        a = self.attack(torch.cat((allies.expand(n, -1, -1), spatial(attack), ball, spacing), -1))
        if self.role == 'defense':
            if defense is None or matchups is None:
                raise ValueError('Defense head needs positions and matchups')
            # Each attacker receives the sum of the defenders covering them.
            links = F.one_hot(matchups, 5).float()
            delta = defense - links.bmm(attack)
            pairs = self.pair(torch.cat((opponents.expand(n, -1, -1), links.bmm(a), spatial(defense),
                                         delta/46, delta.norm(dim=-1, keepdim=True)/46), -1))
            near = torch.cdist(attack, defense).amin(2, keepdim=True) / 46
            a = self.cover(torch.cat((a, links.transpose(1, 2).bmm(pairs), links.sum(1).unsqueeze(-1), near), -1))
        pooled = torch.cat((a.mean(1), (a*ball).sum(1), opponents.mean(1).expand(n, -1),
                            glob.expand(n, -1)), -1)
        return self.center + self.scale * self.value(pooled).squeeze(-1)


def load_head(path, role):
    record = torch.load(path, map_location='cpu', weights_only=True)
    if (record['version'] not in (VERSION, SHARED_VERSION) or
            (record['vocabulary'], record['role']) != (vocabulary()[2], role)):
        raise ValueError(f'Incompatible {role} setup checkpoint')
    head = SetupValue(role, IntrinsicPlayer() if record['version'] == SHARED_VERSION else None)
    head.load_state_dict(record['weights'])
    return head.eval().requires_grad_(False)


def starting_attacks(generator):
    """Five hypotheses, each with a different handler at midcourt."""
    spots = SPOTS + (torch.rand((5, 5, 2), generator=generator) - .5) * 6
    spots[:, 0, 0] = 0
    return torch.stack([row.roll(i, dims=0) for i, row in enumerate(spots)])


def defense_slots(attack):
    """Allocate five mutually clear slots per attacker, including help assignments."""
    # The grid is already internally separated. Select each cell at most once per formation.
    legal = torch.cdist(attack, GRID.expand(len(attack), -1, -1)).amin(1) >= GAP
    ideal = attack + 5 * F.normalize(BASKET - attack, dim=-1)
    costs = torch.cdist(ideal, GRID.expand(len(attack), -1, -1))
    indices = []
    for _ in range(5):
        for cost in costs.unbind(1):
            index = cost.masked_fill(~legal, torch.inf).argmin(1, keepdim=True)
            legal.scatter_(1, index, False)
            indices.append(index)
    return GRID[torch.cat(indices, 1).view(-1, 5, 5).transpose(1, 2).reshape(-1, 25)]


def place_defense(attack, indices):
    # indices: [number of offenses, number of candidate assignments].
    return defense_slots(attack)[torch.arange(len(attack))[:, None, None], SLOTS[indices]]


def clear(points):
    dist = torch.cdist(points, points)
    return (dist.masked_fill(torch.eye(points.size(1), dtype=torch.bool), torch.inf).amin((1, 2)) >= GAP)


def move(points, grad, step, *, fixed=None, handler=None):
    """Projected gradient proposal with per-formation backtracking on collisions."""
    direction = F.normalize(grad.flatten(1), dim=1).reshape_as(points)
    result = points
    for scale in (.25, .5, 1.):
        xy = points + step * scale * direction
        xy[..., 0].clamp_(.25, 46)
        xy[..., 1].clamp_(-25, 25)
        if handler is not None:
            xy[torch.arange(len(xy)), handler, 0] = 0
        legal = clear(xy if fixed is None else torch.cat((fixed, xy), dim=1))
        result = torch.where(legal[:, None, None], xy, result)
    return result


def refine(objective, points, iterations, *, maximize=False, **constraints):
    """Keep the best legal iterate for every candidate."""
    sign = 1 if maximize else -1
    points = points.detach()
    best = points
    best_score = torch.full((len(points),), -torch.inf)
    for iteration in range(iterations + 1):
        with torch.set_grad_enabled(iteration < iterations):
            points.requires_grad_(iteration < iterations)
            score = sign * objective(points)
            if not torch.isfinite(score).all():
                raise ValueError('Non-finite setup value')
            better = score.detach() > best_score
            best = torch.where(better[:, None, None], points.detach(), best)
            best_score = torch.maximum(best_score, score.detach())
            if iteration < iterations:
                gradient, = torch.autograd.grad(score.sum(), points)
                points = move(points.detach(), gradient, 2. / math.sqrt(iteration + 1), **constraints)
    return best, sign * best_score


def responses(head, ctx, attack, handler, *, top=16, steps=4):
    """Rank all 5^5 assignments, then optimize a shortlist or all 3,125."""
    if not 1 <= top <= len(MATCHUPS) or steps < 0:
        raise ValueError('Invalid defense search budget')
    n = len(attack)
    slots = defense_slots(attack)
    with torch.no_grad():
        encoded = (head.encode_players(ctx[0]), ctx[1])

    def expand_context(count):
        if len(ctx[0]) == 1:
            return encoded
        return tuple(x.repeat_interleave(count, 0) for x in encoded)

    # Limit peak inference memory even when optimizing every handler.
    with torch.no_grad():
        scores = []
        for start in range(0, len(MATCHUPS), 1024):
            ids = slice(start, start + 1024)
            matches = MATCHUPS[ids]
            k = len(matches)
            xy = slots[:, SLOTS[ids]].reshape(-1, 5, 2)
            q = head.score(*expand_context(k), attack.repeat_interleave(k, 0), handler.repeat_interleave(k),
                           xy, matches.repeat(n, 1))
            scores.append(q.view(n, k))
        ids = torch.cat(scores, 1).topk(top, largest=False).indices
        matches = MATCHUPS[ids].reshape(-1, 5)
        xy = slots[torch.arange(n)[:, None, None], SLOTS[ids]].reshape(-1, 5, 2)
    att = attack.repeat_interleave(top, 0)
    ball = handler.repeat_interleave(top)
    shortlist = expand_context(top)
    xy, q = refine(lambda d: head.score(*shortlist, att, ball, d, matches), xy, steps, fixed=att)
    return xy.view(n, top, 5, 2), matches.view(n, top, 5), q.view(n, top)


def wire(attack, handler, defense, matchup):
    return dict(handler=int(handler), offense=attack.tolist(), defense=defense.tolist(), matchups=matchup.tolist())


def optimize(defense, ctx, starts, *, offense=None, rounds=1, ascent=4, top=16, steps=4):
    """Compare all handlers. Recompute defensive responses after each offensive move."""
    if rounds < 0 or ascent < 0:
        raise ValueError('Negative search budget')
    handler = torch.arange(5)
    attack = starts.clone()
    if offense is not None:
        attack, predicted = refine(lambda a: offense(*ctx, a, handler), attack, ascent,
                                   maximize=True, handler=handler)
        if rounds == 0:
            # Distillation replaces the inner search for the four unselected handlers.
            i = int(predicted.argmax())
            attack, handler = attack[i:i+1], handler[i:i+1]
    best, plan = -math.inf, None
    for turn in range(rounds + 1):
        guards, matches, values = responses(defense, ctx, attack, handler, top=top, steps=steps)
        worst, ids = values.min(1)
        i = int(worst.argmax())
        if worst[i].item() > best:
            best = worst[i].item()
            plan = wire(attack[i], handler[i], guards[i, ids[i]], matches[i, ids[i]])
        if turn < rounds:
            d = guards[handler, ids]
            m = matches[handler, ids]
            # Freeze the current defensive reply only during this ascent step.
            attack, _ = refine(lambda a: defense(*ctx, a, handler, d, m), attack, 1,
                               maximize=True, fixed=d, handler=handler)
    return plan, best


def defend(head, ctx, attack, handler, *, top=16, steps=4):
    """Best response to a fixed offensive plan."""
    d, m, v = responses(head, ctx, attack[None], torch.tensor([handler]), top=top, steps=steps)
    j = int(v[0].argmin())
    return wire(attack, handler, d[0, j], m[0, j])


class FormationPolicy:
    """One seeded policy per game. Frozen setup networks never join the gameplay optimizer."""
    def __init__(self, defense, offense=None, rounds=1):
        self.defense = load_head(defense, 'defense')
        self.offense = load_head(offense, 'offense') if offense else None
        self.rounds = rounds

    def for_game(self, seed):
        generator = torch.Generator().manual_seed(seed)

        def choose(request):
            ctx = tuple(t[None] for t in context(request))
            starts = starting_attacks(generator)
            if self.offense is None and self.rounds == 0:
                h = int(torch.randint(5, (), generator=generator))
                return defend(self.defense, ctx, starts[h], h)
            return optimize(self.defense, ctx, starts, offense=self.offense, rounds=self.rounds)[0]
        return choose
