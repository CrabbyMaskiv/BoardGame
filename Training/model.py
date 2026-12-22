"""Small state-action Q network. No optimizer or parameter updates are defined here."""
import torch
from torch import nn

from encoder import (BASKET_RELATIVE_FEATURES, COURT_FRAME, MATCH_CLOCK_FEATURES, PHASE_BUDGET_FEATURE,
                     SHOT_CLOCK_URGENCY_FEATURE, PLAYER_FEATURES, GLOBAL_FEATURES, Encoder, observation_options)


def legacy_buff_inputs(buffs):
    """Rebuild v2 channels for saved policies, including repeated temporary effects."""
    counts, active = buffs.reshape(*buffs.shape[:-1], 29, 2).unbind(-1)
    old = buffs.new_zeros(*counts.shape[:-1], 27, 5)
    old[..., 0] = counts[..., :27]
    old[..., 14, 0] += counts[..., 27]
    old[..., 19, 0] += counts[..., 28]
    old[..., 24, 1] = counts[..., 24] > 0
    old[..., 24, 2] = active[..., 24] / 3
    for index, source in ((14, 27), (19, 19), (23, 23)):
        old[..., index, 3] = counts[..., source] > 0
        old[..., index, 4] = old[..., index, 3] / 10
    second = counts[..., 28] > 0
    old[..., 19, 3].masked_fill_(second, 1)
    old[..., 19, 4].masked_fill_(second, .2)
    return old.flatten(-2)


class _QBase(nn.Module):
    legacy_buffs = False

    def enable_legacy_buffs(self):
        # Preserve all learned parameters, optimizer slots and pool digests.
        self.legacy_buffs = True
        layers = self.layers if isinstance(self, QNetwork) else self.player
        width = layers[0].in_features + (770 if isinstance(self, QNetwork) else 77)
        with torch.random.fork_rng(devices=[]):
            layers[0] = nn.Linear(width, layers[0].out_features)

    def flat_inputs(self, state):
        if not self.legacy_buffs:
            return state
        prefix, buffs, extra = state.split((1434, 580, self.STATE_DIM - 2014), dim=-1)
        old = legacy_buff_inputs(buffs.unflatten(-1, (10, 58))).flatten(-2)
        return torch.cat((prefix, old, extra), dim=-1)

    STATE_DIM = 2014
    ACTION_DIM = 104
    BASKET_SLOTS = 10
    HIDDEN_DIMS = (256, 128)

    def __init__(self, *, uses_match_clock=False, uses_phase_budget=False, uses_shot_clock_urgency=False,
                 uses_basket_relative=False):
        super().__init__()
        self.uses_match_clock = uses_match_clock
        self.uses_phase_budget = uses_phase_budget
        self.uses_shot_clock_urgency = uses_shot_clock_urgency
        self.uses_basket_relative = uses_basket_relative
        self.STATE_DIM = (_QBase.STATE_DIM + (len(MATCH_CLOCK_FEATURES) if uses_match_clock else 0)
                          + int(uses_phase_budget) + int(uses_shot_clock_urgency)
                          + (self.BASKET_SLOTS if uses_basket_relative else 0))
        self.ACTION_DIM = _QBase.ACTION_DIM + (2 if uses_basket_relative else 0)


class QNetwork(_QBase):
    architecture = 'state_action_mlp_v1'

    def __init__(self, **options):
        super().__init__(**options)
        self.layers = nn.Sequential(
            nn.Linear(self.STATE_DIM + self.ACTION_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, state, action):
        """Accept matching state and action batches; return one value per pair."""
        if state.shape[-1] != self.STATE_DIM or action.shape[-1] != self.ACTION_DIM:
            raise ValueError('State/action dimensions do not match this network')
        if state.shape[:-1] != action.shape[:-1]:
            raise ValueError('State and action batch dimensions must match')
        return self.layers(torch.cat((self.flat_inputs(state), action), dim=-1)).squeeze(-1)

    def candidate_scores(self, states, actions, lengths):
        """Score contiguous groups of actions with one first-layer state projection per group."""
        first = self.layers[0]
        states = self.flat_inputs(states)
        state_w, action_w = first.weight.split((states.shape[-1], self.ACTION_DIM), dim=1)
        base = nn.functional.linear(states, state_w, first.bias)
        if len(lengths) > 1:
            repeats = torch.as_tensor(lengths, device=states.device)
            base = base.repeat_interleave(repeats, dim=0, output_size=len(actions))
        hidden = nn.functional.linear(actions, action_w) + base
        for index in range(1, len(self.layers)):
            hidden = self.layers[index](hidden)
        return hidden.squeeze(-1)


class SharedPlayerQNetwork(_QBase):
    """Shared player features, explicit roles and masked team means. No slot IDs enter a linear layer."""
    architecture = 'shared_player_v1'

    def __init__(self, **options):
        super().__init__(**options)
        enc = Encoder()
        self.n = enc.n
        self.action_types = len(enc.action_ids)
        self.ball_index = PLAYER_FEATURES.index('has_ball')
        # Same order as encoder.STATE_KEYS. Optional columns are zero-filled internally.
        p = 2 * self.n
        fields = len(PLAYER_FEATURES)
        skills, buffs = 2 * len(enc.skill_ids), 2 * len(enc.buff_slots)
        self.state_widths = (len(GLOBAL_FEATURES), p*fields, p, p*p*2, p*skills, p*buffs)
        if sum(self.state_widths) != _QBase.STATE_DIM:
            raise ValueError('Unexpected shared player input layout')
        self._build_player_encoders(fields + skills + buffs + 1)
        self.globals = nn.Sequential(nn.Linear(len(GLOBAL_FEATURES) + len(MATCH_CLOCK_FEATURES) + 2, 64), nn.ReLU())
        # A defensive proceed specifies a separate plan for each player.
        self.focus_player = nn.Linear(128, 16)
        self.focus_settings = nn.Linear(5, 16, bias=False)
        # Type, absent actor/target flags, parameters, relative angle, pooled focus plan.
        self.action = nn.Sequential(nn.Linear(self.action_types + 2 + 14 + 2 + 16, 64), nn.ReLU())
        layers = []
        width = 6*128 + 64 + 64
        for hidden in self.HIDDEN_DIMS:
            layers.extend([nn.Linear(width, hidden), nn.ReLU()])
            width = hidden
        self.head = nn.Sequential(*layers, nn.Linear(width, 1))

    def _build_player_encoders(self, width):
        self.player = nn.Sequential(nn.Linear(width, 128), nn.ReLU())
        self.matchup = nn.Sequential(nn.Linear(256, 128), nn.ReLU())

    def _contextualize(self, base_players, matchup, mask, glob):
        assigned = torch.bmm(matchup, base_players)
        return self.matchup(torch.cat((base_players, assigned), dim=2)) * mask

    def _encode_states(self, states):
        n, batch = self.n, len(states)
        base, extra = states.split((_QBase.STATE_DIM, self.STATE_DIM - _QBase.STATE_DIM), dim=1)
        glob, player, mask, relations, skills, buffs = base.split(self.state_widths, dim=1)
        clock, budget, urgency, distances = extra.split((
            len(MATCH_CLOCK_FEATURES) * self.uses_match_clock, int(self.uses_phase_budget),
            int(self.uses_shot_clock_urgency), 2*n * self.uses_basket_relative), dim=1)
        def padded(tensor, width):
            return tensor if tensor.size(1) else states.new_zeros(batch, width)

        context = self.globals(torch.cat((glob, padded(clock, len(MATCH_CLOCK_FEATURES)),
                                         padded(budget, 1), padded(urgency, 1)), dim=1))
        mask = mask.unsqueeze(-1)
        player = player.reshape(batch, 2*n, -1)
        buffs = buffs.reshape(batch, 2*n, -1)
        if self.legacy_buffs:
            buffs = legacy_buff_inputs(buffs)
        inputs = torch.cat((player, skills.reshape(batch, 2*n, -1), buffs,
                            padded(distances, 2*n).unsqueeze(-1)), dim=2)
        base_players = self.player(inputs) * mask
        matchup, passing = relations.reshape(batch, 2*n, 2*n, 2).unbind(-1)
        h = self._contextualize(base_players, matchup, mask, glob)
        handler = player[:, :, self.ball_index] * mask.squeeze(-1)
        receiver = (passing * mask).sum(dim=1)
        roles = torch.bmm(torch.stack((handler, receiver), dim=1), h)
        counts = mask.reshape(batch, 2, n, 1).sum(dim=2).clamp_min(1)
        means = h.reshape(batch, 2, n, -1).sum(dim=2) / counts
        shared = torch.cat((roles.flatten(1), means.flatten(1), context), dim=1)
        return h, shared, self.focus_player(h[:, :n]), mask[:, :n]

    def _score(self, states, actions, groups=None):
        # Paired training rows have one action per state. Grouped candidates share projections.
        paired = groups is None
        if paired:
            groups = torch.arange(len(states), device=states.device)
        h, shared, focus, valid = self._encode_states(states)
        n = self.n
        kind, actor, target, params, plans, angle = actions.split(
            (self.action_types, n+1, 2*n+1, 14, 5*n, 2*int(self.uses_basket_relative)), dim=1)
        if not self.uses_basket_relative:
            angle = actions.new_zeros(len(actions), 2)
        # The last index is the absent role. Avoid copying all ten players per candidate.
        none = h.new_zeros(len(h), 1, h.size(-1))
        actors = torch.cat((h[:, :n], none), dim=1)
        targets = torch.cat((h, none), dim=1)
        plan = plans.reshape(-1, n, 5)
        present = plan[:, :, :1] * valid[groups]
        settings = torch.relu(focus[groups] + self.focus_settings(plan))
        pooled = (settings * present).sum(1) / present.sum(1).clamp_min(1)
        action = self.action(torch.cat((kind, actor[:, -1:], target[:, -1:], params, angle, pooled), dim=1))
        actor_id, target_id = actor.argmax(1), target.argmax(1)
        if paired:
            inputs = torch.cat((actors[groups, actor_id], targets[groups, target_id], shared, action), dim=1)
            return self.head(inputs).squeeze(-1)

        # Factor only the first affine map. Apply its bias once and ReLU after all four terms.
        first = self.head[0]
        widths = (h.size(-1), h.size(-1), shared.size(-1), action.size(-1))
        wa, wt, ws, wc = first.weight.split(widths, dim=1)
        project = nn.functional.linear
        state_term = project(shared, ws, first.bias)
        actor_terms = project(actors, wa) + state_term.unsqueeze(1)
        target_terms = project(targets, wt)
        hidden = actor_terms[groups, actor_id] + target_terms[groups, target_id]
        hidden = torch.addmm(hidden, action, wc.t())
        for index in range(1, len(self.head)):
            hidden = self.head[index](hidden)
        return hidden.squeeze(-1)

    def forward(self, state, action):
        if (state.shape[-1] != self.STATE_DIM or action.shape[-1] != self.ACTION_DIM
                or state.shape[:-1] != action.shape[:-1]):
            raise ValueError('State/action dimensions do not match this network')
        states = state.reshape(-1, self.STATE_DIM)
        return self._score(states, action.reshape(-1, self.ACTION_DIM)).reshape(state.shape[:-1])

    def candidate_scores(self, states, actions, lengths):
        groups = torch.repeat_interleave(torch.as_tensor(lengths, device=states.device), output_size=len(actions))
        return self._score(states, actions, groups)


class RolePlayerQNetwork(SharedPlayerQNetwork):
    """Route each team by possession, keeping the decision maker's team first in the output."""
    architecture = 'role_player_v1'
    HIDDEN_DIMS = (256, 128, 128)
    OFFENSE_INDEX = GLOBAL_FEATURES.index('own_is_offense')

    def _build_player_encoders(self, width):
        def two_layers(inputs):
            return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())

        self.player = two_layers(width)
        self.offense = two_layers(257)
        self.defense = two_layers(257)

    def _contextualize(self, base_players, matchup, mask, glob):
        n = self.n
        own_attacks = glob[:, self.OFFENSE_INDEX].bool().view(-1, 1, 1)
        own, other = base_players.split(n, dim=1)
        attackers = torch.where(own_attacks, own, other)
        defenders = torch.where(own_attacks, other, own)

        # Only current defenders' outgoing assignments count. Ignore stale reverse links and padding.
        links = matchup * mask * mask.transpose(1, 2)
        assignments = torch.where(own_attacks, links[:, n:, :n], links[:, :n, n:])
        incoming = assignments.transpose(1, 2)
        count = incoming.sum(2, keepdim=True)
        mean_defender = torch.bmm(incoming, defenders) / count.clamp_min(1)
        target = torch.bmm(assignments, attackers)
        has_target = assignments.sum(2, keepdim=True)

        attack = self.offense(torch.cat((attackers, mean_defender, count / n), dim=2))
        defense = self.defense(torch.cat((defenders, target, has_target), dim=2))
        attack, defense = self._communicate(attack, defense, assignments, mask, own_attacks)
        return torch.cat((torch.where(own_attacks, attack, defense),
                          torch.where(own_attacks, defense, attack)), dim=1) * mask

    def _communicate(self, attack, defense, assignments, mask, own_attacks):
        return attack, defense


class PlayerAttention(nn.Module):
    """Four independent 8-dimensional heads with a score-preserving residual."""
    def __init__(self, cross):
        super().__init__()
        self.query = nn.Linear(128, 32, bias=False)
        self.key_value = nn.Linear(128, 64, bias=False)
        self.output = nn.Linear(32, 128, bias=False)
        nn.init.zeros_(self.output.weight)
        if cross:
            self.matchup_bias = nn.Parameter(torch.tensor(1.))

    def forward(self, players, sources, allowed, assignments=None):
        def heads(x):
            return x.unflatten(-1, (4, 8)).transpose(1, 2)

        q = heads(self.query(players))
        k, v = self.key_value(sources).chunk(2, dim=-1)
        # Boolean masks include only valid players. Never expose a padded key.
        bias = allowed
        if assignments is not None:
            bias = (assignments * self.matchup_bias).masked_fill(~allowed, -torch.inf)
        context = nn.functional.scaled_dot_product_attention(
            q, heads(k), heads(v), attn_mask=bias.unsqueeze(1))
        return players + self.output(context.transpose(1, 2).flatten(2))


class AttentionQNetwork(RolePlayerQNetwork):
    architecture = 'role_attention_v1'

    def __init__(self, **options):
        super().__init__(**options)
        self.attack_cross = PlayerAttention(True)
        self.defense_cross = PlayerAttention(True)
        self.attack_self = PlayerAttention(False)
        self.defense_self = PlayerAttention(False)
        self.register_buffer('teammates', ~torch.eye(self.n, dtype=torch.bool), persistent=False)

    def _communicate(self, attack, defense, assignments, mask, own_attacks):
        own, other = mask.transpose(1, 2).bool().split(self.n, dim=2)
        a = torch.where(own_attacks, own, other)
        d = torch.where(own_attacks, other, own)
        # Both teams read the same pre-attention state before communicating with teammates.
        updated_a = self.attack_cross(attack, defense, d, assignments.transpose(1, 2))
        updated_d = self.defense_cross(defense, attack, a, assignments)
        return (self.attack_self(updated_a, updated_a, a & self.teammates),
                self.defense_self(updated_d, updated_d, d & self.teammates))


NETWORKS = {'mlp': QNetwork, 'shared': SharedPlayerQNetwork, 'roles': RolePlayerQNetwork,
            'attention': AttentionQNetwork}


def candidate_scores(model, states, actions, lengths):
    if isinstance(model, _QBase):
        return model.candidate_scores(states, actions, lengths)
    # Custom scorers may have no separable input layer.
    repeats = torch.as_tensor(lengths, device=states.device)
    return model(states.repeat_interleave(repeats, dim=0), actions)


def create_model(seed=0, *, architecture='mlp', uses_match_clock=False, uses_phase_budget=False, uses_shot_clock_urgency=False,
                 uses_basket_relative=False):
    # Keep model initialization independent of the caller's global torch RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return NETWORKS[architecture](uses_match_clock=uses_match_clock, uses_phase_budget=uses_phase_budget,
                        uses_shot_clock_urgency=uses_shot_clock_urgency, uses_basket_relative=uses_basket_relative)


def checkpoint_metadata(encoder, model=None):
    uses_match_clock = model is not None and model.uses_match_clock
    metadata = {
        'architecture': model.architecture if model is not None else QNetwork.architecture,
        'state_dim': model.STATE_DIM if model is not None else QNetwork.STATE_DIM,
        'action_dim': model.ACTION_DIM if model is not None else QNetwork.ACTION_DIM,
        'hidden_dims': list(model.HIDDEN_DIMS if model is not None else QNetwork.HIDDEN_DIMS),
        'encoding_version': encoder.vocabulary['encoding_version'],
        'court_frame': COURT_FRAME,
        'vocabulary_sha256': encoder.fingerprint,
    }
    if model is not None and model.legacy_buffs:
        metadata['legacy_buff_projection'] = True
    if uses_match_clock:
        metadata['match_clock_features'] = list(MATCH_CLOCK_FEATURES)
    if model is not None and model.uses_phase_budget:
        metadata['phase_budget_feature'] = PHASE_BUDGET_FEATURE
    if model is not None and model.uses_shot_clock_urgency:
        metadata['shot_clock_urgency_feature'] = SHOT_CLOCK_URGENCY_FEATURE
    if model is not None and model.uses_basket_relative:
        metadata['basket_relative_features'] = list(BASKET_RELATIVE_FEATURES)
    return metadata


def save_model(path, model, encoder):
    with open(path, 'xb') as stream:
        torch.save({'metadata': checkpoint_metadata(encoder, model), 'state_dict': model.state_dict()}, stream)


@torch.no_grad()
def upgrade_buff_weights(model):
    """Project v2 weights for fresh-optimizer training. Frozen opponents keep exact v2 inputs."""
    if not model.legacy_buffs:
        return model
    flat = isinstance(model, QNetwork)
    layers = model.layers if flat else model.player
    first = layers[0]
    players = 10 if flat else 1
    start = 1434 if flat else first.in_features - 136
    old = first.weight[:, start:start+135*players].reshape(first.out_features, players, 27, 5)
    new = old.new_zeros(first.out_features, players, 29, 2)
    new[..., :27, 0] = old[..., 0]
    new[..., 24, 0] += old[..., 24, 1]
    new[..., 24, 1] = old[..., 24, 2] / 3
    # A single timed instance contributes the timer flag and its normalized duration.
    for dest, source, turns in ((27, 14, 1), (19, 19, 1), (28, 19, 2), (23, 23, 1)):
        w = old[..., source, :]
        new[..., dest, 0] = w[..., 0] + w[..., 3] + w[..., 4] * (turns / 10)
    first.weight = nn.Parameter(torch.cat((first.weight[:, :start], new.flatten(1),
                                           first.weight[:, start+135*players:]), dim=1))
    first.in_features = first.weight.shape[1]
    model.legacy_buffs = False
    return model


def load_model(path, encoder, *, add_phase_budget=False, add_shot_clock_urgency=False, add_basket_relative=False,
               add_attention=False, seed=0):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    metadata = checkpoint.get('metadata') or {}
    architecture = next((name for name, cls in NETWORKS.items() if cls.architecture == metadata.get('architecture')), None)
    if architecture is None:
        raise ValueError('Checkpoint architecture or encoder vocabulary/version mismatch')
    model = create_model(architecture=architecture, uses_match_clock='match_clock_features' in metadata,
                         uses_phase_budget='phase_budget_feature' in metadata,
                         uses_shot_clock_urgency='shot_clock_urgency_feature' in metadata,
                         uses_basket_relative='basket_relative_features' in metadata)
    expected = checkpoint_metadata(encoder, model)
    if metadata.get('encoding_version') == 2:
        expected.update(state_dim=model.STATE_DIM + 770, encoding_version=2,
                        vocabulary_sha256=encoder.legacy_fingerprint)
        model.enable_legacy_buffs()
    elif metadata.get('legacy_buff_projection'):
        model.enable_legacy_buffs()
        expected = checkpoint_metadata(encoder, model)
    # Pre-rotation checkpoints have the same tensor layout. Reuse their weights unchanged.
    if {'court_frame': COURT_FRAME, **metadata} != expected:
        raise ValueError('Checkpoint architecture or encoder vocabulary/version mismatch')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if add_attention and architecture != 'attention':
        if architecture != 'roles':
            raise ValueError('Attention requires a roles or attention checkpoint')
        architecture = 'attention'
        upgraded = create_model(seed, architecture=architecture, **observation_options(model))
        if model.legacy_buffs:
            upgraded.enable_legacy_buffs()
        # Validate the legacy checkpoint strictly above and keep only new modules initialized.
        upgraded.load_state_dict({**upgraded.state_dict(), **model.state_dict()}, strict=True)
        model = upgraded
    if ((add_phase_budget and not model.uses_phase_budget)
            or (add_shot_clock_urgency and not model.uses_shot_clock_urgency)
            or (add_basket_relative and not model.uses_basket_relative)):
        upgraded = create_model(architecture=architecture, uses_match_clock=model.uses_match_clock,
                                uses_phase_budget=model.uses_phase_budget or add_phase_budget,
                                uses_shot_clock_urgency=model.uses_shot_clock_urgency or add_shot_clock_urgency,
                                uses_basket_relative=model.uses_basket_relative or add_basket_relative)
        if model.legacy_buffs:
            upgraded.enable_legacy_buffs()
        weights = model.state_dict()
        if isinstance(model, SharedPlayerQNetwork):
            # Disabled optional features occupy zero-filled slots. Zero their weights on activation.
            if add_phase_budget and not model.uses_phase_budget:
                weights['globals.0.weight'][:, -2] = 0
            if add_shot_clock_urgency and not model.uses_shot_clock_urgency:
                weights['globals.0.weight'][:, -1] = 0
            if add_basket_relative and not model.uses_basket_relative:
                weights['player.0.weight'][:, -1] = 0
                weights['action.0.weight'][:, -18:-16] = 0
            upgraded.load_state_dict(weights, strict=True)
            return upgraded
        first_layer = weights['layers.0.weight']
        # Insert missing state columns in encoder order, then preserve the complete old action block.
        prefix = QNetwork.STATE_DIM + 770 * model.legacy_buffs + (len(MATCH_CLOCK_FEATURES) if model.uses_match_clock else 0)
        columns = [first_layer[:, :prefix]]
        for feature, width in [('uses_phase_budget', 1), ('uses_shot_clock_urgency', 1),
                               ('uses_basket_relative', QNetwork.BASKET_SLOTS)]:
            if getattr(model, feature):
                columns.append(first_layer[:, prefix:prefix+width])
                prefix += width
            elif getattr(upgraded, feature):
                columns.append(first_layer.new_zeros(first_layer.shape[0], width))
        columns.append(first_layer[:, -model.ACTION_DIM:])
        columns.append(first_layer.new_zeros(first_layer.shape[0], upgraded.ACTION_DIM - model.ACTION_DIM))
        weights['layers.0.weight'] = torch.cat(columns, dim=1)
        upgraded.load_state_dict(weights, strict=True)
        return upgraded
    return model
