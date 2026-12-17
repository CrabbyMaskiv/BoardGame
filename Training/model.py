"""Small state-action Q network. No optimizer or parameter updates are defined here."""
import torch
from torch import nn

from encoder import BASKET_RELATIVE_FEATURES, MATCH_CLOCK_FEATURES, PHASE_BUDGET_FEATURE, SHOT_CLOCK_URGENCY_FEATURE

class QNetwork(nn.Module):
    STATE_DIM = 2784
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
        self.STATE_DIM = (QNetwork.STATE_DIM + (len(MATCH_CLOCK_FEATURES) if uses_match_clock else 0)
                          + int(uses_phase_budget) + int(uses_shot_clock_urgency)
                          + (self.BASKET_SLOTS if uses_basket_relative else 0))
        self.ACTION_DIM = QNetwork.ACTION_DIM + (2 if uses_basket_relative else 0)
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
        return self.layers(torch.cat((state, action), dim=-1)).squeeze(-1)

    def candidate_scores(self, states, actions, lengths):
        """Score contiguous groups of actions with one first-layer state projection per group."""
        first = self.layers[0]
        state_w, action_w = first.weight.split((self.STATE_DIM, self.ACTION_DIM), dim=1)
        base = nn.functional.linear(states, state_w, first.bias)
        if len(lengths) > 1:
            repeats = torch.as_tensor(lengths, device=states.device)
            base = base.repeat_interleave(repeats, dim=0, output_size=len(actions))
        hidden = nn.functional.linear(actions, action_w) + base
        for index in range(1, len(self.layers)):
            hidden = self.layers[index](hidden)
        return hidden.squeeze(-1)


def candidate_scores(model, states, actions, lengths):
    if isinstance(model, QNetwork):
        return model.candidate_scores(states, actions, lengths)
    # Custom scorers may have no separable input layer.
    repeats = torch.as_tensor(lengths, device=states.device)
    return model(states.repeat_interleave(repeats, dim=0), actions)


def create_model(seed=0, *, uses_match_clock=False, uses_phase_budget=False, uses_shot_clock_urgency=False,
                 uses_basket_relative=False):
    # Keep model initialization independent of the caller's global torch RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return QNetwork(uses_match_clock=uses_match_clock, uses_phase_budget=uses_phase_budget,
                        uses_shot_clock_urgency=uses_shot_clock_urgency, uses_basket_relative=uses_basket_relative)


def checkpoint_metadata(encoder, model=None):
    uses_match_clock = model is not None and model.uses_match_clock
    metadata = {
        'architecture': 'state_action_mlp_v1',
        'state_dim': model.STATE_DIM if model is not None else QNetwork.STATE_DIM,
        'action_dim': model.ACTION_DIM if model is not None else QNetwork.ACTION_DIM,
        'hidden_dims': list(QNetwork.HIDDEN_DIMS),
        'encoding_version': encoder.vocabulary['encoding_version'],
        'vocabulary_sha256': encoder.fingerprint,
    }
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


def load_model(path, encoder, *, add_phase_budget=False, add_shot_clock_urgency=False, add_basket_relative=False):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    metadata = checkpoint.get('metadata') or {}
    model = create_model(uses_match_clock='match_clock_features' in metadata,
                         uses_phase_budget='phase_budget_feature' in metadata,
                         uses_shot_clock_urgency='shot_clock_urgency_feature' in metadata,
                         uses_basket_relative='basket_relative_features' in metadata)
    if metadata != checkpoint_metadata(encoder, model):
        raise ValueError('Checkpoint architecture or encoder vocabulary/version mismatch')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if ((add_phase_budget and not model.uses_phase_budget)
            or (add_shot_clock_urgency and not model.uses_shot_clock_urgency)
            or (add_basket_relative and not model.uses_basket_relative)):
        upgraded = create_model(uses_match_clock=model.uses_match_clock,
                                uses_phase_budget=model.uses_phase_budget or add_phase_budget,
                                uses_shot_clock_urgency=model.uses_shot_clock_urgency or add_shot_clock_urgency,
                                uses_basket_relative=model.uses_basket_relative or add_basket_relative)
        weights = model.state_dict()
        first_layer = weights['layers.0.weight']
        # Insert missing state columns in encoder order, then preserve the complete old action block.
        prefix = QNetwork.STATE_DIM + (len(MATCH_CLOCK_FEATURES) if model.uses_match_clock else 0)
        columns = [first_layer[:, :prefix]]
        for feature, width in [('uses_phase_budget', 1), ('uses_shot_clock_urgency', 1),
                               ('uses_basket_relative', QNetwork.BASKET_SLOTS)]:
            if getattr(model, feature):
                columns.append(first_layer[:, prefix:prefix+width])
                prefix += width
            elif getattr(upgraded, feature):
                columns.append(first_layer.new_zeros(first_layer.shape[0], width))
        columns.append(first_layer[:, model.STATE_DIM:])
        columns.append(first_layer.new_zeros(first_layer.shape[0], upgraded.ACTION_DIM - model.ACTION_DIM))
        weights['layers.0.weight'] = torch.cat(columns, dim=1)
        upgraded.load_state_dict(weights, strict=True)
        return upgraded
    return model
