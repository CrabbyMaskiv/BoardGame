"""Small state-action Q network. No optimizer or parameter updates are defined here."""
import torch
from torch import nn

from encoder import MATCH_CLOCK_FEATURES, PHASE_BUDGET_FEATURE

class QNetwork(nn.Module):
    STATE_DIM = 2784
    ACTION_DIM = 104
    HIDDEN_DIMS = (256, 128)

    def __init__(self, *, uses_match_clock=False, uses_phase_budget=False):
        super().__init__()
        self.uses_match_clock = uses_match_clock
        self.uses_phase_budget = uses_phase_budget
        self.STATE_DIM = QNetwork.STATE_DIM + (len(MATCH_CLOCK_FEATURES) if uses_match_clock else 0) + int(uses_phase_budget)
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


def create_model(seed=0, *, uses_match_clock=False, uses_phase_budget=False):
    # Keep model initialization independent of the caller's global torch RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return QNetwork(uses_match_clock=uses_match_clock, uses_phase_budget=uses_phase_budget)


def checkpoint_metadata(encoder, model=None):
    uses_match_clock = model is not None and model.uses_match_clock
    metadata = {
        'architecture': 'state_action_mlp_v1',
        'state_dim': model.STATE_DIM if model is not None else QNetwork.STATE_DIM,
        'action_dim': QNetwork.ACTION_DIM,
        'hidden_dims': list(QNetwork.HIDDEN_DIMS),
        'encoding_version': encoder.vocabulary['encoding_version'],
        'vocabulary_sha256': encoder.fingerprint,
    }
    if uses_match_clock:
        metadata['match_clock_features'] = list(MATCH_CLOCK_FEATURES)
    if model is not None and model.uses_phase_budget:
        metadata['phase_budget_feature'] = PHASE_BUDGET_FEATURE
    return metadata


def save_model(path, model, encoder):
    with open(path, 'xb') as stream:
        torch.save({'metadata': checkpoint_metadata(encoder, model), 'state_dict': model.state_dict()}, stream)


def load_model(path, encoder, *, add_phase_budget=False):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    metadata = checkpoint.get('metadata') or {}
    model = create_model(uses_match_clock='match_clock_features' in metadata,
                         uses_phase_budget='phase_budget_feature' in metadata)
    if metadata != checkpoint_metadata(encoder, model):
        raise ValueError('Checkpoint architecture or encoder vocabulary/version mismatch')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if add_phase_budget and not model.uses_phase_budget:
        upgraded = create_model(uses_match_clock=model.uses_match_clock, uses_phase_budget=True)
        weights = model.state_dict()
        first_layer = weights['layers.0.weight']
        split = model.STATE_DIM
        # The new feature starts with zero weight; keep the original action columns aligned.
        weights['layers.0.weight'] = torch.cat((first_layer[:, :split],
            torch.zeros_like(first_layer[:, :1]), first_layer[:, split:]), dim=1)
        upgraded.load_state_dict(weights, strict=True)
        return upgraded
    return model
