import tempfile
import unittest
from pathlib import Path

import torch

from encoder import Encoder, PLAYER_FEATURES
from model import candidate_scores, create_model, load_model, save_model, SharedPlayerQNetwork
from tests.paths import TEST_OUTPUT


class SharedPlayerTests(unittest.TestCase):
    architecture = 'shared'

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.model = create_model(7, architecture=self.architecture, uses_match_clock=True, uses_phase_budget=True,
                                  uses_shot_clock_urgency=True, uses_basket_relative=True)
        self.encoder = Encoder()
        rng = torch.Generator().manual_seed(33)
        self.states = torch.rand(3, self.model.STATE_DIM, generator=rng)
        self.parts = self.states[:, :2014].split(self.model.state_widths, dim=1)
        _, players, mask, relations, _, _ = self.parts
        self.parts[0][:, 2] = 0
        mask.fill_(1)
        self.holders = players.reshape(3, 10, -1)[:, :, PLAYER_FEATURES.index('has_ball')]
        self.holders.zero_()
        self.holders[:, 7] = 1
        self.links = relations.reshape(3, 10, 10, 2)
        self.links.zero_()
        self.links[:, 1, 7, 0] = 1
        self.links[:, 7, 8, 1] = 1
        self.actions = torch.zeros(3, self.model.ACTION_DIM)
        # Actor and target are player selectors. Proceed has neither.
        self.actions[0, [6, 48+1, 54+7]] = 1
        self.actions[1, [1, 48+2, 54+3]] = 1
        self.actions[2, [47, 48+5, 54+10]] = 1
        plan = self.actions[2, 79:104].reshape(5, 5)
        plan[:, 0] = 1
        plan[:, 1:] = torch.eye(5, 4)

    def test_permuting_both_rosters_including_focus_and_relations(self):
        own = [1, 3, 0, 4, 2]
        order = own + [9, 6, 8, 5, 7]
        glob, players, mask, _, skills, buffs = self.parts
        def reorder(x):
            return x.reshape(3, 10, -1)[:, order].flatten(1)
        states = torch.cat((glob, reorder(players), mask[:, order], self.links[:, order][:, :, order].flatten(1),
                            reorder(skills), reorder(buffs), self.states[:, 2014:-10],
                            self.states[:, -10:][:, order]), dim=1)
        actions = self.actions.clone()
        actions[:, 48:53] = self.actions[:, 48:53][:, own]
        actions[:, 54:64] = self.actions[:, 54:64][:, order]
        actions[:, 79:104] = self.actions[:, 79:104].reshape(3, 5, 5)[:, own].flatten(1)
        torch.testing.assert_close(self.model(states, actions), self.model(self.states, self.actions))

    def test_roles_and_padding(self):
        self.parts[2][:, [3, 4, 9]] = 0
        h, shared, _, _ = self.model._encode_states(self.states)
        torch.testing.assert_close(shared[:, :128], h[:, 7])
        torch.testing.assert_close(shared[:, 128:256], h[:, 8])
        torch.testing.assert_close(shared[:, 256:384], h[:, :3].mean(1))
        torch.testing.assert_close(shared[:, 384:512], h[:, 5:9].mean(1))
        self.links[:, :, :, 1] = 0
        self.holders.zero_()
        _, shared, _, _ = self.model._encode_states(self.states)
        self.assertEqual(shared[:, :256].count_nonzero(), 0)

    def test_grouped_scoring_and_gradients(self):
        lengths = [1, 3, 2]
        actions = self.actions.repeat(2, 1)
        values = candidate_scores(self.model, self.states, actions, lengths)
        expected = self.model(self.states.repeat_interleave(torch.tensor(lengths), dim=0), actions)
        torch.testing.assert_close(values, expected)
        values.sum().backward()
        for name, param in self.model.named_parameters():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum(), 0, name)

    def test_projected_scores_gradients_and_reload(self):
        lengths = [1, 3, 2]
        actions = self.actions.repeat(2, 1)
        expected = self.model(self.states.repeat_interleave(torch.tensor(lengths), dim=0), actions)
        expected.sum().backward()
        gradients = [p.grad.clone() for p in self.model.parameters()]
        self.model.zero_grad()
        actual = candidate_scores(self.model, self.states, actions, lengths)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        for param, expected_grad in zip(self.model.parameters(), gradients):
            torch.testing.assert_close(param.grad, expected_grad)
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            path = Path(tmp) / 'projected.pt'
            save_model(path, self.model, self.encoder)
            saved = torch.load(path, weights_only=True)
            self.assertNotIn('reuse_projections', saved)
            # Old checkpoints may have opted out. Grouped scoring must still bypass the full first layer.
            saved['reuse_projections'] = False
            torch.save(saved, path)
            loaded = load_model(path, self.encoder)
            calls = []
            with loaded.head[0].register_forward_hook(lambda *_: calls.append(1)):
                torch.testing.assert_close(candidate_scores(loaded, self.states, actions, lengths), actual)
            self.assertEqual(calls, [])

    def test_checkpoint_and_optional_inputs(self):
        original = create_model(3, architecture=self.architecture, uses_match_clock=True)
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            path = Path(tmp) / 'shared.pt'
            save_model(path, original, self.encoder)
            model = load_model(path, self.encoder, add_phase_budget=True, add_shot_clock_urgency=True,
                               add_basket_relative=True)
            self.assertIsInstance(model, SharedPlayerQNetwork)
            self.assertIs(type(model), type(original))
            expected = original(self.states[:, :2017], self.actions[:, :104])
            torch.testing.assert_close(model(self.states, self.actions), expected)
            upgraded = Path(tmp) / 'extra.pt'
            save_model(upgraded, model, self.encoder)
            torch.testing.assert_close(load_model(upgraded, self.encoder)(self.states, self.actions), expected)


class RolePlayerTests(SharedPlayerTests):
    architecture = 'roles'

    def test_possession_routes_both_perspectives_and_discards_stale_links(self):
        # Same physical matchup from either team's perspective, followed by an unguarded case.
        base = torch.arange(10., dtype=torch.float32).view(1, 10, 1).expand(3, 10, 128).clone()
        base[1] = base[0].roll(5, dims=0)
        glob, _, mask, _, _, _ = self.parts
        glob[:, 2] = torch.tensor([1., 0., 1.])
        links = self.links[..., 0]
        links.zero_()
        links[0, 5:7, 1] = 1
        links[1, :2, 6] = 1
        links[0, 1, 7] = 1  # Previous possession's assignment.
        links[0, 9, 1] = 1
        mask[0, 9] = mask[1, 4] = 0
        inputs = {}
        def capture(name):
            def hook(module, args):
                inputs[name] = args[0]
            return hook
        with self.model.offense.register_forward_pre_hook(capture('off')), \
                self.model.defense.register_forward_pre_hook(capture('def')):
            h = self.model._contextualize(base, links, mask.unsqueeze(2), glob)
        torch.testing.assert_close(h[0], h[1].roll(5, dims=0))
        self.assertEqual(h[0, 9].count_nonzero(), 0)
        off, defense = inputs['off'], inputs['def']
        torch.testing.assert_close(off[0, 1, 128:256], (base[0, 5] + base[0, 6]) / 2)
        self.assertAlmostEqual(off[0, 1, -1].item(), 2 / 5)
        self.assertEqual(off[2, :, 128:].count_nonzero(), 0)
        torch.testing.assert_close(defense[0, :2, 128:256], base[0, 1].expand(2, 128))
        torch.testing.assert_close(defense[0, :, -1], torch.tensor([1., 1., 0., 0., 0.]))
        self.assertEqual(defense[0, 2:, 128:].count_nonzero(), 0)

    def test_count_distinguishes_identical_defenders(self):
        glob, _, mask, _, _, _ = self.parts
        links = self.links[..., 0]
        links[1, 2, 7] = 1
        links[2].zero_()
        base = torch.ones(3, 10, 128)
        h = self.model._contextualize(base, links, mask.unsqueeze(2), glob)
        self.assertFalse(torch.allclose(h[0, 7], h[1, 7]))
        self.assertFalse(torch.allclose(h[0, 7], h[2, 7]))


class AttentionTests(RolePlayerTests):
    architecture = 'attention'

    def setUp(self):
        super().setUp()
        # Exercise the inherited permutation, routing, grouping and padding checks after learning.
        with torch.no_grad():
            for block in self.blocks():
                block.output.weight.normal_(0, .03)

    def blocks(self):
        m = self.model
        return (m.attack_cross, m.defense_cross, m.attack_self, m.defense_self)

    def test_upgrade_and_first_two_updates(self):
        old = create_model(12, architecture='roles', uses_match_clock=True, uses_phase_budget=True,
                           uses_shot_clock_urgency=True, uses_basket_relative=True)
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            path = Path(tmp)/'old.pt'
            save_model(path, old, self.encoder)
            self.model = load_model(path, self.encoder, add_attention=True)
        m = self.model
        self.assertEqual(sum(p.numel() for p in m.parameters()), 491683)
        for name, value in old.state_dict().items():
            self.assertTrue(torch.equal(value, m.state_dict()[name]))
        self.assertTrue(torch.equal(m(self.states, self.actions), old(self.states, self.actions)))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        for step in range(2):
            opt.zero_grad()
            m(self.states, self.actions).sum().backward()
            for block in self.blocks():
                self.assertGreater(block.output.weight.grad.abs().sum(), 0)
                if step:
                    self.assertGreater(block.query.weight.grad.abs().sum(), 0)
                    self.assertGreater(block.key_value.weight.grad.abs().sum(), 0)
            opt.step()

    def test_teammate_mask_and_single_player(self):
        layer = self.model.attack_self
        x = torch.randn(1, 5, 128)
        allowed = self.model.teammates[None] & torch.tensor([True, True, False, False, False])
        actual = layer(x, x, allowed)
        # Exactly one other teammate for each present player. Self and padding cannot contribute.
        values = layer.key_value(x[:, [1, 0]]).chunk(2, -1)[1]
        torch.testing.assert_close(actual[:, :2], x[:, :2] + layer.output(values))
        allowed[:, :, 1] = False
        torch.testing.assert_close(layer(x, x, allowed)[:, 0], x[:, 0])
        self.parts[2][:, 1:] = 0
        self.parts[2][:, 5] = 1
        self.model(self.states, self.actions).sum().backward()
        for p in self.model.parameters():
            self.assertTrue(p.grad.isfinite().all())
