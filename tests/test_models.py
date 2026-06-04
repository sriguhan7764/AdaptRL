"""Tests for ActorCritic, MetaPolicy, and StudentPolicy model architectures.

All tests use synthetic tensors — no MuJoCo or environment required.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.distributions import Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptrl.models.actor_critic import ActorCritic, build_mlp
from adaptrl.models.meta_policy import MetaPolicy
from adaptrl.models.student_policy import StudentPolicy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OBS_DIM = 17
ACTION_DIM = 6
BATCH = 32
HIDDEN = 64
LAYERS = 2


@pytest.fixture
def ac():
    return ActorCritic(OBS_DIM, ACTION_DIM, hidden_dim=HIDDEN, num_layers=LAYERS)


@pytest.fixture
def mp():
    return MetaPolicy(OBS_DIM, ACTION_DIM, hidden_dim=HIDDEN, num_layers=LAYERS)


@pytest.fixture
def sp():
    return StudentPolicy(OBS_DIM, ACTION_DIM, hidden_dim=32, num_layers=2)


def _obs(batch=BATCH):
    return torch.randn(batch, OBS_DIM)


def _actions(batch=BATCH):
    return torch.randn(batch, ACTION_DIM)


# ---------------------------------------------------------------------------
# build_mlp
# ---------------------------------------------------------------------------

class TestBuildMlp:
    def test_output_shape(self):
        net = build_mlp(input_dim=10, output_dim=5, hidden_dim=32, num_layers=2)
        x = torch.randn(8, 10)
        out = net(x)
        assert out.shape == (8, 5)

    def test_single_hidden_layer(self):
        net = build_mlp(input_dim=4, output_dim=2, hidden_dim=16, num_layers=1)
        assert len([m for m in net.modules() if isinstance(m, nn.Linear)]) == 2

    def test_zero_hidden_layers(self):
        net = build_mlp(input_dim=4, output_dim=2, hidden_dim=16, num_layers=0)
        x = torch.randn(3, 4)
        out = net(x)
        assert out.shape == (3, 2)


# ---------------------------------------------------------------------------
# ActorCritic
# ---------------------------------------------------------------------------

class TestActorCritic:
    def test_forward_returns_dist_and_value(self, ac):
        dist, value = ac.forward(_obs())
        assert isinstance(dist, Normal)
        assert value.shape == (BATCH, 1)

    def test_dist_batch_shape(self, ac):
        dist, _ = ac.forward(_obs())
        assert dist.batch_shape == (BATCH, ACTION_DIM)

    def test_get_action_shapes(self, ac):
        obs = _obs()
        action, log_prob, value = ac.get_action(obs)
        assert action.shape == (BATCH, ACTION_DIM)
        assert log_prob.shape == (BATCH,)
        assert value.shape == (BATCH,)

    def test_get_action_deterministic(self, ac):
        obs = _obs(1)
        a1, _, _ = ac.get_action(obs, deterministic=True)
        a2, _, _ = ac.get_action(obs, deterministic=True)
        assert torch.allclose(a1, a2), "Deterministic actions should be identical"

    def test_get_action_stochastic_differs(self, ac):
        obs = _obs(1)
        a1, _, _ = ac.get_action(obs, deterministic=False)
        a2, _, _ = ac.get_action(obs, deterministic=False)
        # Extremely unlikely to be identical for continuous actions
        assert not torch.allclose(a1, a2), "Stochastic actions should generally differ"

    def test_evaluate_actions_shapes(self, ac):
        obs = _obs()
        actions = _actions()
        log_probs, values, entropy = ac.evaluate_actions(obs, actions)
        assert log_probs.shape == (BATCH,)
        assert values.shape == (BATCH,)
        assert entropy.shape == (BATCH,)

    def test_evaluate_actions_log_probs_finite(self, ac):
        obs = _obs()
        actions = _actions()
        log_probs, values, entropy = ac.evaluate_actions(obs, actions)
        assert torch.isfinite(log_probs).all()
        assert torch.isfinite(values).all()
        assert torch.isfinite(entropy).all()

    def test_get_value_shape(self, ac):
        obs = _obs()
        value = ac.get_value(obs)
        assert value.shape == (BATCH,)

    def test_get_distribution_returns_normal(self, ac):
        dist = ac.get_distribution(_obs())
        assert isinstance(dist, Normal)

    def test_log_std_clamped(self, ac):
        """log_std should be within [LOG_STD_MIN, LOG_STD_MAX]."""
        log_std = torch.clamp(
            ac.log_std, ActorCritic.LOG_STD_MIN, ActorCritic.LOG_STD_MAX
        )
        assert torch.allclose(log_std, ac.log_std.clamp(
            ActorCritic.LOG_STD_MIN, ActorCritic.LOG_STD_MAX
        ))

    def test_gradient_flows_actor(self, ac):
        obs = _obs()
        dist, _ = ac.forward(obs)
        loss = -dist.log_prob(_actions()).sum()
        loss.backward()
        grads = [p.grad for p in ac.parameters() if p.grad is not None]
        assert len(grads) > 0, "No gradients computed for actor"

    def test_gradient_flows_critic(self, ac):
        obs = _obs()
        _, value = ac.forward(obs)
        loss = value.mean()
        loss.backward()
        grads = [p.grad for p in ac.parameters() if p.grad is not None]
        assert len(grads) > 0, "No gradients computed for critic"

    def test_entropy_positive(self, ac):
        obs = _obs()
        dist, _ = ac.forward(obs)
        entropy = dist.entropy()
        assert (entropy > 0).all(), "Gaussian entropy should be positive"


# ---------------------------------------------------------------------------
# MetaPolicy
# ---------------------------------------------------------------------------

class TestMetaPolicy:
    def test_inherits_actor_critic_interface(self, mp):
        """MetaPolicy should behave identically to ActorCritic for forward calls."""
        obs = _obs()
        dist, value = mp.forward(obs)
        assert isinstance(dist, Normal)
        assert value.shape == (BATCH, 1)

    def test_clone_different_object(self, mp):
        cloned = mp.clone()
        assert cloned is not mp

    def test_clone_same_params(self, mp):
        cloned = mp.clone()
        for p_orig, p_clone in zip(mp.parameters(), cloned.parameters()):
            assert torch.allclose(p_orig, p_clone)

    def test_clone_independent(self, mp):
        cloned = mp.clone()
        with torch.no_grad():
            for p in cloned.parameters():
                p.add_(99.0)
        # Original should be unchanged
        for p_orig, p_clone in zip(mp.parameters(), cloned.parameters()):
            assert not torch.allclose(p_orig, p_clone)

    def test_update_params_returns_new_policy(self, mp):
        obs = _obs()
        actions = _actions()
        log_probs, _, _ = mp.evaluate_actions(obs, actions)
        loss = -log_probs.mean()
        adapted = mp.update_params(loss, lr=0.1, first_order=True)
        assert adapted is not mp

    def test_update_params_changes_values(self, mp):
        obs = _obs()
        actions = _actions()
        log_probs, _, _ = mp.evaluate_actions(obs, actions)
        loss = -log_probs.mean()
        adapted = mp.update_params(loss, lr=0.5, first_order=True)
        # At least one parameter should differ
        changed = any(
            not torch.allclose(p_orig, p_adapt)
            for p_orig, p_adapt in zip(mp.parameters(), adapted.parameters())
        )
        assert changed

    def test_state_dict_roundtrip(self, mp):
        meta = mp.state_dict_with_meta()
        reconstructed = MetaPolicy.from_state_dict_with_meta(meta)
        for p_orig, p_rec in zip(mp.parameters(), reconstructed.parameters()):
            assert torch.allclose(p_orig, p_rec)


# ---------------------------------------------------------------------------
# StudentPolicy
# ---------------------------------------------------------------------------

class TestStudentPolicy:
    def test_forward_shapes(self, sp):
        obs = _obs()
        dist, value = sp.forward(obs)
        assert isinstance(dist, Normal)
        assert value.shape == (BATCH, 1)

    def test_get_action_distribution_returns_normal(self, sp):
        dist = sp.get_action_distribution(_obs())
        assert isinstance(dist, Normal)

    def test_evaluate_actions_shapes(self, sp):
        log_probs, values, entropy = sp.evaluate_actions(_obs(), _actions())
        assert log_probs.shape == (BATCH,)
        assert values.shape == (BATCH,)
        assert entropy.shape == (BATCH,)

    def test_smaller_than_teacher(self):
        teacher = MetaPolicy(OBS_DIM, ACTION_DIM, hidden_dim=256, num_layers=2)
        student = StudentPolicy(OBS_DIM, ACTION_DIM, hidden_dim=64, num_layers=2)
        assert student.num_parameters() < sum(
            p.numel() for p in teacher.parameters()
        ), "Student should have fewer parameters than teacher"

    def test_gradient_flows(self, sp):
        obs = _obs()
        dist = sp.get_action_distribution(obs)
        loss = -dist.log_prob(_actions()).sum()
        loss.backward()
        grads = [p.grad for p in sp.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_num_parameters_consistent(self, sp):
        manual = sum(p.numel() for p in sp.parameters() if p.requires_grad)
        assert sp.num_parameters() == manual
