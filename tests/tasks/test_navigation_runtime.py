"""Regression checks for the GPU navigation controller and step receipts."""

from types import SimpleNamespace

import pytest
import torch

from uniperceptive.tasks.navigation.low_level import (
    UnitreeOnnxLocomotion,
    UnitreeTorchLocomotion,
)
from uniperceptive.tasks.navigation.manager_terms import NavigationManagerBasedEnv


@pytest.mark.parametrize("shape", [(98,), (1, 98), (32, 98)])
def test_torch_controller_matches_released_onnx(shape) -> None:
    reference = UnitreeOnnxLocomotion()
    native = UnitreeTorchLocomotion()
    observation = torch.randn(shape, generator=torch.Generator().manual_seed(42))

    torch.testing.assert_close(native(observation), reference(observation), atol=1e-4, rtol=1e-4)
    assert native.fingerprint == reference.fingerprint
    assert native.control_dt == reference.control_dt == 0.02
    assert not native.training


def test_control_interval_preserves_final_receipt_and_latches_contacts(monkeypatch) -> None:
    from uniperceptive.tasks.navigation import manager_terms

    receipts = [object() for _ in range(5)]
    steps = []
    applications = []

    def step_tensor(ctrl, count):
        assert count == 4
        steps.append(ctrl)
        return {"timing": {"physics": 0.1}, "completion": receipts[len(steps) - 1]}

    term = SimpleNamespace(
        low_substeps=4,
        obstacle_contact=torch.zeros(2, dtype=torch.bool),
        apply_actions=lambda: applications.append(len(steps)),
    )
    env = SimpleNamespace(
        action_manager=SimpleNamespace(get_term=lambda name: term),
        scene=SimpleNamespace(
            read_plan=SimpleNamespace(invalidate=lambda: None, refresh=lambda: None)
        ),
        backend=SimpleNamespace(step_tensor=step_tensor),
        cfg=SimpleNamespace(sim_substeps=20),
    )
    monkeypatch.setattr(
        manager_terms,
        "read_obstacle_contacts",
        lambda env: torch.tensor([len(steps) == 2, False]),
    )

    result = NavigationManagerBasedEnv.advance_physics(env, torch.zeros(2, 29))

    assert len(steps) == 5
    assert applications == [1, 2, 3, 4]
    assert result["completion"] is receipts[-1]
    assert result["timing"]["physics"] == pytest.approx(0.5)
    assert term.obstacle_contact.tolist() == [True, False]
