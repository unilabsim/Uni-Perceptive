"""Contact-force reads for the shadowing task (mjlab ContactSensor contract).

InstinctMJ's scene declares one ``ContactSensor`` with ``primary=body pattern
".*"``, ``fields=("found", "force")``, ``reduce="netforce"`` and
``history_length=3``; terms read ``contact_sensor.data.force_history``.
UniLab exposes per-body contact forces through the read-plan's
``body_pair_contact_view`` (compiled body-pair requests published at refresh).
The scene wiring (later step) must compile the same "all robot bodies vs
world" request set declared in ``body_pair_contact_request``; this helper is
the only place the mapping lives.
"""

from __future__ import annotations

from typing import Sequence

import torch
from unilab.envs import ManagerBasedRlEnv


def body_pair_contact_request(entity_name: str, body_names: Sequence[str]) -> tuple[str, ...]:
    """Ordered body-pair contact sensor names the scene wiring must compile.

    Mirrors the navigation task's site-sensor naming: one request per robot
    body against the environment (terrain) geom set.
    """
    return tuple(body if "/" in body else f"{entity_name}/{body}" for body in body_names)


def read_body_contact_forces(
    env: ManagerBasedRlEnv,
    entity_name: str,
    body_ids: "Sequence[int] | slice | None" = None,
) -> torch.Tensor:
    """Per-body net contact force norms, shape ``(N, num_bodies)``.

    Semantics of ``ContactSensor.data.force_history`` reduced as
    ``max(norm(.), dim=history)`` in InstinctMJ: the maximum force magnitude
    seen across the history window per body. UniLab's body-pair batch is a
    per-refresh snapshot; the wiring layer latches per-step maxima when the
    request is compiled with history. With a single sample the two agree.
    """
    entity = env.scene[entity_name]
    names = body_pair_contact_request(entity_name, entity.body_names)
    batch = env.scene.read_plan.body_pair_contact_view(entity, names)
    force = batch.force  # (N, bodies, 3)
    norms = torch.linalg.vector_norm(force, dim=-1)
    if body_ids is not None:
        if isinstance(body_ids, slice):
            return norms[:, body_ids]
        index = torch.tensor([int(i) for i in body_ids], device=norms.device, dtype=torch.long)
        return norms.index_select(1, index)
    return norms


__all__ = ["body_pair_contact_request", "read_body_contact_forces", "contact_sensor_view"]


class _ContactData:
    def __init__(self, force_history: torch.Tensor) -> None:
        self.force_history = force_history
        self.last_air_time: torch.Tensor | None = None
        self.last_contact_time: torch.Tensor | None = None


class ContactSensorAdapter:
    """mjlab ``ContactSensor``-shaped read view over UniLab body-pair contacts.

    ``force_history`` is ``(N, B, H, 3)`` — with a single compiled sample per
    step the history dimension is 1, and ``max(norm(.), dim=-1)`` consumers
    reduce over it unchanged. ``last_air_time`` / ``last_contact_time`` need
    per-step contact-timing bookkeeping at the wiring layer; the perceptive
    cfg does not use them (only ``undesired_contacts`` reads forces).
    """

    def __init__(self, env: ManagerBasedRlEnv, name: str) -> None:
        self._env = env
        self._name = name
        self.data = _ContactData(read_body_contact_forces(env, name).unsqueeze(-1).unsqueeze(-1))

    @property
    def name(self) -> str:
        return self._name

    def reset(self, env_ids=None) -> None:  # noqa: ARG002 - wiring owns timing state
        raise NotImplementedError("contact timing (air/contact time) wiring pending; not used by the perceptive cfg.")


def contact_sensor_view(env: ManagerBasedRlEnv, name: str) -> ContactSensorAdapter:
    return ContactSensorAdapter(env, name)
