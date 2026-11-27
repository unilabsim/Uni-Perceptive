"""Shims for the InstinctMJ G1 asset cfg names.

The popsicle robot is now the generated entity XML
(``assets/robots/g1/shadowing_popsicle/g1.xml``) carrying the beyondmimic
actuators; the scene wiring reads it from the conf YAML. These shims keep the
ported cfg imports alive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

G1_MJCF_PATH = "src/uniperceptive/assets/robots/g1/shadowing_popsicle/g1.xml"


@dataclass(kw_only=True)
class _ActuatorCfg:
    target_names_expr: tuple = ()
    effort_limit: float = 88.0
    stiffness: float = 0.0
    damping: float = 0.0
    armature: float = 0.0


@dataclass(kw_only=True)
class G1PopsicleEntityCfg:
    model_file: str = G1_MJCF_PATH
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.82)


G1_29DOF_TORSOBASE_POPSICLE_CFG = G1PopsicleEntityCfg()


def beyondmimic_action_scale() -> float:
    return 0.5


beyondmimic_g1_29dof_actuator_cfgs: tuple = ()
beyondmimic_g1_29dof_delayed_actuator_cfgs: tuple = ()
beyondmimic_g1_29dof_actuator_cfgs = tuple(_ActuatorCfg() for _ in range(7))
beyondmimic_g1_29dof_delayed_actuator_cfgs = beyondmimic_g1_29dof_actuator_cfgs

__all__ = [name for name in globals() if not name.startswith("_")]
