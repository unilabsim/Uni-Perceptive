"""Frozen low-level G1 locomotion backends for the navigation action term.

Ported from InstinctMJ ``instinct_mj.control`` (frozen_locomotion.py /
unitree_onnx_locomotion.py) with the mjlab entity access replaced by explicit
tensors supplied by the UniLab navigation action term. The 96/98-dimensional
observation contracts, command limits, and validation gates are unchanged.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import cast

import numpy as np
import torch
import yaml
from torch import nn

_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets/robots/g1/navigation_unitree"
DEFAULT_ONNX = _ASSET_DIR / "policy/policy.onnx"
DEFAULT_DEPLOY = _ASSET_DIR / "policy/deploy.yaml"

# Body order in the official g1.xml. deploy.yaml joint_ids_map is identity.
OFFICIAL_JOINT_ORDER = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_deploy_contract(onnx_path: Path) -> tuple[Path, torch.Tensor, float, float, torch.Tensor]:
    """Resolve the frozen deploy.yaml contract shared by every low-level backend."""
    deploy_path = onnx_path.parent / "deploy.yaml"
    if onnx_path.suffix != ".onnx" or not onnx_path.is_file() or not deploy_path.is_file():
        raise FileNotFoundError(f"Expected policy.onnx with a sibling deploy.yaml, got {onnx_path}")
    deploy = yaml.safe_load(deploy_path.read_text())
    ranges = deploy["commands"]["base_velocity"]["ranges"]
    limits = torch.tensor(
        [ranges[key] for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")], dtype=torch.float32
    )
    control_dt = float(deploy["step_dt"])
    if abs(control_dt - 0.02) > 1e-9:
        raise ValueError(f"Official policy control period must be 0.02 s, got {control_dt}")
    phase_period = float(deploy["observations"]["gait_phase"]["params"]["period"])
    default_joint_pos = torch.tensor(deploy["default_joint_pos"], dtype=torch.float32)
    if tuple(deploy["joint_ids_map"]) != tuple(range(29)):
        raise ValueError(
            "deploy.yaml joint_ids_map is not identity; official joint order would be wrong"
        )
    if default_joint_pos.shape != (29,):
        raise ValueError("deploy.yaml default_joint_pos must contain 29 values")
    return deploy_path, limits, control_dt, phase_period, default_joint_pos


class _UnitreeLocomotionBase(nn.Module):
    """Shared frozen-policy interface: 98-dim observation assembly and commands.

    Subclasses supply ``limits``, ``phase_period`` and ``stand_norm`` from the
    deploy.yaml contract and implement ``forward`` on their own runtime.
    """

    def train(self, mode: bool = True):
        return super().train(False)

    def command(self, nominal: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return (nominal + residual).clamp(self.limits[:, 0], self.limits[:, 1])

    def observe(
        self,
        ang_vel_b: torch.Tensor,
        gravity_b: torch.Tensor,
        joint_pos_rel: torch.Tensor,
        joint_vel: torch.Tensor,
        velocity: torch.Tensor,
        previous: torch.Tensor,
        time_s: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble one 98-wide observation per environment.

        ``time_s`` is seconds since that environment's low-level clock was
        reset. ``gravity_b`` is the projected gravity (R^T g-hat).
        """
        phase = torch.remainder(time_s, self.phase_period) / self.phase_period
        angle = phase * (2.0 * torch.pi)
        encoded = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
        standing = torch.linalg.norm(velocity, dim=-1) < self.stand_norm
        encoded = torch.where(standing.unsqueeze(-1), torch.zeros_like(encoded), encoded)
        observation = torch.cat(
            (
                ang_vel_b,
                gravity_b,
                velocity,
                encoded,
                joint_pos_rel,
                joint_vel,
                previous,
            ),
            dim=-1,
        )
        if observation.shape[-1] != 98:
            raise ValueError(
                f"Official observation must be 98-dimensional, got {observation.shape[-1]}"
            )
        return observation


class UnitreeOnnxLocomotion(_UnitreeLocomotionBase):
    """Official unitree_rl_mjlab G1 velocity policy.

    The ONNX file maps a 98-dimensional observation to 29 joint targets.
    Observation order, command limits and the 0.6 s gait phase follow
    deploy.yaml. The phase clock is the caller's low-level time in seconds,
    advancing 0.02 s per control tick. It must not use the 10 Hz navigation
    step.
    """

    def __init__(self, checkpoint: str | None = None, device: str = "cpu"):
        super().__init__()
        import onnx
        import onnxruntime as ort

        onnx_path = Path(checkpoint).expanduser().resolve() if checkpoint else DEFAULT_ONNX
        deploy_path, limits, control_dt, phase_period, default_joint_pos = _load_deploy_contract(
            onnx_path
        )
        self.register_buffer("limits", limits)
        self.control_dt = control_dt
        self.phase_period = phase_period
        self.stand_norm = 0.1
        self.default_joint_pos = default_joint_pos
        # The released graph fixes the leading dimension at 1; relax it so one
        # session call covers every environment.
        model = onnx.load(str(onnx_path))
        for value in (*model.graph.input, *model.graph.output):
            value.type.tensor_type.shape.dim[0].dim_param = "batch"
        # A single non-spinning thread keeps ONNX Runtime from contending with
        # the MuJoCo physics thread pool between ticks.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.fingerprint = {
            "onnx_sha256": _sha256(onnx_path),
            "deploy_sha256": _sha256(deploy_path),
        }
        self.onnx_path = onnx_path
        self.eval()
        self.to(device)

    @torch.no_grad()
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != 98 or not torch.isfinite(observation).all():
            raise ValueError("Expected finite 98-dimensional official observations")
        rows = observation.detach().cpu().numpy().astype(np.float32)
        if rows.ndim == 1:
            rows = rows[None, :]
        raw = self.session.run(None, {self.input_name: rows})[0]
        return torch.as_tensor(raw, dtype=observation.dtype, device=observation.device)


class UnitreeTorchLocomotion(_UnitreeLocomotionBase):
    """Official unitree G1 velocity policy executed as a native torch MLP.

    Weights are parsed from the released policy.onnx at load time, so the
    artifact and its fingerprint stay authoritative and inference runs on the
    environment device with no host transfers. ONNX Runtime CPU and torch GPU
    disagree in the last float32 bits, so workloads that need the bitwise
    ONNX contract keep ``backend='unitree_onnx'``. Construction cross-checks
    the parsed graph against ONNX Runtime on deterministic inputs and fails
    closed beyond the tolerance below.
    """

    _ORT_CROSSCHECK_TOLERANCE = 1e-4

    def __init__(self, checkpoint: str | None = None, device: str = "cpu"):
        super().__init__()
        import onnx

        onnx_path = Path(checkpoint).expanduser().resolve() if checkpoint else DEFAULT_ONNX
        deploy_path, limits, control_dt, phase_period, default_joint_pos = _load_deploy_contract(
            onnx_path
        )
        self.register_buffer("limits", limits)
        self.control_dt = control_dt
        self.phase_period = phase_period
        self.stand_norm = 0.1
        self.default_joint_pos = default_joint_pos
        self.fingerprint = {
            "onnx_sha256": _sha256(onnx_path),
            "deploy_sha256": _sha256(deploy_path),
        }
        self.onnx_path = onnx_path

        model = onnx.load(str(onnx_path))
        initializers = {
            init.name: torch.from_numpy(onnx.numpy_helper.to_array(init).astype(np.float32))
            for init in model.graph.initializer
        }
        mean: torch.Tensor | None = None
        std: torch.Tensor | None = None
        layers: list[nn.Module] = []
        for node in model.graph.node:
            attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
            if node.op_type == "Sub":
                mean = initializers[node.input[1]]
            elif node.op_type == "Div":
                std = initializers[node.input[1]]
            elif node.op_type == "Gemm":
                if attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
                    raise ValueError("Released policy Gemm must use alpha=beta=1")
                if attrs.get("transA", 0):
                    raise ValueError("Released policy Gemm must not transpose activations")
                if not attrs.get("transB", 0):
                    raise ValueError("Released policy Gemm must keep (out, in) weights")
                weight = initializers[node.input[1]]
                bias = initializers[node.input[2]]
                linear = nn.Linear(weight.shape[1], weight.shape[0])
                with torch.no_grad():
                    linear.weight.copy_(weight)
                    linear.bias.copy_(bias)
                layers.append(linear)
            elif node.op_type == "Elu":
                if attrs.get("alpha", 1.0) != 1.0:
                    raise ValueError("Released policy Elu must use alpha=1")
                layers.append(nn.ELU())
            else:
                raise ValueError(f"Unsupported op in the released policy graph: {node.op_type}")
        if mean is None or std is None or mean.shape != (1, 98) or std.shape != (1, 98):
            raise ValueError("Released policy must normalize observations with (1, 98) mean/std")
        if len(layers) != 7:
            raise ValueError(f"Released policy must hold 4 Gemm + 3 Elu layers, got {len(layers)}")
        first = cast(nn.Linear, layers[0])
        last = cast(nn.Linear, layers[-1])
        if first.in_features != 98 or last.out_features != 29:
            raise ValueError(
                f"Released policy must map 98 to 29, got {first.in_features} to {last.out_features}"
            )
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", std)
        self.mlp = nn.Sequential(*layers)
        self._crosscheck_against_onnx()
        self.eval()
        self.to(device)

    @torch.no_grad()
    def _crosscheck_against_onnx(self) -> None:
        """Fail closed when the parsed graph disagrees with ONNX Runtime."""
        reference = UnitreeOnnxLocomotion(str(self.onnx_path), device="cpu")
        generator = torch.Generator().manual_seed(0)
        sample = torch.randn(8, 98, generator=generator)
        diff = (reference(sample) - self.mlp((sample - self.obs_mean) / self.obs_std)).abs().max()
        diff = float(diff)
        if not math.isfinite(diff) or diff > self._ORT_CROSSCHECK_TOLERANCE:
            raise ValueError(
                f"Parsed torch policy disagrees with ONNX Runtime by {diff:.3e}, "
                f"tolerance is {self._ORT_CROSSCHECK_TOLERANCE:.0e}"
            )

    @torch.no_grad()
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != 98 or not torch.isfinite(observation).all():
            raise ValueError("Expected finite 98-dimensional official observations")
        normalized = (observation - self.obs_mean) / self.obs_std
        return self.mlp(normalized)


__all__ = [
    "DEFAULT_DEPLOY",
    "DEFAULT_ONNX",
    "OFFICIAL_JOINT_ORDER",
    "UnitreeOnnxLocomotion",
    "UnitreeTorchLocomotion",
]
