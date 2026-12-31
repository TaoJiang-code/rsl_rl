"""Differentiable SuperMimic observation, reward, termination, and critic heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .rotations import (
    mat33_mul,
    mat33_vec,
    mat_to_6d,
    mat_to_quat,
    quat_to_mat,
    rot_angle_sq,
    so3_log,
    sixd_to_mat,
    yaw_mat,
)

CONTROL_DT = 0.02
SPARSE_TRAJECTORY_FRAME_DIM = 51
SPARSE_TRAJECTORY_ERROR_FRAME_DIM = 36


@dataclass(frozen=True)
class SuperMimicRobotSpec:
    """Robot-dependent tensor dimensions used by the shared SuperMimic implementation."""

    num_joints: int
    num_tracked_bodies: int
    context_dim_override: int | None = None
    actuator_delay_groups: tuple[str, ...] = ()
    observation_error_dim: int = 0
    sparse_goal_dim: int = 0
    auxiliary_control_dim: int = 0
    contact_goal_dim: int = 0

    def __post_init__(self) -> None:
        if self.num_joints <= 0:
            raise ValueError("SuperMimic requires at least one joint.")
        if self.num_tracked_bodies <= 0:
            raise ValueError("SuperMimic requires at least one tracked body.")
        if self.context_dim_override is not None and self.context_dim_override <= 0:
            raise ValueError("SuperMimic context dimension must be positive.")
        if self.observation_error_dim < 0:
            raise ValueError("SuperMimic observation error dimension must be non-negative.")
        if self.sparse_goal_dim < 0:
            raise ValueError("SuperMimic sparse goal dimension must be non-negative.")
        if self.auxiliary_control_dim < 0:
            raise ValueError("SuperMimic auxiliary control dimension must be non-negative.")
        if self.contact_goal_dim < 0:
            raise ValueError("SuperMimic contact goal dimension must be non-negative.")

    @property
    def state_dim(self) -> int:
        return 13 + 2 * self.num_joints

    @property
    def observation_dim(self) -> int:
        return 12 + 3 * self.num_joints + self.observation_error_dim

    @property
    def context_dim(self) -> int:
        return 4 + self.num_joints if self.context_dim_override is None else self.context_dim_override

    @property
    def uses_action_history(self) -> bool:
        return bool(self.actuator_delay_groups)

    @property
    def goal_step_dim(self) -> int:
        return 15 + 2 * self.num_joints

    @property
    def goal_joint_position_offset(self) -> int:
        """Offset of the first future frame's joint positions in a motion goal."""
        return 15

    @property
    def invariant_dim(self) -> int:
        return 13 + 2 * self.num_joints

    @property
    def state_increment_dim(self) -> int:
        return 12 + 2 * self.num_joints

    @property
    def critic_extra_dim(self) -> int:
        return self.num_joints + 3 * self.num_tracked_bodies + 9 + self.context_dim

    def goal_dim(self, goal_frames: int) -> int:
        return self.goal_step_dim * goal_frames + self.contact_goal_dim

    def teleop_goal_dim(self, goal_frames: int) -> int:
        return 3 + 2 * self.num_joints * goal_frames

    def to_dict(self) -> dict[str, int | list[str]]:
        value = {
            "num_joints": self.num_joints,
            "num_tracked_bodies": self.num_tracked_bodies,
        }
        if self.context_dim_override is not None and self.context_dim_override != 4 + self.num_joints:
            value["context_dim"] = self.context_dim_override
        if self.actuator_delay_groups:
            value["actuator_delay_groups"] = list(self.actuator_delay_groups)
        if self.observation_error_dim:
            value["observation_error_dim"] = self.observation_error_dim
        if self.sparse_goal_dim:
            value["sparse_goal_dim"] = self.sparse_goal_dim
        if self.auxiliary_control_dim:
            value["auxiliary_control_dim"] = self.auxiliary_control_dim
        if self.contact_goal_dim:
            value["contact_goal_dim"] = self.contact_goal_dim
        return value

    @classmethod
    def from_dict(cls, value: dict[str, int | list[str]]) -> "SuperMimicRobotSpec":
        return cls(
            num_joints=int(value["num_joints"]),
            num_tracked_bodies=int(value["num_tracked_bodies"]),
            context_dim_override=(
                int(value["context_dim"]) if "context_dim" in value else None
            ),
            actuator_delay_groups=tuple(value.get("actuator_delay_groups", ())),
            observation_error_dim=int(value.get("observation_error_dim", 0)),
            sparse_goal_dim=int(value.get("sparse_goal_dim", 0)),
            auxiliary_control_dim=int(value.get("auxiliary_control_dim", 0)),
            contact_goal_dim=int(value.get("contact_goal_dim", 0)),
        )


# Backward-compatible constants for the existing G1 task and external imports.
G1_ROBOT_SPEC = SuperMimicRobotSpec(num_joints=29, num_tracked_bodies=14)
NUM_JOINTS = G1_ROBOT_SPEC.num_joints
NUM_TRACKED_BODIES = G1_ROBOT_SPEC.num_tracked_bodies
STATE_DIM = G1_ROBOT_SPEC.state_dim
OBS_DIM = G1_ROBOT_SPEC.observation_dim
XI_DIM = G1_ROBOT_SPEC.context_dim
GOAL_STEP_DIM = G1_ROBOT_SPEC.goal_step_dim
INV_DIM = G1_ROBOT_SPEC.invariant_dim
STATE_INCREMENT_DIM = G1_ROBOT_SPEC.state_increment_dim
CRITIC_EXTRA_DIM = G1_ROBOT_SPEC.critic_extra_dim


def flatten_state(state) -> torch.Tensor:
    p, rotation, v, w, q, qd = state
    return torch.cat((p, mat_to_quat(rotation), v, w, q, qd), -1)


def unflatten_state(value: torch.Tensor, num_joints: int | None = None):
    if num_joints is None:
        num_joints = (value.shape[-1] - 13) // 2
    expected_dim = 13 + 2 * num_joints
    if value.shape[-1] != expected_dim:
        raise ValueError(f"State has dimension {value.shape[-1]}, expected {expected_dim}.")
    joint_position_end = 13 + num_joints
    return (
        value[..., 0:3],
        quat_to_mat(value[..., 3:7]),
        value[..., 7:10],
        value[..., 10:13],
        value[..., 13:joint_position_end],
        value[..., joint_position_end:expected_dim],
    )


def invariant_features(state) -> torch.Tensor:
    p, rotation, v, w, q, qd = state
    heading = yaw_mat(rotation)
    rotation_t = rotation.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mat33_mul(heading.transpose(-1, -2), rotation)),
            mat33_vec(rotation_t, v),
            mat33_vec(rotation_t, w),
            q,
            qd,
        ),
        -1,
    )


def normalize_context(context: torch.Tensor) -> torch.Tensor:
    calibration_end = context.shape[-1] - 3
    return torch.cat(
        (
            (context[..., :1] - 0.75) / 0.45,
            context[..., 1:calibration_end] / 0.01,
            context[..., calibration_end:] / 0.05,
        ),
        -1,
    )


@dataclass
class RewardConfig:
    body_position_weight: float = 1.0
    body_position_std: float = 0.3
    body_orientation_weight: float = 1.0
    body_orientation_std: float = 0.4
    body_linear_velocity_weight: float = 1.0
    body_linear_velocity_std: float = 1.0
    body_angular_velocity_weight: float = 1.0
    body_angular_velocity_std: float = 3.14
    root_position_weight: float = 0.5
    root_position_std: float = 0.3
    root_orientation_weight: float = 0.5
    root_orientation_std: float = 0.4
    action_rate_weight: float = -0.1
    joint_limit_weight: float = -2.0
    termination_penalty_weight: float = 0.0
    termination_height: float = 0.25
    termination_tilt: float = 0.8
    termination_body_height: float = 0.25
    teleop_linear_velocity_weight: float = 2.0
    teleop_linear_velocity_std: float = 0.5
    teleop_angular_velocity_weight: float = 2.0
    teleop_angular_velocity_std: float = 0.5
    teleop_body_position_weight: float = 1.0
    teleop_body_position_std: float = 0.3
    teleop_body_orientation_weight: float = 1.0
    teleop_body_orientation_std: float = 0.4
    teleop_root_height_weight: float = 0.5
    teleop_root_height_std: float = 0.3
    self_collision_weight: float = 0.0
    self_collision_minimum_distance: float = 0.12
    power_weight: float = 0.0
    power_scale: float = 500.0


class SuperMimicMDP:
    def __init__(
        self,
        kinematics,
        motion,
        default_joint_position,
        soft_limits,
        robot_spec: SuperMimicRobotSpec,
        context_layout=None,
        end_effector_body_names: tuple[str, ...] = (),
        teleop_body_names: tuple[str, ...] = (),
        cfg=RewardConfig(),
        regularization_cfg: RewardConfig | None = None,
        self_collision_body_pairs: tuple[tuple[str, str], ...] = (),
        action_scale: torch.Tensor | None = None,
        observation_noise: torch.Tensor | None = None,
        actuator_delay_resample_ranges: tuple[tuple[int, int, int] | None, ...] = (),
        keypoint_error_body_names: tuple[str, ...] = (),
        trajectory_body_names: tuple[str, ...] = (),
        trajectory_frames: int = 0,
    ):
        self.kinematics = kinematics
        self.motion = motion
        self.robot_spec = robot_spec
        self.context_layout = context_layout
        self.default_joint_position = default_joint_position
        self.soft_lower = soft_limits[..., 0]
        self.soft_upper = soft_limits[..., 1]
        self.cfg = cfg
        self.regularization_cfg = regularization_cfg or cfg
        tracked_body_names = tuple(motion.cfg.tracked_body_names)
        missing_keypoints = set(keypoint_error_body_names).difference(tracked_body_names)
        if missing_keypoints:
            raise ValueError(
                f"SuperMimic keypoint-error bodies are not tracked: {sorted(missing_keypoints)}."
            )
        if keypoint_error_body_names and (
            len(keypoint_error_body_names) != 5 or robot_spec.observation_error_dim != 27
        ):
            raise ValueError(
                "SuperMimic keypoint errors require five ordered bodies and a 27-D error block."
            )
        if not keypoint_error_body_names and robot_spec.observation_error_dim:
            raise ValueError("An observation error dimension requires keypoint-error bodies.")
        self.keypoint_error_body_ids = tuple(
            tracked_body_names.index(name) for name in keypoint_error_body_names
        )
        missing_trajectory_bodies = set(trajectory_body_names).difference(
            tracked_body_names
        )
        if missing_trajectory_bodies:
            raise ValueError(
                "SuperMimic trajectory-head bodies are not tracked: "
                f"{sorted(missing_trajectory_bodies)}."
            )
        if trajectory_body_names and len(trajectory_body_names) != 6:
            raise ValueError(
                "SuperMimic trajectory feedback requires ordered pelvis, torso, "
                "left/right wrists, and left/right ankles."
            )
        sparse_reference_body_names = tuple(
            getattr(motion.cfg, "sparse_reference_body_names", ())
        )
        if trajectory_body_names and tuple(trajectory_body_names) != (
            sparse_reference_body_names
        ):
            raise ValueError(
                "Trajectory body order must exactly match sparse_reference_body_names."
            )
        if bool(trajectory_body_names) != (int(trajectory_frames) > 0):
            raise ValueError(
                "Trajectory body names and a positive trajectory horizon must be configured together."
            )
        self.trajectory_body_ids = tuple(
            tracked_body_names.index(name) for name in trajectory_body_names
        )
        self.trajectory_frames = int(trajectory_frames)
        self.trajectory_target_dim = (
            self.robot_spec.sparse_goal_dim if self.trajectory_frames else 0
        )
        expected_trajectory_target_dim = (
            self.trajectory_frames * SPARSE_TRAJECTORY_FRAME_DIM
        )
        if self.trajectory_target_dim != expected_trajectory_target_dim:
            raise ValueError(
                "Trajectory feedback requires a 51-D sparse reference per frame; "
                f"got {self.trajectory_target_dim} values for "
                f"{self.trajectory_frames} frames."
            )
        self.trajectory_error_dim = (
            self.trajectory_frames * SPARSE_TRAJECTORY_ERROR_FRAME_DIM
        )
        missing = set(end_effector_body_names).difference(tracked_body_names)
        if missing:
            raise ValueError(f"SuperMimic termination bodies are not tracked: {sorted(missing)}.")
        self.end_effector_body_ids = tuple(
            tracked_body_names.index(name) for name in end_effector_body_names
        )
        missing_teleop = set(teleop_body_names).difference(tracked_body_names)
        if missing_teleop:
            raise ValueError(f"SuperMimic teleop bodies are not tracked: {sorted(missing_teleop)}.")
        self.teleop_body_ids = tuple(tracked_body_names.index(name) for name in teleop_body_names)
        missing_collision = {
            name for pair in self_collision_body_pairs for name in pair
        }.difference(tracked_body_names)
        if missing_collision:
            raise ValueError(
                f"SuperMimic self-collision bodies are not tracked: {sorted(missing_collision)}."
            )
        self.self_collision_body_pairs = tuple(
            (tracked_body_names.index(a), tracked_body_names.index(b))
            for a, b in self_collision_body_pairs
        )
        device = default_joint_position.device
        self.action_scale = (
            torch.ones_like(default_joint_position)
            if action_scale is None
            else action_scale.to(device=device, dtype=torch.float32)
        )
        default_observation_noise = torch.cat(
            (
                torch.full((robot_spec.num_joints,), 0.01),
                torch.full((robot_spec.num_joints,), 0.5),
                torch.full((3,), 0.2),
                torch.full((3,), 0.05),
                torch.zeros(robot_spec.num_joints),
                torch.full((6,), 0.05),
                torch.full((12,), 0.01) if robot_spec.observation_error_dim else torch.empty(0),
                torch.full((15,), 0.05) if robot_spec.observation_error_dim else torch.empty(0),
            )
        )
        self.obs_noise = (
            default_observation_noise
            if observation_noise is None
            else observation_noise.detach().flatten().float()
        ).to(device)
        if self.obs_noise.numel() != robot_spec.observation_dim:
            raise ValueError(
                f"SuperMimic observation noise has {self.obs_noise.numel()} entries, "
                f"expected {robot_spec.observation_dim}."
            )
        if actuator_delay_resample_ranges and (
            len(actuator_delay_resample_ranges) != len(robot_spec.actuator_delay_groups)
        ):
            raise ValueError(
                "Actuator delay resample ranges must match the delayed actuator groups."
            )
        self.actuator_delay_resample_ranges = actuator_delay_resample_ranges

    def goal(self, frame: torch.Tensor, count: int) -> torch.Tensor:
        return self.motion.goal(frame, count)

    def sparse_goal(self, frame: torch.Tensor) -> torch.Tensor:
        return self.motion.sparse_goal(frame)

    def trajectory_targets(self, frame: torch.Tensor) -> torch.Tensor:
        """Return the K-frame 51-D pelvis/torso/wrist/ankle sparse reference."""
        if not self.trajectory_body_ids:
            return frame.new_empty(frame.shape + (0,), dtype=torch.float32)
        targets = self.sparse_goal(frame)
        if targets.shape[-1] != self.trajectory_target_dim:
            raise RuntimeError(
                f"Sparse trajectory target has {targets.shape[-1]} values, expected "
                f"{self.trajectory_target_dim}."
            )
        return targets

    def trajectory_components(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split 51-D sparse frames into five positions and six rotations."""
        expected = self.trajectory_frames * SPARSE_TRAJECTORY_FRAME_DIM
        if values.shape[-1] != expected:
            raise ValueError(
                f"Sparse trajectory has {values.shape[-1]} values, expected {expected}."
            )
        frames = values.reshape(
            values.shape[:-1]
            + (self.trajectory_frames, SPARSE_TRAJECTORY_FRAME_DIM)
        )
        positions = torch.stack(
            (
                frames[..., 0:3],
                frames[..., 15:18],
                frames[..., 24:27],
                frames[..., 33:36],
                frames[..., 42:45],
            ),
            dim=-2,
        )
        rotations = sixd_to_mat(
            torch.stack(
                (
                    frames[..., 3:9],
                    frames[..., 9:15],
                    frames[..., 18:24],
                    frames[..., 27:33],
                    frames[..., 36:42],
                    frames[..., 45:51],
                ),
                dim=-2,
            )
        )
        return positions, rotations

    def measured_trajectory_poses(self, state) -> tuple[torch.Tensor, torch.Tensor]:
        """Run FK and express measured sparse poses in the robot heading frame."""
        if not self.trajectory_body_ids:
            raise RuntimeError("Trajectory feedback is not configured for this task.")
        p, rotation, v, w, q, qd = state
        body_p, body_r, _, _ = self.kinematics.forward(p, rotation, v, w, q, qd)
        ids = self.trajectory_body_ids
        heading_t = yaw_mat(rotation).transpose(-1, -2)
        body_p = mat33_vec(
            heading_t.unsqueeze(-3), body_p[..., ids, :] - p.unsqueeze(-2)
        )
        body_r = mat33_mul(heading_t.unsqueeze(-3), body_r[..., ids, :, :])
        measured_positions = torch.stack(
            (
                body_p[..., 0, :],
                body_p[..., 2, :],
                body_p[..., 3, :],
                body_p[..., 4, :],
                body_p[..., 5, :],
            ),
            dim=-2,
        )
        return measured_positions, body_r

    def trajectory_tracking_error(
        self,
        state,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute K-frame target-minus-current sparse-pose errors."""
        target_p, target_r = self.trajectory_components(targets)
        measured_p, measured_r = self.measured_trajectory_poses(state)
        measured_p = measured_p.unsqueeze(-3)
        measured_r = measured_r.unsqueeze(-4)
        position_error = target_p - measured_p
        relative_rotation = mat33_mul(
            measured_r.transpose(-1, -2), target_r
        )
        identity_6d = mat_to_6d(
            torch.eye(
                3,
                dtype=relative_rotation.dtype,
                device=relative_rotation.device,
            )
        )
        orientation_error = mat_to_6d(relative_rotation) - identity_6d
        limb_errors = torch.cat(
            (position_error[..., 1:, :], orientation_error[..., 2:, :]), dim=-1
        ).flatten(-2)
        return limb_errors.flatten(-2)

    def teleop_goal(
        self,
        frame: torch.Tensor,
        count: int,
        velocity_command: torch.Tensor,
    ) -> torch.Tensor:
        future = self.motion.future_frames(frame, count)
        joint_reference = torch.cat(
            (
                self.motion.gather_command_motion("joint_pos", future),
                0.1 * self.motion.gather_command_motion("joint_vel", future),
            ),
            dim=-1,
        ).flatten(-2)
        return torch.cat((velocity_command, joint_reference), dim=-1)

    def reference_velocity_command(self, frame: torch.Tensor) -> torch.Tensor:
        """Reference planar velocity in its yaw frame plus world yaw rate."""
        root_rotation = quat_to_mat(self.motion.body_quat_w[frame, 0])
        heading_t = yaw_mat(root_rotation).transpose(-1, -2)
        root_velocity = self.motion.body_lin_vel_w[frame, 0]
        local_velocity = mat33_vec(heading_t, root_velocity)
        yaw_rate = self.motion.body_ang_vel_w[frame, 0, 2:3]
        return torch.cat((local_velocity[..., :2], yaw_rate), dim=-1)

    def observation(
        self,
        state,
        previous_action,
        context,
        frame,
        reference_yaw_rotation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p, rotation, v, w, q, qd = state
        rotation_t = rotation.transpose(-1, -2)
        calibration_slice = (
            slice(1, 1 + self.robot_spec.num_joints)
            if self.context_layout is None
            else self.context_layout.calibration_offset
        )
        calibration = context[..., calibration_slice]
        projected_gravity = -rotation[..., 2, :]
        reference_rotation = quat_to_mat(
            self.motion.gather_command_motion("body_quat_w", frame)[..., 0, :]
        )
        if reference_yaw_rotation is not None:
            reference_rotation = mat33_mul(reference_yaw_rotation, reference_rotation)
        relative_reference = mat_to_6d(mat33_mul(rotation_t, reference_rotation))
        observation = torch.cat(
            (
                q - self.default_joint_position - calibration,
                qd,
                mat33_vec(rotation_t, w),
                projected_gravity,
                previous_action,
                relative_reference,
            ),
            -1,
        )
        if not self.keypoint_error_body_ids:
            return observation
        body_p, body_r, _, _ = self.kinematics.forward(p, rotation, v, w, q, qd)
        ids = self.keypoint_error_body_ids
        body_p = body_p[..., ids, :]
        body_r = body_r[..., ids, :, :]
        heading_t = yaw_mat(rotation).transpose(-1, -2)
        robot_local_p = mat33_vec(heading_t.unsqueeze(-3), body_p - p.unsqueeze(-2))
        robot_local_r = mat33_mul(heading_t.unsqueeze(-3), body_r)

        reference_root_p = self.motion.body_pos_w[frame, 0]
        reference_root_r = quat_to_mat(self.motion.body_quat_w[frame, 0])
        reference_body_p = self.motion.body_pos_w[frame][..., ids, :]
        reference_body_r = quat_to_mat(self.motion.body_quat_w[frame][..., ids, :])
        reference_heading_t = yaw_mat(reference_root_r).transpose(-1, -2)
        reference_local_p = mat33_vec(
            reference_heading_t.unsqueeze(-3),
            reference_body_p - reference_root_p.unsqueeze(-2),
        )
        reference_local_r = mat33_mul(reference_heading_t.unsqueeze(-3), reference_body_r)
        orientation_error = so3_log(
            mat33_mul(reference_local_r.transpose(-1, -2), robot_local_r)
        )
        keypoint_error = torch.cat(
            (
                (robot_local_p[..., 1:, :] - reference_local_p[..., 1:, :]).flatten(-2),
                orientation_error[..., 1:, :].flatten(-2),
                orientation_error[..., 0, :],
            ),
            dim=-1,
        )
        return torch.cat((observation, keypoint_error), dim=-1)

    def add_noise(self, observation: torch.Tensor) -> torch.Tensor:
        return observation + (2 * torch.rand_like(observation) - 1) * self.obs_noise

    def reanchor_reference(self, state, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the frozen SE(2) transform that aligns this reference frame to state."""
        p, rotation, _, _, _, _ = state
        reference_p = self.motion.body_pos_w[frame, 0]
        reference_r = quat_to_mat(self.motion.body_quat_w[frame, 0])
        yaw_rotation = yaw_mat(mat33_mul(rotation, reference_r.transpose(-1, -2)))
        rotated_reference_p = mat33_vec(yaw_rotation, reference_p)
        translation = torch.cat(
            (
                p[..., :2] - rotated_reference_p[..., :2],
                torch.zeros_like(p[..., 2:3]),
            ),
            dim=-1,
        )
        return yaw_rotation, translation

    def reward(
        self,
        state,
        frame,
        action,
        previous_action,
        return_terms: bool = False,
        termination: torch.Tensor | None = None,
        reference_yaw_rotation: torch.Tensor | None = None,
        reference_translation: torch.Tensor | None = None,
        include_regularization: bool = True,
    ):
        cfg = self.cfg
        p, rotation, v, w, q, qd = state
        body_p, body_r, body_v, body_w = self.kinematics.forward(p, rotation, v, w, q, qd)
        reference_p = self.motion.body_pos_w[frame, 0]
        reference_r = quat_to_mat(self.motion.body_quat_w[frame, 0])
        reference_body_p_raw = self.motion.body_pos_w[frame]
        reference_body_r_raw = quat_to_mat(self.motion.body_quat_w[frame])
        reference_body_v = self.motion.body_lin_vel_w[frame]
        reference_body_w = self.motion.body_ang_vel_w[frame]
        if reference_yaw_rotation is not None:
            yaw = reference_yaw_rotation.unsqueeze(-3)
            reference_p = mat33_vec(reference_yaw_rotation, reference_p)
            reference_r = mat33_mul(reference_yaw_rotation, reference_r)
            reference_body_p_raw = mat33_vec(yaw, reference_body_p_raw)
            reference_body_r_raw = mat33_mul(yaw, reference_body_r_raw)
            reference_body_v = mat33_vec(yaw, reference_body_v)
            reference_body_w = mat33_vec(yaw, reference_body_w)
        if reference_translation is not None:
            reference_p = reference_p + reference_translation
            reference_body_p_raw = reference_body_p_raw + reference_translation.unsqueeze(-2)
        yaw_delta = yaw_mat(mat33_mul(rotation, reference_r.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], reference_p[..., 2:3]), -1)
        yaw_delta_bodies = yaw_delta.unsqueeze(-3)
        reference_body_p = anchor.unsqueeze(-2) + mat33_vec(
            yaw_delta_bodies, reference_body_p_raw - reference_p.unsqueeze(-2)
        )
        reference_body_r = mat33_mul(yaw_delta_bodies, reference_body_r_raw)
        body_position_error = (reference_body_p - body_p).square().sum(-1).mean(-1)
        body_orientation_error = rot_angle_sq(reference_body_r, body_r).mean(-1)
        body_linear_velocity_error = (reference_body_v - body_v).square().sum(-1).mean(-1)
        body_angular_velocity_error = (reference_body_w - body_w).square().sum(-1).mean(-1)
        root_position_error = (reference_p - p).square().sum(-1)
        root_orientation_error = rot_angle_sq(reference_r, rotation)
        tracking = (
            cfg.body_position_weight
            * torch.exp(-body_position_error / cfg.body_position_std**2)
            + cfg.body_orientation_weight
            * torch.exp(-body_orientation_error / cfg.body_orientation_std**2)
            + cfg.body_linear_velocity_weight
            * torch.exp(-body_linear_velocity_error / cfg.body_linear_velocity_std**2)
            + cfg.body_angular_velocity_weight
            * torch.exp(-body_angular_velocity_error / cfg.body_angular_velocity_std**2)
            + cfg.root_position_weight
            * torch.exp(-root_position_error / cfg.root_position_std**2)
            + cfg.root_orientation_weight
            * torch.exp(-root_orientation_error / cfg.root_orientation_std**2)
        )
        reward = tracking * CONTROL_DT
        regularization, regularization_terms = self.regularization_reward(
            state,
            action,
            previous_action,
            context=None,
            termination=termination,
            return_terms=True,
        )
        if include_regularization:
            reward = reward + regularization
        if return_terms:
            return reward, {
                "tracking": tracking * CONTROL_DT,
                "body_position_error": body_position_error,
                "body_orientation_error": body_orientation_error,
                "root_position_error": root_position_error,
                **regularization_terms,
            }
        return reward

    def regularization_reward(
        self,
        state,
        action,
        previous_action,
        context: torch.Tensor | None,
        termination: torch.Tensor | None = None,
        return_terms: bool = False,
    ):
        cfg = self.regularization_cfg
        _, _, _, _, q, qd = state
        action_rate = (action - previous_action).square().sum(-1)
        joint_limit = (torch.relu(q - self.soft_upper) + torch.relu(self.soft_lower - q)).sum(-1)
        body_p = self.kinematics.forward(*state)[0]
        self_collision = torch.zeros_like(action_rate)
        if self.self_collision_body_pairs:
            ids_a = [pair[0] for pair in self.self_collision_body_pairs]
            ids_b = [pair[1] for pair in self.self_collision_body_pairs]
            distances = torch.linalg.vector_norm(body_p[..., ids_a, :] - body_p[..., ids_b, :], dim=-1)
            self_collision = torch.relu(
                cfg.self_collision_minimum_distance - distances
            ).square().sum(-1)

        power = torch.zeros_like(action_rate)
        if context is not None and self.context_layout is not None:
            calibration = context[..., self.context_layout.calibration_offset]
            stiffness = context[..., self.context_layout.stiffness]
            damping = context[..., self.context_layout.damping]
            effort_limit = context[..., self.context_layout.effort_limit]
            target = self.default_joint_position + calibration + self.action_scale * action
            torque = torch.clamp(stiffness * (target - q) - damping * qd, -effort_limit, effort_limit)
            power = torch.relu(torque * qd).div(cfg.power_scale).square().sum(-1)

        termination_penalty = torch.zeros_like(action_rate) if termination is None else termination
        reward = (
            cfg.action_rate_weight * action_rate
            + cfg.joint_limit_weight * joint_limit
            + cfg.self_collision_weight * self_collision
            + cfg.power_weight * power
            + cfg.termination_penalty_weight * termination_penalty
        ) * CONTROL_DT
        if return_terms:
            return reward, {
                "action_rate": action_rate,
                "joint_limit": joint_limit,
                "self_collision": self_collision,
                "power": power,
                "termination_penalty": termination_penalty,
            }
        return reward

    def teleop_reward(
        self,
        state,
        frame,
        velocity_command,
        action,
        previous_action,
        termination: torch.Tensor | None = None,
        include_regularization: bool = True,
    ) -> torch.Tensor:
        cfg = self.cfg
        p, rotation, v, w, q, qd = state
        body_p, body_r, _, _ = self.kinematics.forward(p, rotation, v, w, q, qd)
        reference_p = self.motion.body_pos_w[frame, 0]
        reference_r = quat_to_mat(self.motion.body_quat_w[frame, 0])
        yaw_delta = yaw_mat(mat33_mul(rotation, reference_r.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], reference_p[..., 2:3]), -1)
        yaw_delta_bodies = yaw_delta.unsqueeze(-3)
        reference_body_p = anchor.unsqueeze(-2) + mat33_vec(
            yaw_delta_bodies, self.motion.body_pos_w[frame] - reference_p.unsqueeze(-2)
        )
        reference_body_r = mat33_mul(
            yaw_delta_bodies, quat_to_mat(self.motion.body_quat_w[frame])
        )

        if not self.teleop_body_ids:
            raise RuntimeError("Teleop reward requires at least one tracked upper-body link.")
        ids = self.teleop_body_ids
        body_position_error = (
            reference_body_p[..., ids, :] - body_p[..., ids, :]
        ).square().sum(-1).mean(-1)
        body_orientation_error = rot_angle_sq(
            reference_body_r[..., ids, :, :], body_r[..., ids, :, :]
        ).mean(-1)
        heading_t = yaw_mat(rotation).transpose(-1, -2)
        local_velocity = mat33_vec(heading_t, v)
        linear_velocity_error = (velocity_command[..., :2] - local_velocity[..., :2]).square().sum(-1)
        angular_velocity_error = (velocity_command[..., 2] - w[..., 2]).square()
        root_height_error = (reference_p[..., 2] - p[..., 2]).square()
        action_rate = (action - previous_action).square().sum(-1)
        joint_limit = (torch.relu(q - self.soft_upper) + torch.relu(self.soft_lower - q)).sum(-1)
        termination_penalty = torch.zeros_like(action_rate) if termination is None else termination
        reference_reward = (
            cfg.teleop_linear_velocity_weight
            * torch.exp(-linear_velocity_error / cfg.teleop_linear_velocity_std**2)
            + cfg.teleop_angular_velocity_weight
            * torch.exp(-angular_velocity_error / cfg.teleop_angular_velocity_std**2)
            + cfg.teleop_body_position_weight
            * torch.exp(-body_position_error / cfg.teleop_body_position_std**2)
            + cfg.teleop_body_orientation_weight
            * torch.exp(-body_orientation_error / cfg.teleop_body_orientation_std**2)
            + cfg.teleop_root_height_weight
            * torch.exp(-root_height_error / cfg.teleop_root_height_std**2)
        ) * CONTROL_DT
        if not include_regularization:
            return reference_reward
        return reference_reward + (
            cfg.action_rate_weight * action_rate
            + cfg.joint_limit_weight * joint_limit
            + cfg.termination_penalty_weight * termination_penalty
        ) * CONTROL_DT

    def mixed_reward(
        self,
        state,
        frame,
        velocity_command,
        teleop_task,
        action,
        previous_action,
        reference_yaw_rotation,
        reference_translation,
        termination: torch.Tensor | None = None,
        include_regularization: bool = True,
    ) -> torch.Tensor:
        motion_reward = self.reward(
            state,
            frame,
            action,
            previous_action,
            termination=termination,
            reference_yaw_rotation=reference_yaw_rotation,
            reference_translation=reference_translation,
            include_regularization=include_regularization,
        )
        teleop_reward = self.teleop_reward(
            state,
            frame,
            velocity_command,
            action,
            previous_action,
            termination=termination,
            include_regularization=include_regularization,
        )
        return torch.where(teleop_task.bool(), teleop_reward, motion_reward)

    def advance_context(self, context: torch.Tensor, episode_step=None, recovery_window_steps=None) -> torch.Tensor:
        if self.context_layout is None:
            return context
        updated = context.clone()
        push_velocity = getattr(self.context_layout, "push_velocity", None)
        if push_velocity is not None:
            # A velocity impulse is instantaneous. It affects only the transition carrying it.
            updated[..., push_velocity] = 0.0
        delay_slice = getattr(self.context_layout, "actuator_delay", None)
        if delay_slice is not None:
            sampled_delay = None
            sampled_range = None
            for index, delay_range in enumerate(self.actuator_delay_resample_ranges):
                if delay_range is None:
                    continue
                minimum, maximum, normalizer = delay_range
                if sampled_range is not None and delay_range != sampled_range:
                    raise ValueError(
                        "Control-step actuator delay groups must share one delay range."
                    )
                if sampled_delay is None:
                    sampled_range = delay_range
                    sampled_delay = torch.randint(
                        minimum,
                        maximum + 1,
                        updated.shape[:-1],
                        device=updated.device,
                    )
                updated[..., delay_slice.start + index] = sampled_delay / float(normalizer)
        if episode_step is not None and recovery_window_steps is not None:
            active = updated[..., self.context_layout.recovery_active].squeeze(-1)
            active = active * (episode_step < recovery_window_steps).to(active.dtype)
            updated[..., self.context_layout.recovery_active] = active[..., None]
            updated[..., self.context_layout.recovery_assist] *= active[..., None]
        return updated

    def soft_termination(
        self,
        state,
        frame,
        context: torch.Tensor | None = None,
        height_temperature=0.02,
        tilt_temperature=0.04,
        return_terms: bool = False,
    ):
        p, rotation, v, w, q, qd = state
        reference_p = self.motion.body_pos_w[frame, 0]
        reference_r = quat_to_mat(self.motion.body_quat_w[frame, 0])
        height_error = (reference_p[..., 2] - p[..., 2]).abs()
        tilt_error = (reference_r[..., 2, 2] - rotation[..., 2, 2]).abs()
        height_failure = torch.sigmoid(
            (height_error - self.cfg.termination_height) / height_temperature
        )
        tilt_failure = torch.sigmoid(
            (tilt_error - self.cfg.termination_tilt) / tilt_temperature
        )
        failure = 1.0 - (1.0 - height_failure) * (1.0 - tilt_failure)
        body_failure = torch.zeros_like(failure)
        if self.end_effector_body_ids:
            body_p = self.kinematics.forward(p, rotation, v, w, q, qd)[0]
            reference_body_p = self.motion.body_pos_w[frame]
            body_height_error = (
                reference_body_p[..., self.end_effector_body_ids, 2]
                - body_p[..., self.end_effector_body_ids, 2]
            ).abs().amax(-1)
            body_failure = torch.sigmoid(
                (body_height_error - self.cfg.termination_body_height) / height_temperature
            )
            failure = 1.0 - (1.0 - failure) * (1.0 - body_failure)

        enabled = torch.ones_like(failure)
        if context is not None and self.context_layout is not None:
            recovery_active = context[..., self.context_layout.recovery_active].squeeze(-1)
            enabled = 1.0 - recovery_active
            failure = failure * enabled
        if not return_terms:
            return failure
        return failure, {
            "height": height_failure * enabled,
            "tilt": tilt_failure * enabled,
            "end_effector": body_failure * enabled,
        }

    def critic_features(self, state, frame, normalized_context):
        p, rotation, v, w, q, qd = state
        heading_t = yaw_mat(rotation).transpose(-1, -2)
        reference_p = self.motion.body_pos_w[frame, 0]
        reference_r = quat_to_mat(self.motion.body_quat_w[frame, 0])
        body_p = self.kinematics.forward(p, rotation, v, w, q, qd)[0]
        yaw_delta = yaw_mat(mat33_mul(rotation, reference_r.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], reference_p[..., 2:3]), -1)
        reference_body_p = anchor.unsqueeze(-2) + mat33_vec(
            yaw_delta.unsqueeze(-3),
            self.motion.body_pos_w[frame] - reference_p.unsqueeze(-2),
        )
        body_error = mat33_vec(
            heading_t.unsqueeze(-3), reference_body_p - body_p
        ).flatten(-2)
        root_error = mat33_vec(heading_t, reference_p - p)
        relative_rotation = mat_to_6d(
            mat33_mul(rotation.transpose(-1, -2), reference_r)
        )
        return torch.cat(
            (
                invariant_features(state),
                self.motion.joint_pos[frame] - q,
                body_error,
                root_error,
                relative_rotation,
                normalized_context,
            ),
            -1,
        )
