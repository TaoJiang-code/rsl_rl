"""JIT and ONNX export for SuperMimic's shared-decoder policy."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

from .mdp import SuperMimicRobotSpec


class _SuperMimicExportPolicy(nn.Module):
    """FP32 inference graph with the policy normalizers embedded."""

    def __init__(self, policy: nn.Module, interface: str = "motion"):
        super().__init__()
        self.policy = copy.deepcopy(policy).cpu().eval()
        self.interface = interface

    def forward(self, observation_history: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if self.interface == "motion":
            return self.policy(observation_history, goal)
        if self.interface == "sparse":
            return self.policy.forward_sparse(observation_history, goal)
        return self.policy.forward_teleop(observation_history, goal)

    def forward_sparse(
        self, observation_history: torch.Tensor, sparse_goal: torch.Tensor
    ) -> torch.Tensor:
        return self.policy.forward_sparse(observation_history, sparse_goal)

    def forward_sparse_with_tracking_error(
        self,
        observation_history: torch.Tensor,
        sparse_goal: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.forward_sparse_with_tracking_error(
            observation_history, sparse_goal, tracking_error
        )

    def forward_latent_with_tracking_error(
        self,
        observation_history: torch.Tensor,
        latent: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.forward_latent_with_tracking_error(
            observation_history, latent, tracking_error
        )

    def forward_with_tracking_error(
        self,
        observation_history: torch.Tensor,
        goal: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.forward_with_tracking_error(
            observation_history, goal, tracking_error
        )

    def reconstruct_trajectory(self, goal: torch.Tensor) -> torch.Tensor:
        return self.policy.reconstruct_trajectory(self.policy.encode_motion(goal))

    def reconstruct_sparse_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        return self.policy.reconstruct_trajectory(latent)

    def forward_teleop(
        self, observation_history: torch.Tensor, teleop_goal: torch.Tensor
    ) -> torch.Tensor:
        return self.policy.forward_teleop(observation_history, teleop_goal)


class _SuperMimicTrajectoryExportPolicy(_SuperMimicExportPolicy):
    """Motion export whose primary entry point requires explicit tracking error."""

    def forward(
        self,
        observation_history: torch.Tensor,
        goal: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.forward_with_tracking_error(
            observation_history, goal, tracking_error
        )


class _SuperMimicUnifiedOnnxPolicy(nn.Module):
    """Expose the fixed-width multi-interface method as the ONNX forward graph."""

    def __init__(self, model: _SuperMimicExportPolicy):
        super().__init__()
        self.model = model

    def forward(
        self,
        observation_history: torch.Tensor,
        goal: torch.Tensor,
        interface_id: torch.Tensor,
    ) -> torch.Tensor:
        action = self.model(observation_history, goal[..., : self.model.policy.goal_dim])
        selector = interface_id.reshape(-1, 1)
        if self.model.policy.sparse_encoder is not None:
            sparse_action = self.model.forward_sparse(
                observation_history,
                goal[..., : self.model.policy.sparse_goal_dim],
            )
            action = torch.where(selector == 1, sparse_action, action)
        if self.model.policy.teleop_encoder is not None:
            teleop_action = self.model.forward_teleop(
                observation_history,
                goal[..., : self.model.policy.teleop_goal_dim],
            )
            action = torch.where(selector == 2, teleop_action, action)
        return action


class _SuperMimicTrajectoryUnifiedOnnxPolicy(nn.Module):
    """Multi-interface ONNX graph with explicit motion tracking feedback."""

    def __init__(self, model: _SuperMimicExportPolicy):
        super().__init__()
        self.model = model

    def forward(
        self,
        observation_history: torch.Tensor,
        goal: torch.Tensor,
        interface_id: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        action = self.model.forward_with_tracking_error(
            observation_history,
            goal[..., : self.model.policy.goal_dim],
            tracking_error,
        )
        selector = interface_id.reshape(-1, 1)
        if self.model.policy.sparse_encoder is not None:
            sparse_action = self.model.forward_sparse_with_tracking_error(
                observation_history,
                goal[..., : self.model.policy.sparse_goal_dim],
                tracking_error,
            )
            action = torch.where(selector == 1, sparse_action, action)
        if self.model.policy.teleop_encoder is not None:
            teleop_action = self.model.forward_teleop(
                observation_history,
                goal[..., : self.model.policy.teleop_goal_dim],
            )
            action = torch.where(selector == 2, teleop_action, action)
        return action


class _SuperMimicTrajectoryOnnxPolicy(nn.Module):
    def __init__(self, model: _SuperMimicExportPolicy):
        super().__init__()
        self.model = model

    def forward(
        self,
        observation_history: torch.Tensor,
        goal: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.forward_with_tracking_error(
            observation_history, goal, tracking_error
        )


def export_supermimic_policy(
    policy: nn.Module,
    path: str | Path,
    robot_spec: SuperMimicRobotSpec,
    history_length: int,
    goal_frames: int,
    jit_filename: str = "policy.pt",
    onnx_filename: str = "policy.onnx",
    metadata_filename: str = "policy_io.json",
    interface: str = "motion",
) -> tuple[Path, Path]:
    """Export a SuperMimic policy with dynamic batch size and explicit history/goal inputs."""
    export_dir = Path(path)
    export_dir.mkdir(parents=True, exist_ok=True)
    if interface not in ("motion", "sparse", "teleop"):
        raise ValueError(f"Unknown SuperMimic export interface: {interface!r}.")
    if interface == "motion":
        goal_dim = robot_spec.goal_dim(goal_frames)
    elif interface == "sparse":
        goal_dim = robot_spec.sparse_goal_dim
    else:
        goal_dim = robot_spec.teleop_goal_dim(goal_frames)
    expected = (
        robot_spec.observation_dim,
        robot_spec.goal_dim(goal_frames),
        robot_spec.num_joints,
    )
    actual = (policy.obs_dim, policy.goal_dim, policy.action_dim)
    if actual != expected:
        raise ValueError(f"Policy dimensions {actual} do not match robot spec dimensions {expected}.")
    if policy.contact_goal_dim != robot_spec.contact_goal_dim:
        raise ValueError("Policy and robot spec use different contact goal dimensions.")
    if policy.observation_error_dim != robot_spec.observation_error_dim:
        raise ValueError(
            "Policy and robot spec use different observation error dimensions: "
            f"{policy.observation_error_dim} != {robot_spec.observation_error_dim}."
        )
    if interface == "teleop" and (
        policy.teleop_encoder is None
        or policy.teleop_goal_norm is None
        or policy.teleop_goal_dim != goal_dim
    ):
        raise ValueError("Policy does not contain the expected teleop encoder.")
    if interface == "sparse" and (
        policy.sparse_encoder is None
        or policy.sparse_goal_norm is None
        or policy.sparse_goal_dim != goal_dim
        or goal_dim <= 0
    ):
        raise ValueError("Policy does not contain the expected sparse-reference encoder.")
    has_trajectory_feedback = policy.trajectory_error_dim > 0
    if has_trajectory_feedback and interface != "motion":
        raise ValueError(
            "Trajectory-feedback policies currently export through the motion interface."
        )
    has_sparse = (
        policy.sparse_encoder is not None
        and policy.sparse_goal_norm is not None
        and policy.sparse_goal_dim > 0
    )
    has_teleop = (
        policy.teleop_encoder is not None
        and policy.teleop_goal_norm is not None
        and policy.teleop_goal_dim > 0
    )
    model = (
        _SuperMimicTrajectoryExportPolicy(policy, interface=interface).eval()
        if interface == "motion" and has_trajectory_feedback
        else _SuperMimicExportPolicy(policy, interface=interface).eval()
    )
    example_history = torch.zeros(1, history_length, robot_spec.observation_dim)
    example_goal = torch.zeros(1, goal_dim)

    jit_path = export_dir / jit_filename
    with torch.inference_mode():
        tracking_error = (
            torch.zeros(1, policy.trajectory_error_dim)
            if interface == "motion" and has_trajectory_feedback
            else None
        )
        trace_inputs = {
            "forward": (
                (example_history, example_goal, tracking_error)
                if tracking_error is not None
                else (example_history, example_goal)
            )
        }
        preserved_methods: list[str] = []
        if interface == "motion" and has_sparse:
            if has_trajectory_feedback:
                trace_inputs["forward_sparse_with_tracking_error"] = (
                    example_history,
                    torch.zeros(1, policy.sparse_goal_dim),
                    torch.zeros(1, policy.trajectory_error_dim),
                )
                preserved_methods.append("forward_sparse_with_tracking_error")
            else:
                trace_inputs["forward_sparse"] = (
                    example_history,
                    torch.zeros(1, policy.sparse_goal_dim),
                )
                preserved_methods.append("forward_sparse")
        if interface == "motion" and has_teleop:
            trace_inputs["forward_teleop"] = (
                example_history,
                torch.zeros(1, policy.teleop_goal_dim),
            )
            preserved_methods.append("forward_teleop")
        if interface == "motion" and has_trajectory_feedback:
            trace_inputs["forward_with_tracking_error"] = (
                example_history,
                torch.zeros(1, policy.goal_dim),
                torch.zeros(1, policy.trajectory_error_dim),
            )
            preserved_methods.append("forward_with_tracking_error")
            trace_inputs["reconstruct_trajectory"] = (
                torch.zeros(1, policy.goal_dim),
            )
            preserved_methods.append("reconstruct_trajectory")
            trace_inputs["reconstruct_sparse_from_latent"] = (
                torch.zeros(1, policy.latent_dim),
            )
            preserved_methods.append("reconstruct_sparse_from_latent")
            trace_inputs["forward_latent_with_tracking_error"] = (
                example_history,
                torch.zeros(1, policy.latent_dim),
                torch.zeros(1, policy.trajectory_error_dim),
            )
            preserved_methods.append("forward_latent_with_tracking_error")
        traced = torch.jit.trace_module(model, trace_inputs, strict=True)
        traced.eval()
        traced = torch.jit.freeze(traced, preserved_attrs=preserved_methods)
        if tracking_error is None:
            traced_action = traced(example_history, example_goal)
            model_action = model(example_history, example_goal)
        else:
            traced_action = traced(example_history, example_goal, tracking_error)
            model_action = model(example_history, example_goal, tracking_error)
        torch.testing.assert_close(
            traced_action,
            model_action,
            rtol=1.0e-5,
            atol=1.0e-6,
        )
        if interface == "motion" and has_sparse:
            sparse_goal = torch.zeros(1, policy.sparse_goal_dim)
            if has_trajectory_feedback:
                torch.testing.assert_close(
                    traced.forward_sparse_with_tracking_error(
                        example_history, sparse_goal, tracking_error
                    ),
                    model.forward_sparse_with_tracking_error(
                        example_history, sparse_goal, tracking_error
                    ),
                    rtol=1.0e-5,
                    atol=1.0e-6,
                )
            else:
                torch.testing.assert_close(
                    traced.forward_sparse(example_history, sparse_goal),
                    model.forward_sparse(example_history, sparse_goal),
                    rtol=1.0e-5,
                    atol=1.0e-6,
                )
        if interface == "motion" and has_teleop:
            teleop_goal = torch.zeros(1, policy.teleop_goal_dim)
            torch.testing.assert_close(
                traced.forward_teleop(example_history, teleop_goal),
                model.forward_teleop(example_history, teleop_goal),
                rtol=1.0e-5,
                atol=1.0e-6,
            )
        if interface == "motion" and has_trajectory_feedback:
            torch.testing.assert_close(
                traced.forward_with_tracking_error(
                    example_history, example_goal, tracking_error
                ),
                model.forward_with_tracking_error(
                    example_history, example_goal, tracking_error
                ),
                rtol=1.0e-5,
                atol=1.0e-6,
            )
            torch.testing.assert_close(
                traced.reconstruct_trajectory(example_goal),
                model.reconstruct_trajectory(example_goal),
                rtol=1.0e-5,
                atol=1.0e-6,
            )
            latent = torch.zeros(1, policy.latent_dim)
            torch.testing.assert_close(
                traced.reconstruct_sparse_from_latent(latent),
                model.reconstruct_sparse_from_latent(latent),
                rtol=1.0e-5,
                atol=1.0e-6,
            )
            torch.testing.assert_close(
                traced.forward_latent_with_tracking_error(
                    example_history, latent, tracking_error
                ),
                model.forward_latent_with_tracking_error(
                    example_history, latent, tracking_error
                ),
                rtol=1.0e-5,
                atol=1.0e-6,
            )
        traced.save(str(jit_path))

    onnx_path = export_dir / onnx_filename
    unified_export = interface == "motion" and (has_sparse or has_teleop)
    if unified_export:
        onnx_model = (
            _SuperMimicTrajectoryUnifiedOnnxPolicy(model).eval()
            if has_trajectory_feedback
            else _SuperMimicUnifiedOnnxPolicy(model).eval()
        )
        onnx_inputs = (
            example_history,
            torch.zeros(1, policy.goal_dim),
            torch.zeros(1, 1, dtype=torch.int64),
            *(
                (torch.zeros(1, policy.trajectory_error_dim),)
                if has_trajectory_feedback
                else ()
            ),
        )
        input_names = ["observation_history", "goal", "interface_id"] + (
            ["tracking_error"] if has_trajectory_feedback else []
        )
        dynamic_axes = {
            "observation_history": {0: "batch"},
            "goal": {0: "batch"},
            "interface_id": {0: "batch"},
            **({"tracking_error": {0: "batch"}} if has_trajectory_feedback else {}),
            "action": {0: "batch"},
        }
    elif interface == "motion" and has_trajectory_feedback:
        onnx_model = _SuperMimicTrajectoryOnnxPolicy(model).eval()
        onnx_inputs = (
            example_history,
            example_goal,
            torch.zeros(1, policy.trajectory_error_dim),
        )
        input_names = ["observation_history", "goal", "tracking_error"]
        dynamic_axes = {
            "observation_history": {0: "batch"},
            "goal": {0: "batch"},
            "tracking_error": {0: "batch"},
            "action": {0: "batch"},
        }
    else:
        onnx_model = model
        onnx_inputs = (example_history, example_goal)
        input_names = ["observation_history", "goal"]
        dynamic_axes = {
            "observation_history": {0: "batch"},
            "goal": {0: "batch"},
            "action": {0: "batch"},
        }
    torch.onnx.export(
        onnx_model,
        onnx_inputs,
        str(onnx_path),
        input_names=input_names,
        output_names=["action"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )

    metadata = {
        "format_version": (
            4
            if has_trajectory_feedback
            else (3 if unified_export else (2 if interface in ("teleop", "sparse") else 1))
        ),
        "interface": "multi" if unified_export else interface,
        "default_interface": interface,
        "inputs": {
            "observation_history": ["batch", history_length, robot_spec.observation_dim],
            "goal": ["batch", policy.goal_dim if unified_export else goal_dim],
            **({"interface_id": ["batch", 1]} if unified_export else {}),
            **(
                {"tracking_error": ["batch", policy.trajectory_error_dim]}
                if has_trajectory_feedback
                else {}
            ),
        },
        "outputs": {"action": ["batch", robot_spec.num_joints]},
        "action_semantics": (
            "normalized_reference_plus_residual"
            if getattr(policy, "motion_reference_action_offset", -1) >= 0
            else "normalized_default_centered_target"
        ),
        "observation_layout": [
            f"joint_position_relative:{robot_spec.num_joints}",
            f"joint_velocity:{robot_spec.num_joints}",
            "base_angular_velocity:3",
            "projected_gravity:3",
            f"previous_action:{robot_spec.num_joints}",
            "relative_reference_root_orientation_6d:6",
            *(
                [
                    "latest_only_wrist_ankle_position_error_heading_local:4x3",
                    "latest_only_wrist_ankle_orientation_error_rotvec:4x3",
                    "latest_only_torso_as_head_orientation_error_rotvec:3",
                ]
                if robot_spec.observation_error_dim
                else []
            ),
        ],
        "goal_layout": (
            [
                "velocity_command_base:[vx,vy,wz]",
                f"future_joint_position:{goal_frames}x{robot_spec.num_joints}",
                f"future_joint_velocity_scaled_0.1:{goal_frames}x{robot_spec.num_joints}",
            ]
            if interface == "teleop"
            else [
                "pelvis_next_position_heading_local:3",
                "pelvis_next_orientation_heading_local_6d:6",
                "torso_as_head_next_orientation_heading_local_6d:6",
                "left_wrist_next_position_from_current_pelvis_heading_local:3",
                "left_wrist_next_orientation_heading_local_6d:6",
                "right_wrist_next_position_from_current_pelvis_heading_local:3",
                "right_wrist_next_orientation_heading_local_6d:6",
                "left_ankle_next_position_from_current_pelvis_heading_local:3",
                "left_ankle_next_orientation_heading_local_6d:6",
                "right_ankle_next_position_from_current_pelvis_heading_local:3",
                "right_ankle_next_orientation_heading_local_6d:6",
            ]
            if interface == "sparse"
            else [
                "per_frame_root_position_heading_local:3",
                "per_frame_root_orientation_heading_local_6d:6",
                "per_frame_root_linear_velocity_local:3",
                "per_frame_root_angular_velocity_local:3",
                f"per_frame_joint_position:{robot_spec.num_joints}",
                f"per_frame_joint_velocity_scaled_0.1:{robot_spec.num_joints}",
            ]
        ),
        "goal_frames": goal_frames,
        "robot_spec": robot_spec.to_dict(),
        "trajectory_feedback": has_trajectory_feedback,
    }
    if policy.contact_goal_dim:
        metadata["format_version"] = 6
        metadata["contact_conditioning"] = {
            "reference_goal_offset": 0,
            "reference_goal_dim": policy.reference_goal_dim,
            "contact_goal_offset": policy.reference_goal_dim,
            "contact_goal_dim": policy.contact_goal_dim,
            "reference_latent_dim": policy.latent_dim,
            "contact_latent_dim": policy.contact_latent_dim,
            "fusion": "concatenate_reference_contact_history",
            "event_selection": "per_foot_next_event_start_strictly_after_current_frame",
            "event_boundary": "same_clip_only_no_wrap_no_horizon_limit",
            "coordinate_frame": "current_reference_pelvis_heading",
            "foot_order": ["left_ankle_roll_link", "right_ankle_roll_link"],
            "layout": [
                "left_surface_contact_position_at_event_start:3", "left_time_to_contact_seconds:1",
                "right_surface_contact_position_at_event_start:3", "right_time_to_contact_seconds:1",
                "left_valid:1", "right_valid:1", "annotation_available:1",
            ],
            "time_to_contact": "(event_start_frame-current_frame)/motion_fps",
            "no_future_event": "zero_position_time_and_foot_validity",
            "missing_annotation": "zero_contact_latent",
        }
        metadata["goal_layout"].append("trailing_contact_block:see_contact_conditioning")
    if has_trajectory_feedback:
        metadata["trajectory_feedback_layout"] = [
            "per_future_frame_left_wrist_position_error_heading_local:3",
            "per_future_frame_left_wrist_orientation_relative_6d_zero_centered:6",
            "per_future_frame_right_wrist_position_error_heading_local:3",
            "per_future_frame_right_wrist_orientation_relative_6d_zero_centered:6",
            "per_future_frame_left_ankle_position_error_heading_local:3",
            "per_future_frame_left_ankle_orientation_relative_6d_zero_centered:6",
            "per_future_frame_right_ankle_position_error_heading_local:3",
            "per_future_frame_right_ankle_orientation_relative_6d_zero_centered:6",
        ]
        metadata["trajectory_feedback_frames"] = goal_frames
        metadata["trajectory_jit_method"] = "forward_with_tracking_error"
        metadata["trajectory_reconstruction_jit_method"] = "reconstruct_trajectory"
        metadata["latent_trajectory_reconstruction_jit_method"] = (
            "reconstruct_sparse_from_latent"
        )
        metadata["latent_control_jit_method"] = "forward_latent_with_tracking_error"
    if unified_export:
        metadata["interfaces"] = {
            "motion": {
                "id": 0,
                "jit_method": "forward",
                "goal_dim": policy.goal_dim,
            },
            **(
                {
                    "sparse": {
                        "id": 1,
                        "jit_method": (
                            "forward_sparse_with_tracking_error"
                            if has_trajectory_feedback
                            else "forward_sparse"
                        ),
                        "goal_dim": policy.sparse_goal_dim,
                        "goal_frames": goal_frames,
                        "goal_frame_dim": policy.sparse_goal_dim // goal_frames,
                    }
                }
                if has_sparse
                else {}
            ),
            **(
                {
                    "teleop": {
                        "id": 2,
                        "jit_method": "forward_teleop",
                        "goal_dim": policy.teleop_goal_dim,
                    }
                }
                if has_teleop
                else {}
            ),
        }
        metadata["onnx_goal_padding"] = (
            "Place the selected interface goal in the leading dimensions and zero-pad "
            f"to {policy.goal_dim} values. Select it with interface_id."
        )
    if interface == "motion":
        # Preserve the original deployment metadata key for existing consumers.
        metadata["goal_frame_layout"] = [
            "root_position_heading_local:3",
            "root_orientation_heading_local_6d:6",
            "root_linear_velocity_local:3",
            "root_angular_velocity_local:3",
            f"joint_position:{robot_spec.num_joints}",
            f"joint_velocity_scaled_0.1:{robot_spec.num_joints}",
        ]
    (export_dir / metadata_filename).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return jit_path, onnx_path
