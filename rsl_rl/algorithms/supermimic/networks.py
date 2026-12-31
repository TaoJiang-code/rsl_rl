"""World model, full-reference policy, and critic from SuperMimic Appendix A."""

from __future__ import annotations


import torch
import torch.nn as nn

from .mdp import SuperMimicRobotSpec, invariant_features
from .rotations import mat33_mul, mat33_vec, so3_exp, so3_log, yaw_mat

AMP_DTYPE: torch.dtype | None = None


def run_mlp(network: nn.Module, value: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None or not value.is_cuda:
        return network(value)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return network(value).float()


def mlp(input_dim: int, hidden: list[int], output_dim: int, activation=nn.ELU, layer_norm=False):
    layers: list[nn.Module] = []
    dim = input_dim
    for width in hidden:
        layers.append(nn.Linear(dim, width))
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        layers.append(activation())
        dim = width
    layers.append(nn.Linear(dim, output_dim))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, value: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        value = value.reshape(-1, value.shape[-1]).float()
        if mask is None:
            count = self.count.new_tensor(value.shape[0])
            mean, variance = value.mean(0), value.var(0, unbiased=False)
        else:
            weights = mask.reshape(-1).to(value.dtype)
            count = weights.sum()
            denominator = count.clamp_min(1.0)
            mean = (value * weights[:, None]).sum(0) / denominator
            variance = ((value - mean).square() * weights[:, None]).sum(0) / denominator
        accepted = torch.minimum(count, (self.max_count - self.count).clamp_min(0.0))
        total = self.count + accepted
        safe_total = total.clamp_min(1.0)
        delta = mean - self.mean
        next_mean = self.mean + delta * accepted / safe_total
        next_var = (
            self.var * self.count
            + variance * accepted
            + delta.square() * self.count * accepted / safe_total
        ) / safe_total
        update = (accepted > 0.0).to(self.mean.dtype)
        self.mean.copy_(torch.lerp(self.mean, next_mean, update))
        self.var.copy_(torch.lerp(self.var, next_var, update))
        self.count.copy_(total)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


class WorldModel(nn.Module):
    """Deterministic dynamics with optional semi-implicit position integration."""

    DRIFT_WEIGHT = 0.625

    def __init__(
        self,
        robot_spec: SuperMimicRobotSpec,
        structured: bool = False,
        control_dt: float = 0.02,
    ):
        super().__init__()
        self.num_joints = robot_spec.num_joints
        self.uses_action_history = robot_spec.uses_action_history
        self.auxiliary_control_dim = robot_spec.auxiliary_control_dim
        self.structured = structured
        self.control_dt = control_dt
        action_dim = self.num_joints * (2 if self.uses_action_history else 1)
        self.input_dim = (
            robot_spec.invariant_dim
            + action_dim
            + self.auxiliary_control_dim
            + robot_spec.context_dim
        )
        self.net = mlp(
            self.input_dim,
            [2048, 2048, 2048],
            robot_spec.state_increment_dim,
            nn.SiLU,
            True,
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.input_dim)
        self.out_norm = RunningNorm(robot_spec.state_increment_dim, eps=1e-4)
        self.increment_norm = RunningNorm(robot_spec.state_increment_dim, eps=1e-4)

    def inputs(
        self,
        state,
        action,
        normalized_context,
        previous_action=None,
        auxiliary_control=None,
    ):
        values = [invariant_features(state)]
        if self.uses_action_history:
            if previous_action is None:
                raise ValueError("Delayed-actuator world model requires previous_action.")
            values.append(previous_action)
        values.append(action)
        if self.auxiliary_control_dim:
            if auxiliary_control is None:
                raise ValueError("World model requires its auxiliary control input.")
            if auxiliary_control.shape[-1] != self.auxiliary_control_dim:
                raise ValueError(
                    "World-model auxiliary control dimension mismatch: "
                    f"{auxiliary_control.shape[-1]} != {self.auxiliary_control_dim}."
                )
            values.append(auxiliary_control)
        values.append(normalized_context)
        return torch.cat(values, -1)

    @staticmethod
    def increments(state, next_state):
        p, rotation, v, w, q, qd = state
        p1, rotation1, v1, w1, q1, qd1 = next_state
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                mat33_vec(heading.transpose(-1, -2), p1 - p),
                so3_log(mat33_mul(rotation_t, rotation1)),
                mat33_vec(rotation_t, v1 - v),
                mat33_vec(rotation_t, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def _drift(self, state, next_v, next_w, next_qd):
        _, rotation, v, w, _, qd = state
        heading = yaw_mat(rotation)
        old_weight = self.control_dt * (1.0 - self.DRIFT_WEIGHT)
        new_weight = self.control_dt * self.DRIFT_WEIGHT
        position_drift = mat33_vec(
            heading.transpose(-1, -2), old_weight * v + new_weight * next_v
        )
        orientation_drift = mat33_vec(
            rotation.transpose(-1, -2), old_weight * w + new_weight * next_w
        )
        joint_drift = old_weight * qd + new_weight * next_qd
        return position_drift, orientation_drift, joint_drift

    def targets(self, state, next_state):
        increments = self.increments(state, next_state)
        if not self.structured:
            return increments
        dp, dtheta, dv, dw, dq, dqd = increments.split(
            (3, 3, 3, 3, self.num_joints, self.num_joints), -1
        )
        drift_p, drift_theta, drift_q = self._drift(
            state, next_state[2], next_state[3], next_state[5]
        )
        return torch.cat(
            (dp - drift_p, dtheta - drift_theta, dv, dw, dq - drift_q, dqd), -1
        )

    def step(
        self,
        state,
        action,
        normalized_context,
        previous_action=None,
        auxiliary_control=None,
    ):
        p, rotation, v, w, q, qd = state
        output = run_mlp(
            self.net,
            self.in_norm(
                self.inputs(
                    state,
                    action,
                    normalized_context,
                    previous_action,
                    auxiliary_control,
                )
            ),
        )
        delta = output * self.out_norm.std() + self.out_norm.mean
        return self.integrate(state, delta)

    def integrate(self, state, delta):
        p, rotation, v, w, q, qd = state
        dp, dtheta, dv, dw, dq, dqd = delta.split(
            (3, 3, 3, 3, self.num_joints, self.num_joints), -1
        )
        heading = yaw_mat(rotation)
        next_v = v + mat33_vec(rotation, dv)
        next_w = w + mat33_vec(rotation, dw)
        next_qd = qd + dqd
        if self.structured:
            drift_p, drift_theta, drift_q = self._drift(state, next_v, next_w, next_qd)
            dp = dp + drift_p
            dtheta = dtheta + drift_theta
            dq = dq + drift_q
        return (
            p + mat33_vec(heading, dp),
            mat33_mul(rotation, so3_exp(dtheta)),
            next_v,
            next_w,
            q + dq,
            next_qd,
        )

    @staticmethod
    def state_error(predicted, target):
        p, rotation, v, w, q, qd = target
        ph, rh, vh, wh, qh, qdh = predicted
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                mat33_vec(heading.transpose(-1, -2), ph - p),
                so3_log(mat33_mul(rotation_t, rh)),
                mat33_vec(rotation_t, vh - v),
                mat33_vec(rotation_t, wh - w),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class WrenchController(nn.Module):
    """Predict normalized body-local 6D wrenches from state, action, and reference."""

    def __init__(
        self,
        robot_spec: SuperMimicRobotSpec,
        goal_dim: int,
        hidden_dims: tuple[int, ...] = (1024, 512, 256),
    ):
        super().__init__()
        if robot_spec.auxiliary_control_dim <= 0:
            raise ValueError("WrenchController requires a positive auxiliary control dimension.")
        self.input_dim = robot_spec.invariant_dim + robot_spec.num_joints + goal_dim
        self.output_dim = robot_spec.auxiliary_control_dim
        self.in_norm = RunningNorm(self.input_dim)
        self.net = mlp(self.input_dim, list(hidden_dims), self.output_dim, nn.SiLU, True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def inputs(self, state, action: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return torch.cat((invariant_features(state), action, goal), -1)

    def forward(self, state, action: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        value = run_mlp(self.net, self.in_norm(self.inputs(state, action, goal)))
        return torch.tanh(value)


class Policy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        action_dim: int,
        history_length: int = 10,
        latent_dim: int = 32,
        teleop_goal_dim: int | None = None,
        sparse_goal_dim: int | None = None,
        reference_action_skip: tuple[int, torch.Tensor, torch.Tensor] | None = None,
        observation_error_dim: int = 0,
        trajectory_target_dim: int = 0,
        trajectory_error_dim: int = 0,
        trajectory_head_hidden_dims: tuple[int, ...] = (256, 256),
        contact_goal_dim: int = 0,
        contact_latent_dim: int = 32,
        contact_encoder_hidden_dims: tuple[int, ...] = (256, 128),
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.history_length = history_length
        self.latent_dim = latent_dim
        self.contact_goal_dim = int(contact_goal_dim)
        self.contact_latent_dim = int(contact_latent_dim) if self.contact_goal_dim else 0
        self.reference_goal_dim = goal_dim - self.contact_goal_dim
        if self.contact_goal_dim < 0 or self.reference_goal_dim <= 0 or latent_dim <= 0:
            raise ValueError("Invalid motion/contact encoder dimensions")
        if self.contact_goal_dim and (self.contact_goal_dim < 2 or self.contact_latent_dim <= 0):
            raise ValueError("Contact encoder needs features, an availability flag and a positive latent dimension")
        if self.contact_goal_dim and (teleop_goal_dim or sparse_goal_dim or trajectory_target_dim):
            raise ValueError("Contact encoding currently supports the full-reference terrain policy only")
        self.teleop_goal_dim = teleop_goal_dim
        self.sparse_goal_dim = sparse_goal_dim
        self.observation_error_dim = int(observation_error_dim)
        self.trajectory_target_dim = int(trajectory_target_dim)
        self.trajectory_error_dim = int(trajectory_error_dim)
        if not 0 <= self.observation_error_dim < obs_dim:
            raise ValueError("Policy observation_error_dim must be in [0, obs_dim).")
        if (self.trajectory_target_dim == 0) != (self.trajectory_error_dim == 0):
            raise ValueError(
                "Trajectory targets and explicit tracking errors must be enabled together."
            )
        self.motion_reference_action_offset = -1
        if reference_action_skip is not None:
            offset, default_joint_position, action_scale = reference_action_skip
            default_joint_position = torch.as_tensor(
                default_joint_position, dtype=torch.float32
            ).flatten()
            action_scale = torch.as_tensor(action_scale, dtype=torch.float32).flatten()
            if (
                default_joint_position.numel() != action_dim
                or action_scale.numel() != action_dim
            ):
                raise ValueError(
                    "Reference-action skip default pose and scale must match the action dimension."
                )
            if torch.any(action_scale == 0.0):
                raise ValueError("Reference-action skip requires non-zero action scales.")
            self.motion_reference_action_offset = int(offset)
            self.register_buffer(
                "reference_default_joint_position", default_joint_position.clone()
            )
            self.register_buffer("reference_action_scale", action_scale.clone())
        self.encoder = mlp(self.reference_goal_dim, [2048, 1024, 512, 256], latent_dim)
        self.contact_encoder = (
            mlp(self.contact_goal_dim, list(contact_encoder_hidden_dims), self.contact_latent_dim)
            if self.contact_goal_dim else None
        )
        self.contact_goal_norm = RunningNorm(self.contact_goal_dim) if self.contact_goal_dim else None
        self.teleop_encoder = (
            None
            if teleop_goal_dim is None
            else mlp(teleop_goal_dim, [2048, 1024, 512, 256], latent_dim)
        )
        self.sparse_encoder = (
            None
            if sparse_goal_dim is None
            else mlp(sparse_goal_dim, [2048, 1024, 512, 256], latent_dim)
        )
        self.trajectory_head = (
            None
            if self.trajectory_target_dim == 0
            else mlp(
                latent_dim,
                list(trajectory_head_hidden_dims),
                self.trajectory_target_dim,
            )
        )
        decoder_observation_dim = (
            (obs_dim - self.observation_error_dim) * history_length
            + self.observation_error_dim
        )
        self.decoder = mlp(
            latent_dim + self.contact_latent_dim + decoder_observation_dim + self.trajectory_error_dim,
            [2048, 1024, 512, 256],
            action_dim,
        )
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.01)
            self.decoder[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(self.reference_goal_dim)
        self.teleop_goal_norm = (
            None if teleop_goal_dim is None else RunningNorm(teleop_goal_dim)
        )
        self.sparse_goal_norm = (
            None if sparse_goal_dim is None else RunningNorm(sparse_goal_dim)
        )
        self.trajectory_error_norm = (
            None
            if self.trajectory_error_dim == 0
            else RunningNorm(self.trajectory_error_dim)
        )

    def _decode(
        self,
        observation_history: torch.Tensor,
        latent: torch.Tensor,
        tracking_error: torch.Tensor | None = None,
        contact_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        observation = self.obs_norm(observation_history)
        if self.observation_error_dim:
            error = observation[..., -1, -self.observation_error_dim :]
            observation = torch.cat(
                (
                    observation[..., : -self.observation_error_dim].flatten(-2),
                    error,
                ),
                dim=-1,
            )
        else:
            observation = observation.flatten(-2)
        values = [latent]
        if self.contact_goal_dim:
            if contact_latent is None:
                raise ValueError("Contact-conditioned decoder requires a contact latent")
            values.append(contact_latent)
        values.append(observation)
        if self.trajectory_error_dim:
            if tracking_error is None:
                raise ValueError(
                    "Trajectory-feedback policy requires an explicit tracking error."
                )
            if tracking_error.shape[-1] != self.trajectory_error_dim:
                raise ValueError(
                    f"Tracking error has {tracking_error.shape[-1]} values, expected "
                    f"{self.trajectory_error_dim}."
                )
            values.append(self.trajectory_error_norm(tracking_error))
        return run_mlp(self.decoder, torch.cat(values, -1))

    def _apply_reference_action_skip(
        self,
        residual: torch.Tensor,
        goal: torch.Tensor,
        offset: int,
    ) -> torch.Tensor:
        if offset < 0:
            return residual
        reference_joint_position = goal[..., offset : offset + self.action_dim]
        return residual + (
            reference_joint_position - self.reference_default_joint_position
        ) / self.reference_action_scale

    def encode_motion(self, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(run_mlp(self.encoder, self.goal_norm(goal[..., :self.reference_goal_dim])))

    def encode_contact(self, contact_goal: torch.Tensor) -> torch.Tensor:
        if self.contact_encoder is None or self.contact_goal_norm is None:
            raise RuntimeError("This policy has no contact encoder")
        # Missing annotation contributes exactly zero, despite normalizer/MLP biases.
        available = (contact_goal[..., -1:] > 0.5).to(contact_goal.dtype)
        latent = torch.tanh(run_mlp(self.contact_encoder, self.contact_goal_norm(contact_goal)))
        return latent * available

    def encode_teleop(self, teleop_goal: torch.Tensor) -> torch.Tensor:
        if self.teleop_encoder is None or self.teleop_goal_norm is None:
            raise RuntimeError("This SuperMimic policy has no teleop encoder.")
        return torch.tanh(
            run_mlp(self.teleop_encoder, self.teleop_goal_norm(teleop_goal))
        )

    def encode_sparse(self, sparse_goal: torch.Tensor) -> torch.Tensor:
        if self.sparse_encoder is None or self.sparse_goal_norm is None:
            raise RuntimeError("This SuperMimic policy has no sparse-reference encoder.")
        return torch.tanh(
            run_mlp(self.sparse_encoder, self.sparse_goal_norm(sparse_goal))
        )

    def reconstruct_trajectory(self, latent: torch.Tensor) -> torch.Tensor:
        if self.trajectory_head is None:
            raise RuntimeError("This SuperMimic policy has no trajectory head.")
        return run_mlp(self.trajectory_head, latent)

    def decode(
        self,
        observation_history: torch.Tensor,
        latent: torch.Tensor,
        tracking_error: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._decode(observation_history, latent, tracking_error)

    def forward_with_tracking_error(
        self,
        observation_history: torch.Tensor,
        goal: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        residual = self._decode(
            observation_history,
            self.encode_motion(goal),
            tracking_error,
        )
        return self._apply_reference_action_skip(
            residual, goal, self.motion_reference_action_offset
        )

    def forward_latent_with_tracking_error(
        self,
        observation_history: torch.Tensor,
        latent: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        """Decode a system-provided motion latent with explicit geometric feedback."""
        return self._decode(observation_history, latent, tracking_error)

    def forward_sparse_with_tracking_error(
        self,
        observation_history: torch.Tensor,
        sparse_goal: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        """Use the sparse encoder directly; the trajectory head is not re-encoded."""
        if self.motion_reference_action_offset >= 0:
            raise RuntimeError(
                "Sparse-reference inference is incompatible with reference-action skip "
                "because the sparse goal has no joint-position reference."
            )
        return self._decode(
            observation_history,
            self.encode_sparse(sparse_goal),
            tracking_error,
        )

    def forward(self, observation_history: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if self.trajectory_error_dim:
            raise RuntimeError(
                "Trajectory-feedback policy requires forward_with_tracking_error()."
            )
        contact_latent = (
            self.encode_contact(goal[..., self.reference_goal_dim:])
            if self.contact_goal_dim else None
        )
        residual = self._decode(observation_history, self.encode_motion(goal), contact_latent=contact_latent)
        return self._apply_reference_action_skip(
            residual, goal, self.motion_reference_action_offset
        )

    def forward_teleop(
        self,
        observation_history: torch.Tensor,
        teleop_goal: torch.Tensor,
    ) -> torch.Tensor:
        return self._decode(observation_history, self.encode_teleop(teleop_goal))

    def forward_sparse(
        self,
        observation_history: torch.Tensor,
        sparse_goal: torch.Tensor,
    ) -> torch.Tensor:
        if self.motion_reference_action_offset >= 0:
            raise RuntimeError(
                "Sparse-reference inference is incompatible with reference-action skip "
                "because the sparse goal has no joint-position reference."
            )
        return self._decode(observation_history, self.encode_sparse(sparse_goal))

    def forward_mixed(
        self,
        observation_history: torch.Tensor,
        motion_goal: torch.Tensor,
        teleop_goal: torch.Tensor,
        teleop_task: torch.Tensor,
    ) -> torch.Tensor:
        motion_latent = self.encode_motion(motion_goal)
        teleop_latent = self.encode_teleop(teleop_goal)
        latent = torch.where(teleop_task.bool().unsqueeze(-1), teleop_latent, motion_latent)
        residual = self._decode(observation_history, latent)
        motion_action = self._apply_reference_action_skip(
            residual, motion_goal, self.motion_reference_action_offset
        )
        return torch.where(
            teleop_task.bool().unsqueeze(-1), residual, motion_action
        )


class Critic(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = mlp(input_dim, [256, 128], 1)
        self.norm = RunningNorm(input_dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(value)).squeeze(-1)
