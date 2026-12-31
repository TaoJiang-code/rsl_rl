from pathlib import Path
from types import SimpleNamespace

import torch

from rsl_rl.algorithms.supermimic.algorithm import SuperMimicAlgorithm
from rsl_rl.algorithms.supermimic.buffer import ReplayBuffer
from rsl_rl.algorithms.supermimic.exporter import _SuperMimicExportPolicy
from rsl_rl.algorithms.supermimic.kinematics import UrdfKinematics
from rsl_rl.algorithms.supermimic.mdp import (
    G1_ROBOT_SPEC,
    RewardConfig,
    SuperMimicMDP,
    SuperMimicRobotSpec,
    flatten_state,
    unflatten_state,
)
from rsl_rl.algorithms.supermimic.networks import (
    Policy,
    RunningNorm,
    WorldModel,
    WrenchController,
)
from rsl_rl.algorithms.supermimic.rotations import (
    mat33_mul,
    mat33_vec,
    quat_to_mat,
    so3_exp,
    so3_log,
)


JOINT_NAMES = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint",
    "right_wrist_roll_joint", "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]
TRACKED_BODIES = [
    "base", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]


def add_tracking_transition(replay, transition):
    batch = replay.num_envs
    metadata = {
        "reference_yaw_rotation": torch.eye(3).expand(batch, -1, -1).clone(),
        "reference_translation": torch.zeros(batch, 3),
    }
    replay.add({**metadata, **transition})


def test_contact_encoders_use_separate_32d_latents_and_receive_gradients():
    spec = SuperMimicRobotSpec(29, 14, contact_goal_dim=11)
    assert spec.goal_dim(10) == 741
    assert SuperMimicRobotSpec.from_dict(spec.to_dict()) == spec
    assert G1_ROBOT_SPEC.goal_dim(10) == 730
    policy = Policy(99, 741, 29, contact_goal_dim=11)
    history = torch.randn(3, 10, 99)
    goal = torch.randn(3, 741)
    goal[:, -1] = 1
    assert policy.encode_motion(goal).shape == (3, 32)
    assert policy.encode_contact(goal[:, 730:]).shape == (3, 32)
    assert policy.decoder[0].in_features == 990 + 32 + 32
    changed = goal.clone()
    changed[:, 730:] = 0
    torch.testing.assert_close(policy.encode_motion(goal), policy.encode_motion(changed))
    action = policy(history, goal)
    assert action.shape == (3, 29)
    action.square().mean().backward()
    for encoder in (policy.encoder, policy.contact_encoder):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())


def test_contact_missing_annotations_are_masked_and_trace_stays_dynamic():
    policy = Policy(99, 741, 29, contact_goal_dim=11).eval()
    with torch.no_grad():
        policy.contact_encoder[-1].bias.fill_(0.3)
    contacts = torch.zeros(2, 11)
    contacts[1, -1] = 1
    latent = policy.encode_contact(contacts)
    assert torch.count_nonzero(latent[0]) == 0
    assert torch.count_nonzero(latent[1]) > 0
    policy.contact_goal_norm.update(contacts, contacts[:, -1] > 0.5)
    assert policy.contact_goal_norm.mean[-1] > 0.99
    model = _SuperMimicExportPolicy(policy).eval()
    with torch.inference_mode():
        traced = torch.jit.trace(model, (torch.zeros(1, 10, 99), torch.zeros(1, 741)))
        history = torch.randn(2, 10, 99)
        goal = torch.randn(2, 741)
        goal[:, -1] = torch.tensor([0., 1.])
        torch.testing.assert_close(traced(history, goal), model(history, goal))


def test_contact_annotation_loading_and_next_event_countdown():
    # Extract the data-only methods to test them without launching Isaac Sim.
    import ast
    import math
    import numpy as np

    commands = Path(__file__).resolve().parents[3] / (
        "source/GlushLab/GlushLab/tasks/manager_based/supermimic/mdp/commands.py"
    )
    tree = ast.parse(commands.read_text(encoding="utf-8"))
    command = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "SuperMimicMotionCommand")
    methods = []
    for node in command.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_load_contact_features", "_next_contact_features", "contact_goal",
        ):
            node.decorator_list = []
            methods.append(node)
    namespace = {
        "np": np, "torch": torch, "Path": Path, "math": math,
        "quat_to_matrix": quat_to_mat,
        # Test rotations are pure yaw, so extracting heading is the identity.
        "yaw_matrix": lambda matrix: matrix,
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(commands), "exec"), namespace)

    class Payload(dict):
        @property
        def files(self):
            return list(self)

    load = namespace["_load_contact_features"]
    assert load(Payload(), Path("missing.npz"), 3) is None
    length = 40
    mask = np.zeros((length, 2, 2), dtype=bool)
    events = np.full(mask.shape, -1, dtype=np.int32)
    points = np.full(mask.shape + (3,), np.nan, dtype=np.float32)
    for start, stop, foot, event, point in (
        (0, 5, 1, 0, [2, 3, 1]),
        (20, 25, 1, 1, [2, 4, 1]),
        (30, 35, 1, 2, [2, 5, 1]),
        (12, 18, 0, 3, [3, 3, 1]),
    ):
        mask[start:stop, foot, 1] = True
        events[start:stop, foot, 1] = event
        points[start:stop, foot, 1] = point
    # A gap inside event 1 must not become a new event; moving points use onset pose.
    mask[21, 1, 1] = False
    points[22:25, 1, 1] = [9, 9, 9]
    payload = Payload(
        contact_body_names=np.array(["right_ankle_roll_link", "left_ankle_roll_link"]),
        contact_mask=mask, contact_event_id=events, contact_points_object_w=points,
    )
    raw = load(payload, Path("contacts.npz"), length)
    features = namespace["_next_contact_features"](raw, 50.)
    np.testing.assert_allclose(features[0, 0], [2, 4, 1, .4, 1])
    np.testing.assert_allclose(features[1, 0], [2, 4, 1, .38, 1])
    np.testing.assert_allclose(features[0, 1], [3, 3, 1, .24, 1])
    np.testing.assert_allclose(features[20, 0], [2, 5, 1, .2, 1])
    np.testing.assert_allclose(features[21, 0], [2, 5, 1, .18, 1])
    assert not features[12:, 1].any()
    assert not features[30:].any()
    trimmed = namespace["_next_contact_features"](raw[:20], 50.)
    assert not trimmed[:, 0].any()
    payload["contact_mask"] = np.zeros_like(mask)
    empty = load(payload, Path("known_empty.npz"), length)
    assert not namespace["_next_contact_features"](empty, 50.).any()
    payload.pop("contact_event_id")
    try:
        load(payload, Path("broken.npz"), length)
    except ValueError as error:
        assert "incomplete contact annotations" in str(error)
    else:
        raise AssertionError("Partial annotations must not silently become missing annotations")

    motion = SimpleNamespace(
        contact_frame_ids=torch.cat((torch.arange(1, length + 1), torch.tensor([0]))),
        contact_features=torch.cat((torch.zeros(1, 2, 5), torch.from_numpy(features))),
    )
    rotation = torch.tensor([2.0 ** -0.5, 0, 0, 2.0 ** -0.5])
    def gather(key, ids):
        if key == "body_pos_w":
            return torch.tensor([2., 3., 1.]).expand(len(ids), 1, 3)
        return rotation.expand(len(ids), 1, 4)
    motion.gather_command_motion = gather
    goal = namespace["contact_goal"](motion, torch.tensor([0, 39, 40]), 10)
    assert goal.shape == (3, 11)
    torch.testing.assert_close(goal[0], torch.tensor([1., 0., 0., .4, 0., -1., 0., .24, 1., 1., 1.]), atol=1e-6, rtol=1e-6)
    # Annotated clip end != missing annotations. No wrapping to another clip.
    assert goal[1, -1] == 1 and torch.count_nonzero(goal[1, :-1]) == 0
    assert torch.count_nonzero(goal[2]) == 0
    torch.testing.assert_close(goal, namespace["contact_goal"](motion, torch.tensor([0, 39, 40]), 1))


def test_state_and_rotation_round_trip():
    rotation_vector = torch.randn(32, 3) * 0.3
    rotation = so3_exp(rotation_vector)
    recovered = so3_log(rotation)
    torch.testing.assert_close(recovered, rotation_vector, atol=1e-5, rtol=1e-5)
    state = (
        torch.randn(32, 3), rotation, torch.randn(32, 3), torch.randn(32, 3),
        torch.randn(32, 29), torch.randn(32, 29),
    )
    rebuilt = unflatten_state(flatten_state(state))
    for actual, expected in zip(rebuilt, state):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_sparse_reference_encoder_uses_shared_decoder_and_receives_gradients():
    spec = SuperMimicRobotSpec(29, 14, sparse_goal_dim=510)
    assert SuperMimicRobotSpec.from_dict(spec.to_dict()) == spec
    policy = Policy(
        obs_dim=99,
        goal_dim=730,
        action_dim=29,
        history_length=10,
        sparse_goal_dim=510,
    )
    history = torch.randn(4, 10, 99)
    dense_goal = torch.randn(4, 730)
    sparse_goal = torch.randn(4, 510)
    policy.obs_norm.update(history)
    policy.goal_norm.update(dense_goal)
    policy.sparse_goal_norm.update(sparse_goal)

    with torch.no_grad():
        target_latent = policy.encode_motion(dense_goal)
    sparse_latent = policy.encode_sparse(sparse_goal)
    sparse_action = policy.forward_sparse(history, sparse_goal)
    loss = (sparse_latent - target_latent).square().mean() + sparse_action.square().mean()
    loss.backward()

    assert sparse_latent.shape == (4, 32)
    assert sparse_action.shape == (4, 29)
    assert any(parameter.grad is not None for parameter in policy.sparse_encoder.parameters())


def test_learned_wrench_extends_world_model_and_keeps_bptt_gradient():
    spec = SuperMimicRobotSpec(
        num_joints=2,
        num_tracked_bodies=1,
        context_dim_override=3,
        auxiliary_control_dim=36,
    )
    assert SuperMimicRobotSpec.from_dict(spec.to_dict()) == spec
    goal_dim = spec.goal_dim(10)
    controller = WrenchController(spec, goal_dim, hidden_dims=(32, 16, 8))
    model = WorldModel(spec, structured=True)
    with torch.no_grad():
        model.net[-1].weight.normal_(0.0, 1.0e-3)
    model.requires_grad_(False)

    batch = 2
    state = (
        torch.zeros(batch, 3),
        torch.eye(3).expand(batch, -1, -1).clone(),
        torch.zeros(batch, 3),
        torch.zeros(batch, 3),
        torch.zeros(batch, 2),
        torch.zeros(batch, 2),
    )
    action = torch.zeros(batch, 2)
    goal = torch.randn(batch, goal_dim)
    wrench = controller(state, action, goal)
    next_state = model.step(
        state,
        action,
        torch.zeros(batch, 3),
        auxiliary_control=wrench,
    )
    sum(value.square().mean() for value in next_state).backward()

    assert wrench.shape == (batch, 36)
    assert model.input_dim == spec.invariant_dim + spec.num_joints + 36 + 3
    assert any(parameter.grad is not None for parameter in controller.parameters())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_export_policy_keeps_dense_and_sparse_interfaces_in_one_module():
    policy = Policy(
        obs_dim=99,
        goal_dim=730,
        action_dim=29,
        history_length=10,
        sparse_goal_dim=510,
    )
    history = torch.randn(4, 10, 99)
    dense_goal = torch.randn(4, 730)
    sparse_goal = torch.randn(4, 510)
    policy.obs_norm.update(history)
    policy.goal_norm.update(dense_goal)
    policy.sparse_goal_norm.update(sparse_goal)
    policy.eval()
    model = _SuperMimicExportPolicy(policy).eval()

    with torch.inference_mode():
        dense_action = policy(history, dense_goal)
        sparse_action = policy.forward_sparse(history, sparse_goal)
        torch.testing.assert_close(model(history, dense_goal), dense_action)
        torch.testing.assert_close(model.forward_sparse(history, sparse_goal), sparse_action)

        traced = torch.jit.trace_module(
            model,
            {
                "forward": (history[:1], dense_goal[:1]),
                "forward_sparse": (history[:1], sparse_goal[:1]),
            },
            strict=True,
        )
        traced = torch.jit.freeze(
            traced.eval(),
            preserved_attrs=["forward_sparse"],
        )
        torch.testing.assert_close(traced(history, dense_goal), dense_action)
        torch.testing.assert_close(
            traced.forward_sparse(history, sparse_goal),
            sparse_action,
        )


def test_fused_small_matrix_ops_match_torch_matmul_and_gradients():
    matrix_a = torch.randn(4, 1, 3, 3, requires_grad=True)
    matrix_b = torch.randn(1, 5, 3, 3, requires_grad=True)
    vector = torch.randn(4, 5, 3, requires_grad=True)

    product = mat33_mul(matrix_a, matrix_b)
    transformed = mat33_vec(product, vector)
    expected_product = matrix_a @ matrix_b
    expected_transformed = (expected_product @ vector.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(product, expected_product)
    torch.testing.assert_close(transformed, expected_transformed)

    actual_gradients = torch.autograd.grad(transformed.square().sum(), (matrix_a, matrix_b, vector))
    expected_gradients = torch.autograd.grad(
        expected_transformed.square().sum(), (matrix_a, matrix_b, vector)
    )
    for actual, expected in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_running_norm_masked_update_ignores_inactive_rows_without_sync_branch():
    normalizer = RunningNorm(3)
    values = torch.randn(8, 3)
    mask = torch.tensor([True, False, True, False, True, False, False, True])
    selected = values[mask]

    normalizer.update(values, mask)
    torch.testing.assert_close(normalizer.mean, selected.mean(0))
    torch.testing.assert_close(normalizer.var, selected.var(0, unbiased=False))
    mean, variance, count = (
        normalizer.mean.clone(),
        normalizer.var.clone(),
        normalizer.count.clone(),
    )
    normalizer.update(values, torch.zeros_like(mask))
    torch.testing.assert_close(normalizer.mean, mean)
    torch.testing.assert_close(normalizer.var, variance)
    torch.testing.assert_close(normalizer.count, count)


def test_replay_window_masks_episode_boundaries():
    replay = ReplayBuffer(time_steps=8, num_envs=2, device="cpu", robot_spec=G1_ROBOT_SPEC)
    for step in range(6):
        add_tracking_transition(
            replay,
            {
                "s": torch.zeros(2, 71),
                "s1": torch.zeros(2, 71),
                "a": torch.zeros(2, 29),
                "a_prev": torch.zeros(2, 29),
                "xi": torch.zeros(2, 33),
                "r": torch.zeros(2),
                "f": torch.full((2,), step),
                "ep_step": torch.full((2,), step, dtype=torch.int32),
                "done": torch.tensor([step == 2, False]),
            },
        )
    sample = replay.sample_windows(64, 4)
    assert sample["s"].shape == (64, 4, 71)
    assert sample["a_prev"].shape == (64, 4, 29)
    assert sample["mask"].shape == (64, 4)
    assert torch.all((sample["mask"] == 0) | (sample["mask"] == 1))


def test_replay_samples_only_full_horizon_starts():
    replay = ReplayBuffer(time_steps=4, num_envs=2, device="cpu", robot_spec=G1_ROBOT_SPEC)
    frames = (0, 3, 4, 7)
    for step, frame in enumerate(frames):
        add_tracking_transition(
            replay,
            {
                "s": torch.zeros(2, 71),
                "s1": torch.zeros(2, 71),
                "a": torch.zeros(2, 29),
                "a_prev": torch.zeros(2, 29),
                "xi": torch.zeros(2, 33),
                "r": torch.zeros(2),
                "f": torch.full((2,), frame),
                "ep_step": torch.full((2,), step, dtype=torch.int32),
                "done": torch.zeros(2, dtype=torch.bool),
            },
        )
    frame_clip_ids = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    clip_ends = torch.tensor([4, 9])
    start, history, valid_ratio = replay.sample_valid_starts(
        64, 2, frame_clip_ids, clip_ends, horizon=2
    )
    assert torch.all((start["f"] == 0) | (start["f"] == 7))
    assert history["f"].shape == (64, 2)
    assert valid_ratio == 0.5


def test_q1_robot_spec_dimensions():
    spec = SuperMimicRobotSpec(num_joints=22, num_tracked_bodies=12)
    assert spec.state_dim == 57
    assert spec.observation_dim == 78
    assert spec.context_dim == 26
    assert spec.goal_step_dim == 59
    assert spec.goal_joint_position_offset == 15
    assert spec.state_increment_dim == 56
    assert spec.critic_extra_dim == 93
    assert spec.goal_dim(10) == 590
    assert spec.teleop_goal_dim(10) == 443
    state = (
        torch.randn(4, 3),
        torch.eye(3).expand(4, -1, -1),
        torch.randn(4, 3),
        torch.randn(4, 3),
        torch.randn(4, 22),
        torch.randn(4, 22),
    )
    rebuilt = unflatten_state(flatten_state(state))
    for actual, expected in zip(rebuilt, state):
        torch.testing.assert_close(actual, expected)


def test_keypoint_error_spec_and_policy_use_only_latest_error():
    spec = SuperMimicRobotSpec(
        num_joints=2,
        num_tracked_bodies=5,
        observation_error_dim=27,
    )
    assert spec.observation_dim == 45
    assert SuperMimicRobotSpec.from_dict(spec.to_dict()) == spec

    policy = Policy(
        obs_dim=spec.observation_dim,
        goal_dim=8,
        action_dim=2,
        history_length=3,
        observation_error_dim=spec.observation_error_dim,
    ).eval()
    expected_decoder_input = 32 + (spec.observation_dim - 27) * 3 + 27
    assert policy.decoder[0].in_features == expected_decoder_input

    history = torch.randn(4, 3, spec.observation_dim)
    changed_old_errors = history.clone()
    changed_old_errors[:, :-1, -27:] += 100.0
    latent = torch.randn(4, 32)
    torch.testing.assert_close(
        policy.decode(history, latent),
        policy.decode(changed_old_errors, latent),
    )


def test_keypoint_error_layout_matches_wrist_ankle_and_torso_orientation():
    tracked = ("base", "torso", "left_wrist", "right_wrist", "left_ankle", "right_ankle")
    keypoints = tracked[1:]
    reference_positions = torch.tensor(
        [[
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.3, 0.8],
            [0.2, -0.3, 0.8],
            [0.0, 0.1, 0.0],
            [0.0, -0.1, 0.0],
        ]]
    )
    reference_rotations = torch.eye(3).expand(1, len(tracked), -1, -1).clone()
    robot_positions = reference_positions.clone()
    robot_positions[:, 2, 0] += 0.1
    robot_rotations = reference_rotations.clone()
    robot_rotations[:, 1] = so3_exp(torch.tensor([[0.0, 0.0, 0.2]]))

    class FakeKinematics:
        def forward(self, *_):
            zeros = torch.zeros_like(robot_positions)
            return robot_positions, robot_rotations, zeros, zeros

    class FakeMotion:
        cfg = SimpleNamespace(tracked_body_names=tracked)
        body_pos_w = reference_positions
        body_quat_w = torch.zeros(1, len(tracked), 4)
        body_quat_w[..., 0] = 1.0

        def gather_command_motion(self, key, frame):
            return getattr(self, key)[frame]

    spec = SuperMimicRobotSpec(1, len(tracked), observation_error_dim=27)
    mdp = SuperMimicMDP(
        FakeKinematics(),
        FakeMotion(),
        default_joint_position=torch.zeros(1),
        soft_limits=torch.tensor([[-1.0, 1.0]]),
        robot_spec=spec,
        keypoint_error_body_names=keypoints,
    )
    state = (
        torch.zeros(1, 3),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
    )
    observation = mdp.observation(
        state,
        previous_action=torch.zeros(1, 1),
        context=torch.zeros(1, spec.context_dim),
        frame=torch.zeros(1, dtype=torch.long),
    )
    error = observation[:, -27:]
    torch.testing.assert_close(error[:, :3], torch.tensor([[0.1, 0.0, 0.0]]))
    torch.testing.assert_close(error[:, 3:24], torch.zeros(1, 21), atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(error[:, 24:], torch.tensor([[0.0, 0.0, 0.2]]), atol=1.0e-5, rtol=1.0e-5)


def test_mixed_policy_and_replay_dimensions():
    assert G1_ROBOT_SPEC.goal_dim(10) == 730
    assert G1_ROBOT_SPEC.teleop_goal_dim(10) == 583
    policy = Policy(
        G1_ROBOT_SPEC.observation_dim,
        G1_ROBOT_SPEC.goal_dim(10),
        G1_ROBOT_SPEC.num_joints,
        history_length=10,
        teleop_goal_dim=G1_ROBOT_SPEC.teleop_goal_dim(10),
    )
    batch = 4
    history = torch.randn(batch, 10, G1_ROBOT_SPEC.observation_dim)
    motion_goal = torch.randn(batch, G1_ROBOT_SPEC.goal_dim(10))
    teleop_goal = torch.randn(batch, G1_ROBOT_SPEC.teleop_goal_dim(10))
    teleop_task = torch.tensor([False, False, True, True])
    action = policy.forward_mixed(history, motion_goal, teleop_goal, teleop_task)
    assert action.shape == (batch, G1_ROBOT_SPEC.num_joints)

    replay = ReplayBuffer(
        time_steps=2,
        num_envs=batch,
        device="cpu",
        robot_spec=G1_ROBOT_SPEC,
        mixed_tasks=True,
    )
    transition = {
        "s": torch.zeros(batch, G1_ROBOT_SPEC.state_dim),
        "s1": torch.zeros(batch, G1_ROBOT_SPEC.state_dim),
        "a": torch.zeros(batch, G1_ROBOT_SPEC.num_joints),
        "a_prev": torch.zeros(batch, G1_ROBOT_SPEC.num_joints),
        "xi": torch.zeros(batch, G1_ROBOT_SPEC.context_dim),
        "r": torch.zeros(batch),
        "f": torch.zeros(batch, dtype=torch.long),
        "ep_step": torch.zeros(batch, dtype=torch.int32),
        "done": torch.zeros(batch, dtype=torch.bool),
        "velocity_command": torch.randn(batch, 3),
        "velocity_time_left": torch.linspace(3.0, 6.0, batch),
        "teleop_task": teleop_task,
        "reference_yaw_rotation": torch.eye(3).expand(batch, -1, -1).clone(),
        "reference_translation": torch.zeros(batch, 3),
    }
    add_tracking_transition(replay, transition)
    start, _ = replay.sample_starts(8, history_length=10)
    assert start["velocity_command"].shape == (8, 3)
    assert start["velocity_time_left"].shape == (8,)
    assert start["teleop_task"].dtype == torch.bool
    assert start["reference_yaw_rotation"].shape == (8, 3, 3)
    assert start["reference_translation"].shape == (8, 3)


def test_policy_reference_action_skip_uses_first_future_joint_pose():
    action_dim = 2
    offset = 3
    default = torch.tensor([0.2, -0.4])
    scale = torch.tensor([0.5, 0.25])
    policy = Policy(
        obs_dim=8,
        goal_dim=12,
        action_dim=action_dim,
        history_length=2,
        reference_action_skip=(offset, default, scale),
    )
    history = torch.randn(4, 2, 8)
    goal = torch.randn(4, 12)
    goal[:, offset : offset + action_dim] = torch.tensor([0.7, -0.1])
    residual = policy.decode(history, policy.encode_motion(goal))
    expected = residual + (goal[:, offset : offset + action_dim] - default) / scale
    action = policy(history, goal)
    torch.testing.assert_close(action, expected)
    torch.testing.assert_close(
        default + scale * action,
        goal[:, offset : offset + action_dim] + scale * residual,
    )


def test_teleop_to_motion_reanchor_is_frozen_and_preserves_reference_delta():
    def yaw_quat(degrees: float) -> torch.Tensor:
        angle = torch.deg2rad(torch.tensor(degrees)) / 2.0
        return torch.stack(
            (torch.cos(angle), torch.tensor(0.0), torch.tensor(0.0), torch.sin(angle))
        )

    mdp = SuperMimicMDP.__new__(SuperMimicMDP)
    mdp.motion = SimpleNamespace(
        body_pos_w=torch.tensor(
            [
                [[1.0, 2.0, 0.8]],
                [[2.0, 2.0, 0.8]],
            ]
        ),
        body_quat_w=torch.stack(
            (
                yaw_quat(30.0).view(1, 4),
                yaw_quat(45.0).view(1, 4),
            )
        ),
    )
    robot_rotation = quat_to_mat(yaw_quat(120.0).view(1, 4))
    state = (
        torch.tensor([[7.0, -3.0, 0.8]]),
        robot_rotation,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 1),
        torch.zeros(1, 1),
    )

    yaw_rotation, translation = mdp.reanchor_reference(state, torch.tensor([0]))
    aligned_position_0 = (
        yaw_rotation @ mdp.motion.body_pos_w[0, 0].view(1, 3, 1)
    ).squeeze(-1) + translation
    aligned_rotation_0 = yaw_rotation @ quat_to_mat(mdp.motion.body_quat_w[0, 0].view(1, 4))
    torch.testing.assert_close(aligned_position_0[:, :2], state[0][:, :2])
    torch.testing.assert_close(aligned_rotation_0, robot_rotation, atol=1e-5, rtol=1e-5)

    aligned_position_1 = (
        yaw_rotation @ mdp.motion.body_pos_w[1, 0].view(1, 3, 1)
    ).squeeze(-1) + translation
    aligned_rotation_1 = yaw_rotation @ quat_to_mat(mdp.motion.body_quat_w[1, 0].view(1, 4))
    expected_position_1 = torch.tensor([[7.0, -2.0]])
    expected_rotation_1 = quat_to_mat(yaw_quat(135.0).view(1, 4))
    torch.testing.assert_close(aligned_position_1[:, :2], expected_position_1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(aligned_rotation_1, expected_rotation_1, atol=1e-5, rtol=1e-5)


def test_imagined_task_mode_switch_boundaries():
    algorithm = SuperMimicAlgorithm.__new__(SuperMimicAlgorithm)
    task = torch.tensor([False, True, False, True])

    algorithm.cfg = {"task_switch_probability": 0.0}
    torch.testing.assert_close(algorithm._advance_task_mode(task), task)

    algorithm.cfg = {"task_switch_probability": 1.0}
    torch.testing.assert_close(algorithm._advance_task_mode(task), ~task)


def test_full_physics_context_spec_and_recovery_expiry():
    spec = SuperMimicRobotSpec(
        num_joints=29,
        num_tracked_bodies=14,
        context_dim_override=219,
    )
    assert spec.context_dim == 219
    assert SuperMimicRobotSpec.from_dict(spec.to_dict()) == spec

    mdp = SuperMimicMDP.__new__(SuperMimicMDP)
    mdp.context_layout = SimpleNamespace(
        push_velocity=slice(0, 6),
        recovery_assist=slice(6, 7),
        recovery_active=slice(7, 8),
    )
    context = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 80.0, 1.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 50.0, 1.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0],
        ]
    )
    updated = mdp.advance_context(context, torch.tensor([149, 150, 20]), 150)
    torch.testing.assert_close(updated[:, :6], torch.zeros(3, 6))
    torch.testing.assert_close(updated[:, 6], torch.tensor([80.0, 0.0, 0.0]))
    torch.testing.assert_close(updated[:, 7], torch.tensor([1.0, 0.0, 0.0]))


def test_control_step_delays_are_resampled_and_shared_across_actuator_groups():
    mdp = SuperMimicMDP.__new__(SuperMimicMDP)
    mdp.context_layout = SimpleNamespace(
        actuator_delay=slice(0, 2),
        push_velocity=None,
    )
    mdp.actuator_delay_resample_ranges = ((1, 4, 4), (1, 4, 4))
    context = torch.zeros(512, 2)

    updated = mdp.advance_context(context)

    torch.testing.assert_close(updated[:, 0], updated[:, 1])
    assert torch.all(updated >= 0.25)
    assert torch.all(updated <= 1.0)
    torch.testing.assert_close(updated * 4.0, torch.round(updated * 4.0))


def test_delayed_actuator_spec_and_world_model_inputs_include_previous_action():
    spec = SuperMimicRobotSpec(
        num_joints=2,
        num_tracked_bodies=1,
        context_dim_override=11,
        actuator_delay_groups=("legs", "arms"),
    )
    assert spec.uses_action_history
    assert SuperMimicRobotSpec.from_dict(spec.to_dict()) == spec

    model = WorldModel.__new__(WorldModel)
    torch.nn.Module.__init__(model)
    model.uses_action_history = True
    state = (
        torch.zeros(3, 3),
        torch.eye(3).expand(3, -1, -1),
        torch.zeros(3, 3),
        torch.zeros(3, 3),
        torch.zeros(3, 2),
        torch.zeros(3, 2),
    )
    previous_action = torch.full((3, 2), -1.0)
    action = torch.full((3, 2), 1.0)
    context = torch.zeros(3, 11)
    inputs = model.inputs(state, action, context, previous_action)
    assert inputs.shape == (3, spec.invariant_dim + 4 + spec.context_dim)
    torch.testing.assert_close(
        inputs[:, spec.invariant_dim : spec.invariant_dim + 2], previous_action
    )
    torch.testing.assert_close(
        inputs[:, spec.invariant_dim + 2 : spec.invariant_dim + 4], action
    )


def test_soft_termination_includes_end_effector_height_and_recovery_mask():
    class StubKinematics:
        def forward(self, p, rotation, v, w, q, qd):
            del p, rotation, v, w, q, qd
            body_position = torch.zeros(3, 3, 3)
            body_position[1:, 1, 2] = 0.2
            return body_position, None, None, None

    mdp = SuperMimicMDP.__new__(SuperMimicMDP)
    mdp.kinematics = StubKinematics()
    mdp.motion = SimpleNamespace(
        body_pos_w=torch.zeros(1, 3, 3),
        body_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 3]),
    )
    mdp.cfg = RewardConfig(termination_body_height=0.12)
    mdp.end_effector_body_ids = (1, 2)
    mdp.context_layout = SimpleNamespace(recovery_active=slice(0, 1))
    state = (
        torch.zeros(3, 3),
        torch.eye(3).expand(3, -1, -1),
        torch.zeros(3, 3),
        torch.zeros(3, 3),
        torch.zeros(3, 1),
        torch.zeros(3, 1),
    )
    context = torch.tensor([[0.0], [0.0], [1.0]])
    failure, terms = mdp.soft_termination(
        state,
        torch.zeros(3, dtype=torch.long),
        context,
        return_terms=True,
    )
    assert failure[0] < 0.01
    assert failure[1] > 0.95
    assert failure[2] == 0.0
    assert terms["end_effector"][1] > 0.95
    assert terms["end_effector"][2] == 0.0


def test_reward_applies_soft_termination_penalty_with_control_dt():
    class StubKinematics:
        def forward(self, p, rotation, v, w, q, qd):
            del q, qd
            return p[:, None], rotation[:, None], v[:, None], w[:, None]

    mdp = SuperMimicMDP.__new__(SuperMimicMDP)
    mdp.kinematics = StubKinematics()
    mdp.motion = SimpleNamespace(
        body_pos_w=torch.zeros(1, 1, 3),
        body_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
        body_lin_vel_w=torch.zeros(1, 1, 3),
        body_ang_vel_w=torch.zeros(1, 1, 3),
    )
    mdp.soft_lower = torch.full((1,), -1.0)
    mdp.soft_upper = torch.full((1,), 1.0)
    mdp.cfg = RewardConfig(termination_penalty_weight=-1.0)
    mdp.regularization_cfg = mdp.cfg
    mdp.self_collision_body_pairs = ()
    mdp.context_layout = None
    state = (
        torch.zeros(2, 3),
        torch.eye(3).expand(2, -1, -1),
        torch.zeros(2, 3),
        torch.zeros(2, 3),
        torch.zeros(2, 1),
        torch.zeros(2, 1),
    )
    action = torch.zeros(2, 1)
    reward = mdp.reward(
        state,
        torch.zeros(2, dtype=torch.long),
        action,
        action,
        termination=torch.tensor([0.0, 1.0]),
    )
    torch.testing.assert_close(reward[0] - reward[1], torch.tensor(0.02))


def test_urdf_fk_shapes_and_joint_mapping():
    root = Path(__file__).resolve().parents[3]
    urdf = root / "Glush_Zoo/g1_description/urdf/g1_29dof_rev_1_0.urdf"
    kinematics = UrdfKinematics(urdf, JOINT_NAMES, TRACKED_BODIES, "base", "cpu")
    batch = 4
    identity = torch.eye(3).expand(batch, -1, -1)
    result = kinematics.forward(
        torch.zeros(batch, 3), identity, torch.zeros(batch, 3), torch.zeros(batch, 3),
        torch.zeros(batch, 29), torch.zeros(batch, 29),
    )
    assert result[0].shape == (batch, 14, 3)
    assert result[1].shape == (batch, 14, 3, 3)
    assert result[2].shape == (batch, 14, 3)
    assert result[3].shape == (batch, 14, 3)


def test_urdf_fk_returns_center_of_mass_linear_velocity():
    root = Path(__file__).resolve().parents[3]
    urdf = root / "Glush_Zoo/g1_description/urdf/g1_29dof_rev_1_0.urdf"
    kinematics = UrdfKinematics(urdf, JOINT_NAMES, TRACKED_BODIES, "base", "cpu")
    identity = torch.eye(3).unsqueeze(0)
    root_position = torch.zeros(1, 3)
    root_com_velocity = torch.tensor([[0.2, -0.1, 0.3]])
    root_angular_velocity = torch.tensor([[0.0, 0.0, 2.0]])
    body_position, body_rotation, body_velocity, _ = kinematics.forward(
        root_position,
        identity,
        root_com_velocity,
        root_angular_velocity,
        torch.zeros(1, 29),
        torch.zeros(1, 29),
    )
    tracked_com_offsets = kinematics.com_offsets[kinematics.tracked_indices]
    body_com_position = body_position + (
        body_rotation @ tracked_com_offsets.unsqueeze(-1)
    ).squeeze(-1)
    root_com_position = root_position + (
        identity @ kinematics.com_offsets[0].view(1, 3, 1)
    ).squeeze(-1)
    expected_velocity = root_com_velocity[:, None] + torch.cross(
        root_angular_velocity[:, None].expand_as(body_com_position),
        body_com_position - root_com_position[:, None],
        dim=-1,
    )
    torch.testing.assert_close(body_velocity, expected_velocity, atol=1e-5, rtol=1e-5)
