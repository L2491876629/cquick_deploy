from __future__ import annotations

import numpy as np
import pytest

from cquick_deploy.adapters import normalize_metadata
from cquick_deploy.contract import Contract, normalize_contract
from cquick_deploy.obs import ObsBuilder
from cquick_deploy.robots.k1 import gains_from_groups, map_contract, norm_joint
from cquick_deploy.register import PRESETS

NAMES = [
    "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
    "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
    "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
    "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
]


def _meta() -> dict:
    return {
        "contract": "k1_amp_walk_v3",
        "action_names": NAMES,
        "action_scale": [0.35] * 8 + [0.2, 0.2, 0.1, 0.35, 0.2, 0.2] * 2,
        "default_joint_pos": [0, -1.4, 0, -0.4, 0, 1.4, 0, 0.4, -0.4, 0, 0, 0.8, -0.4, 0, -0.4, 0, 0, 0.8, -0.4, 0],
        "observation_names": [f"frame_{i}[46]" for i in range(10)] + ["twist[3]", "joint_speed[20]"],
        "observation_dim": 483,
        "action_dim": 20,
        "action_range": None,
        "excluded_joint_names": ["Head_Yaw", "Head_Pitch"],
        "notes": {
            "frame": "oldest first: gravity 3, gyro 3, q-default 20, previous raw action * scale 20 (no clip; simulation only)",
            "period": "0.02 s",
        },
    }


def test_norm_joint() -> None:
    assert norm_joint("Left_Hip_Pitch") == "left_hip_pitch"
    assert norm_joint("AAHead_yaw") == "head_yaw"
    assert norm_joint("aaleft_shoulder_pitch_joint") == "left_shoulder_pitch"
    assert norm_joint("left_ankle_pitch_joint") == "left_ankle_pitch"
    assert norm_joint("Ankle_Roll") == "ankle_roll"


def test_metadata_normalizes() -> None:
    c = normalize_metadata(_meta())
    assert c.name == "k1_amp_walk_v3"
    assert c.obs_dim == 483 and c.action_dim == 20
    assert c.period_s == 0.02
    assert c.observation.history == 10
    assert c.observation.frame_dim() == 46
    assert c.observation.tail_dim() == 23
    assert c.action.clip is None
    assert normalize_contract({"normalized": c.to_dict()}).obs_dim == 483


def test_metadata_bad_dims_rejected() -> None:
    m = _meta()
    m["observation_dim"] = 481
    with pytest.raises(ValueError):
        normalize_metadata(m)


def test_obs_builder_backfill_and_ordering() -> None:
    c = normalize_metadata(_meta())
    mapping = map_contract(c.action.names, c.excluded_joint_names)
    b = ObsBuilder(c, mapping)
    q = np.zeros(22, dtype=np.float32)
    dq = np.zeros(22, dtype=np.float32)
    state = {
        "projected_gravity_b": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        "gyro_b": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "joint_pos": q,
        "joint_vel": dq,
        "command": np.array([1.2, 0.0, 0.0], dtype=np.float32),
    }
    b.reset()
    obs0 = b.build(state)
    assert obs0.shape == (483,)
    frames = obs0[:460].reshape(10, 46)
    for i in range(10):  # 首帧铺满 10 槽
        np.testing.assert_array_equal(frames[i], frames[0])
    # frame 内容 = gravity 3 | gyro 3 | q-def 20 | prev_action*scale 20
    np.testing.assert_allclose(frames[0][:3], [0, 0, -1])
    np.testing.assert_allclose(frames[0][3:6], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(frames[0][6:26], -np.array(c.action.default_joint_pos, dtype=np.float32))
    np.testing.assert_allclose(frames[0][26:46], 0.0)
    np.testing.assert_allclose(obs0[460:463], [1.2, 0.0, 0.0])
    np.testing.assert_allclose(obs0[463:], 0.0)

    raw = np.arange(20, dtype=np.float32) / 20.0
    b.commit_action(raw)
    obs1 = b.build(state)
    f1 = obs1[:460].reshape(10, 46)
    np.testing.assert_allclose(f1[-1][26:46], raw * np.array(c.action.scale, dtype=np.float32))
    np.testing.assert_array_equal(f1[0], frames[0])  # 旧帧仍在最前（未滚出）
    b.commit_action(raw)
    obs2 = b.build(state)
    f2 = obs2[:460].reshape(10, 46)
    np.testing.assert_array_equal(f2[0], frames[0])
    np.testing.assert_array_equal(f2[-2], f1[-1])


def test_target_from_action_no_clip() -> None:
    c = normalize_metadata(_meta())
    mapping = map_contract(c.action.names, c.excluded_joint_names)
    b = ObsBuilder(c, mapping)
    t = b.target_from_action(np.full(20, 10.0, dtype=np.float32))
    np.testing.assert_allclose(t, np.array(c.action.default_joint_pos) + 10.0 * np.array(c.action.scale))


def test_gains_preset_covers_22_joints() -> None:
    g = gains_from_groups(PRESETS["cquick_mjlab_k1"]["robot"]["gains"])
    assert g.stiffness.shape == (22,)
    assert g.effort_limit[13] == 112.0  # left knee
    assert g.stiffness[14] == 50.0 and g.damping[14] == 2.0  # left ankle

    with pytest.raises(ValueError):
        gains_from_groups({"only_head": {"match": ["head_*"], "stiffness": 1, "damping": 1, "effort": 1}})
