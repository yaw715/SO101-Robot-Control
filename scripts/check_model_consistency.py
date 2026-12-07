
from pathlib import Path

import numpy as np
import pinocchio as pin
import mujoco


# ==================================================
# 1. 路径配置
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "third_party"
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
)

URDF_PATH = MODEL_DIR / "so101_new_calib.urdf"

MJCF_PATH = MODEL_DIR / "scene.xml"


# ==================================================
# 2. 关节配置
# ==================================================

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


# 测试姿态，单位 rad
TEST_Q = {
    "shoulder_pan": np.deg2rad(10),
    "shoulder_lift": np.deg2rad(-20),
    "elbow_flex": np.deg2rad(30),
    "wrist_flex": np.deg2rad(-15),
    "wrist_roll": np.deg2rad(10),
    "gripper": np.deg2rad(20),
}


# ==================================================
# 3. Pinocchio 模型
# ==================================================

def load_pinocchio_model():

    model = pin.buildModelFromUrdf(
        str(URDF_PATH)
    )

    data = model.createData()

    q = pin.neutral(model)

    # 按照关节名称写入角度
    for name, angle in TEST_Q.items():

        joint_id = model.getJointId(name)

        if joint_id == 0:
            raise ValueError(
                f"Pinocchio joint not found: {name}"
            )

        joint = model.joints[joint_id]

        if joint.nq != 1:
            raise ValueError(
                f"Unexpected joint dimension: {name}"
            )

        q[joint.idx_q] = angle

    # 正运动学
    pin.forwardKinematics(
        model,
        data,
        q
    )

    pin.updateFramePlacements(
        model,
        data
    )

    frame_id = model.getFrameId(
        "gripper_frame_link"
    )

    if frame_id >= len(model.frames):
        raise ValueError(
            "Pinocchio end-effector frame not found"
        )

    pose = data.oMf[frame_id]

    return model, q, pose


# ==================================================
# 4. MuJoCo 模型
# ==================================================

def load_mujoco_model():

    model = mujoco.MjModel.from_xml_path(
        str(MJCF_PATH)
    )

    data = mujoco.MjData(model)

    # 按照关节名称写入相同角度
    for name, angle in TEST_Q.items():

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name
        )

        if joint_id < 0:
            raise ValueError(
                f"MuJoCo joint not found: {name}"
            )

        qpos_address = model.jnt_qposadr[joint_id]

        data.qpos[qpos_address] = angle

    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "gripperframe"
    )

    if site_id < 0:
        raise ValueError(
            "MuJoCo end-effector site not found"
        )

    position = data.site_xpos[site_id].copy()

    rotation = data.site_xmat[
        site_id
    ].reshape(3, 3).copy()

    return model, data, position, rotation


# ==================================================
# 5. 对比两个模型
# ==================================================

def main():

    print("Loading Pinocchio...")

    pin_model, q, pin_pose = load_pinocchio_model()

    print("Loading MuJoCo...")

    mj_model, mj_data, mj_pos, mj_rot = load_mujoco_model()

    print("\n========== Model Information ==========")

    print("Pinocchio nq:", pin_model.nq)
    print("Pinocchio nv:", pin_model.nv)

    print("MuJoCo nq:", mj_model.nq)
    print("MuJoCo nv:", mj_model.nv)

    print("\n========== End Effector ==========")

    print("\nPinocchio position:")
    print(pin_pose.translation)

    print("\nMuJoCo position:")
    print(mj_pos)

    # 位置误差
    position_error = np.linalg.norm(
        pin_pose.translation - mj_pos
    )

    # 计算两个旋转矩阵之间的相对旋转
    relative_rotation = (
        pin_pose.rotation.T @ mj_rot
    )

    # 根据旋转矩阵计算相对旋转角
    cos_theta = (
        np.trace(relative_rotation) - 1
    ) / 2

    cos_theta = np.clip(
        cos_theta,
        -1.0,
        1.0
    )

    relative_angle = np.arccos(cos_theta)

    print("\nRelative rotation matrix:")
    print(relative_rotation)

    print(
        "Relative rotation angle:",
        np.rad2deg(relative_angle),
        "degrees"
    )

    # ==========================================
    # MuJoCo site 到 URDF gripper_frame 的坐标系转换
    # 绕 Y 轴旋转 90°
    # ==========================================

    R_mj_to_urdf = np.array([
        [0.0, 0.0,  1.0],
        [0.0, 1.0,  0.0],
        [-1.0, 0.0, 0.0]
    ])

    # 将 MuJoCo 的末端旋转转换到 URDF 坐标系定义
    mj_rot_aligned = mj_rot @ R_mj_to_urdf

    # 比较转换后的旋转矩阵
    rotation_error = np.linalg.norm(
        pin_pose.rotation - mj_rot_aligned,
        ord="fro"
    )

    print("\n========== Comparison ==========")

    print(
        f"Position error: {position_error:.8f} m"
    )

    print(
        f"Rotation matrix error: {rotation_error:.8f}"
    )

    if position_error < 1e-4 and rotation_error < 1e-4:

        print("\nSUCCESS: Models are consistent!")

    else:

        print("\nWARNING: Models need further inspection.")


if __name__ == "__main__":
    main()
