
from pathlib import Path


# ==================================================
# 1. 项目路径
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==================================================
# 2. SO-101 官方模型路径
# ==================================================

SO101_MODEL_DIR = (
    PROJECT_ROOT
    / "third_party"
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
)

URDF_PATH = SO101_MODEL_DIR / "so101_new_calib.urdf"
CAMERA_URDF_PATH = SO101_MODEL_DIR / "so101_new_calib_camera.urdf"

MJCF_PATH = SO101_MODEL_DIR / "scene.xml"


# ==================================================
# 3. 机械臂关节配置
# ==================================================

ARM_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

GRIPPER_JOINT_NAME = "gripper"


# ==================================================
# 4. 末端坐标系
# ==================================================

END_EFFECTOR_FRAME = "gripper_frame_link"


# ==================================================
# 5. 机器人基本参数
# ==================================================

ARM_DOF = 5

GRIPPER_DOF = 1

TOTAL_ACTUATED_DOF = ARM_DOF + GRIPPER_DOF
