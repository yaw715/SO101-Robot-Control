
from pathlib import Path
import sys
import time

import numpy as np
import mujoco
import mujoco.viewer


# ==================================================
# 1. 配置 Python 搜索路径
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(PROJECT_ROOT / "src"))


# ==================================================
# 2. 导入项目配置
# ==================================================

from config.robot_config import (
    MJCF_PATH,
    ARM_JOINT_NAMES,
)

from config.motion_limits import (
    DEMO_VELOCITY_LIMITS,
    DEMO_ACCELERATION_LIMITS,
    DEMO_JERK_LIMITS,
    DEMO_Q_START,
    DEMO_Q_GOAL,
    DEMO_DT,
)

from so101.planning import (
    s_curve_trajectory,
)


# ==================================================
# 3. 创建 S 曲线
# ==================================================

def create_trajectory():

    return s_curve_trajectory(
        q_start=DEMO_Q_START,
        q_goal=DEMO_Q_GOAL,
        velocity_limits=DEMO_VELOCITY_LIMITS,
        acceleration_limits=DEMO_ACCELERATION_LIMITS,
        jerk_limits=DEMO_JERK_LIMITS,
        dt=DEMO_DT,
    )


# ==================================================
# 4. 获取 MuJoCo 关节索引
# ==================================================

def get_joint_qpos_addresses(model):

    addresses = []

    for joint_name in ARM_JOINT_NAMES:

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name
        )

        if joint_id < 0:
            raise ValueError(
                f"MuJoCo joint not found: {joint_name}"
            )

        # 当前 SO-101 本体关节均为单自由度 hinge
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(
                f"Unexpected joint type: {joint_name}"
            )

        qpos_address = model.jnt_qposadr[
            joint_id
        ]

        addresses.append(
            qpos_address
        )

    return np.asarray(
        addresses,
        dtype=int
    )


# ==================================================
# 5. 主程序
# ==================================================

def main():

    # 生成轨迹
    trajectory = create_trajectory()

    print("Trajectory duration:", trajectory.duration)

    # 加载 MuJoCo 模型
    model = mujoco.MjModel.from_xml_path(
        str(MJCF_PATH)
    )

    data = mujoco.MjData(model)

    # 获取五个关节在 MuJoCo qpos 中的索引
    qpos_addresses = get_joint_qpos_addresses(
        model
    )

    # 初始化仿真数据
    mujoco.mj_resetData(
        model,
        data
    )

    # 设置初始关节角度
    data.qpos[qpos_addresses] = DEMO_Q_START

    mujoco.mj_forward(
        model,
        data
    )

    print("Launching MuJoCo Viewer...")

    # 打开被动可视化窗口
    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        start_time = time.perf_counter()

        while viewer.is_running():

            elapsed = (
                time.perf_counter()
                - start_time
            )

            # 轨迹结束后保持在最终姿态
            elapsed = min(
                elapsed,
                trajectory.duration
            )

            # ======================================
            # 根据当前时间插值获得关节位置
            # ======================================

            q_current = np.array([
                np.interp(
                    elapsed,
                    trajectory.t,
                    trajectory.q[:, i]
                )
                for i in range(len(ARM_JOINT_NAMES))
            ])

            # ======================================
            # 更新 MuJoCo 关节状态
            # ======================================

            data.qpos[qpos_addresses] = q_current

            # 更新正运动学和场景状态
            mujoco.mj_forward(
                model,
                data
            )

            # 同步 Viewer
            viewer.sync()

            # 控制可视化刷新频率
            time.sleep(0.005)


if __name__ == "__main__":
    main()
