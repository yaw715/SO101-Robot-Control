
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))


from config.robot_config import URDF_PATH

from config.hardware_mapping import (
    ARM_MOTOR_NAMES,
    REFERENCE_RAW_COUNTS,
    REFERENCE_Q_RAD,
    ENCODER_SIGNS,
    ENCODER_COUNTS_PER_REVOLUTION,
)

from so101.model.pinocchio_model import (
    SO101PinocchioModel
)

from so101.dynamics import (
    SO101Dynamics
)

from so101.hardware.encoder_mapping import (
    encoder_to_joint_position
)


# ==================================================
# 1. 数据路径
# ==================================================

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "stage6"
    / "feedback"
)

# 先填写一个实际采集的 CSV 文件
CSV_PATH = DATA_DIR / "pose_A_xxxxx.csv"


# ==================================================
# 2. 读取数据
# ==================================================

def load_feedback_data(path):

    df = pd.read_csv(path)

    required_columns = [

        f"{motor}_position_raw"

        for motor in ARM_MOTOR_NAMES

    ]

    required_columns += [

        f"{motor}_current_raw"

        for motor in ARM_MOTOR_NAMES

    ]

    required_columns += [

        f"{motor}_load_bus"

        for motor in ARM_MOTOR_NAMES

    ]

    missing = [

        name

        for name in required_columns

        if name not in df.columns

    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    return df


# ==================================================
# 3. 计算理论重力矩
# ==================================================

def calculate_gravity_torque(
    dynamics,
    encoder_counts
):

    q = encoder_to_joint_position(

        encoder_counts=encoder_counts,

        reference_counts=REFERENCE_RAW_COUNTS,

        reference_q=REFERENCE_Q_RAD,

        encoder_signs=ENCODER_SIGNS,

        counts_per_revolution=(
            ENCODER_COUNTS_PER_REVOLUTION
        ),

    )

    tau_g = dynamics.gravity(
        q
    )

    return q, tau_g


# ==================================================
# 4. 主程序
# ==================================================

def main():

    robot = SO101PinocchioModel(
        URDF_PATH
    )

    dynamics = SO101Dynamics(
        robot
    )

    df = load_feedback_data(
        CSV_PATH
    )

    gravity_log = []

    current_log = []

    load_log = []

    # ==============================================
    # 遍历每个采样时刻
    # ==============================================

    for _, row in df.iterrows():

        encoder_counts = np.array([

            row[f"{motor}_position_raw"]

            for motor in ARM_MOTOR_NAMES

        ], dtype=float)

        current_raw = np.array([

            row[f"{motor}_current_raw"]

            for motor in ARM_MOTOR_NAMES

        ], dtype=float)

        load_bus = np.array([

            row[f"{motor}_load_bus"]

            for motor in ARM_MOTOR_NAMES

        ], dtype=float)

        q, tau_g = calculate_gravity_torque(

            dynamics,

            encoder_counts

        )

        gravity_log.append(
            tau_g
        )

        current_log.append(
            current_raw
        )

        load_log.append(
            load_bus
        )

    gravity_log = np.asarray(
        gravity_log
    )

    current_log = np.asarray(
        current_log
    )

    load_log = np.asarray(
        load_log
    )

    # ==============================================
    # 计算静态平均值
    # ==============================================

    gravity_mean = np.median(
        gravity_log,
        axis=0
    )

    current_mean = np.median(
        current_log,
        axis=0
    )

    load_mean = np.median(
        load_log,
        axis=0
    )

    print("\n========== Feedback Analysis ==========")

    for i, name in enumerate(ARM_MOTOR_NAMES):

        print(f"\n{name}")

        print(
            "Gravity torque:",
            gravity_mean[i],
            "N.m"
        )

        print(
            "Current raw:",
            current_mean[i]
        )

        print(
            "Load bus value:",
            load_mean[i]
        )

    # ==============================================
    # 理论重力矩与电流的关系
    # ==============================================

    plt.figure(figsize=(11, 5))

    for i, name in enumerate(ARM_MOTOR_NAMES):

        plt.scatter(

            np.abs(current_log[:, i]),

            np.abs(gravity_log[:, i]),

            label=name,

        )

    plt.xlabel("Absolute Current Register Value")

    plt.ylabel("Absolute Gravity Torque (N.m)")

    plt.title(
        "Gravity Torque vs Servo Current"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    # ==============================================
    # 理论重力矩与负载的关系
    # ==============================================

    plt.figure(figsize=(11, 5))

    for i, name in enumerate(ARM_MOTOR_NAMES):

        plt.scatter(

            np.abs(load_log[:, i]),

            np.abs(gravity_log[:, i]),

            label=name,

        )

    plt.xlabel("Absolute Load Feedback")

    plt.ylabel("Absolute Gravity Torque (N.m)")

    plt.title(
        "Gravity Torque vs Servo Load"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    # ==============================================
    # Spearman 相关性分析
    # ==============================================

    print("\n========== Spearman Correlation ==========")

    for i, name in enumerate(ARM_MOTOR_NAMES):

        if np.std(current_log[:, i]) < 1e-9:

            print(name, ": Current variation too small")

            continue

        result = spearmanr(

            np.abs(gravity_log[:, i]),

            np.abs(current_log[:, i]),

        )

        print(
            f"{name}: rho={result.statistic:.4f}, "
            f"p={result.pvalue:.6f}"
        )

    print("\n==========================================")

    plt.show()


if __name__ == "__main__":

    main()
