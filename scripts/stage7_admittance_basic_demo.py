
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from so101.control.admittance import (
    Admittance3D
)


def main():

    # ==========================================
    # 1. 仿真参数
    # ==========================================

    dt = 0.01

    duration = 6.0

    time_array = np.arange(
        0,
        duration,
        dt
    )

    # ==========================================
    # 2. 创建导纳控制器
    # ==========================================

    controller = Admittance3D(

        mass=[1.0, 1.0, 1.0],

        damping=[25.0, 25.0, 25.0],

        stiffness=[0.0, 0.0, 0.0],

        dt=dt,

        x0=[0.0, 0.0, 0.0],

        force_deadband=0.0,

        force_filter_time=0.0,

        max_force=3.0,

        max_acceleration=10.0,

        max_velocity=1.0,

        max_displacement=10.0,

    )

    # ==========================================
    # 3. 数据记录
    # ==========================================

    position_log = []

    velocity_log = []

    acceleration_log = []

    force_log = []

    # ==========================================
    # 4. 仿真循环
    # ==========================================

    for t in time_array:

        # 1~3 秒施加 1 N 的 X 方向外力
        if 1.0 <= t < 3.0:

            force = np.array([
                1.0,
                0.0,
                0.0
            ])

        else:

            force = np.zeros(3)

        x, xd, xdd, filtered_force = (
            controller.step(force)
        )

        position_log.append(x)

        velocity_log.append(xd)

        acceleration_log.append(xdd)

        force_log.append(filtered_force)

    # ==========================================
    # 5. 数据整理
    # ==========================================

    position_log = np.asarray(position_log)

    velocity_log = np.asarray(velocity_log)

    acceleration_log = np.asarray(acceleration_log)

    force_log = np.asarray(force_log)

    # ==========================================
    # 6. 绘图
    # ==========================================

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(11, 10),
        sharex=True
    )

    axes[0].plot(
        time_array,
        force_log[:, 0]
    )

    axes[0].set_ylabel("Force (N)")

    axes[0].set_title("External Force")

    axes[1].plot(
        time_array,
        position_log[:, 0]
    )

    axes[1].set_ylabel("Position (m)")

    axes[1].set_title("Admittance Position")

    axes[2].plot(
        time_array,
        velocity_log[:, 0]
    )

    axes[2].set_ylabel("Velocity (m/s)")

    axes[2].set_title("Admittance Velocity")

    axes[3].plot(
        time_array,
        acceleration_log[:, 0]
    )

    axes[3].set_ylabel("Acceleration (m/s²)")

    axes[3].set_title("Admittance Acceleration")

    axes[3].set_xlabel("Time (s)")

    for ax in axes:

        ax.grid(True)

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":

    main()
