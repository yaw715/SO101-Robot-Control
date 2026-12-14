import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from so101.control.impedance import (
    CartesianImpedance3D
)


def main():

    # ======================================
    # 1. 初始化阻抗控制器
    # ======================================

    controller = CartesianImpedance3D(

        stiffness=[
            100.0,
            100.0,
            100.0
        ],

        damping=[
            10.0,
            10.0,
            10.0
        ],

        max_force=10.0,

    )

    # ======================================
    # 2. 参考位置
    # ======================================

    x_ref = np.zeros(3)

    # ======================================
    # 3. 生成测试数据
    # ======================================

    displacement = np.linspace(
        -0.05,
        0.05,
        200
    )

    force_log = []

    for dx in displacement:

        x = np.array([
            dx,
            0.0,
            0.0
        ])

        xd = np.zeros(3)

        force = controller.compute_force(
            x=x,
            xd=xd,
            x_ref=x_ref
        )

        force_log.append(
            force[0]
        )

    force_log = np.asarray(
        force_log
    )

    # ======================================
    # 4. 绘图
    # ======================================

    plt.figure(
        figsize=(9, 5)
    )

    plt.plot(
        displacement * 1000,
        force_log
    )

    plt.xlabel(
        "Displacement (mm)"
    )

    plt.ylabel(
        "Restoring Force (N)"
    )

    plt.title(
        "Virtual Spring Characteristics"
    )

    plt.grid(True)

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":

    main()