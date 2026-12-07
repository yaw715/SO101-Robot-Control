
from pathlib import Path

import mujoco
import mujoco.viewer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SO101_MODEL_DIR = (
    PROJECT_ROOT
    / "third_party"
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
)

SCENE_PATH = SO101_MODEL_DIR / "scene.xml"


def main():

    if not SCENE_PATH.exists():
        raise FileNotFoundError(
            f"Scene not found: {SCENE_PATH}"
        )

    print("Loading SO-101 MuJoCo model...")

    # 加载 MuJoCo 场景
    model = mujoco.MjModel.from_xml_path(
        str(SCENE_PATH)
    )

    # 创建仿真数据
    data = mujoco.MjData(model)

    # 初始化运动学和动力学状态
    mujoco.mj_forward(model, data)

    print("\nMuJoCo model loaded!")

    print("--------------------------------")
    print("Number of joints:", model.njnt)
    print("Number of qpos:", model.nq)
    print("Number of dof:", model.nv)
    print("Number of actuators:", model.nu)
    print("--------------------------------")

    print("\nJoint information:")

    for joint_id in range(model.njnt):

        name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_id
        )

        print(
            f"Joint ID: {joint_id:2d} | "
            f"Name: {name}"
        )

    print("\nLaunching MuJoCo Viewer...")

    # 打开可视化窗口
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
