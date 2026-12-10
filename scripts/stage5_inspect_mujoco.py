
from pathlib import Path
import sys

import mujoco


# ==================================================
# 1. 项目路径
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))


from config.robot_config import (
    MJCF_PATH,
    ARM_JOINT_NAMES,
)


def get_name(model, object_type, object_id):

    name = mujoco.mj_id2name(
        model,
        object_type,
        object_id
    )

    return name if name is not None else f"unnamed_{object_id}"


def main():

    model = mujoco.MjModel.from_xml_path(
        str(MJCF_PATH)
    )

    print("\n========== MuJoCo Model ==========")

    print("nq:", model.nq)

    print("nv:", model.nv)

    print("nu:", model.nu)

    print("Timestep:", model.opt.timestep)

    print("Gravity:", model.opt.gravity)

    print("Integrator:", model.opt.integrator)

    # ==========================================
    # 1. 检查五个机械臂关节
    # ==========================================

    print("\n========== ARM JOINTS ==========")

    for joint_name in ARM_JOINT_NAMES:

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name
        )

        if joint_id < 0:

            print("NOT FOUND:", joint_name)

            continue

        print("\nJoint:", joint_name)

        print(
            "qpos address:",
            model.jnt_qposadr[joint_id]
        )

        print(
            "dof address:",
            model.jnt_dofadr[joint_id]
        )

        print(
            "Joint type:",
            model.jnt_type[joint_id]
        )

        print(
            "Limited:",
            model.jnt_limited[joint_id]
        )

        print(
            "Joint range:",
            model.jnt_range[joint_id]
        )

        print(
            "Armature:",
            model.dof_armature[
                model.jnt_dofadr[joint_id]
            ]
        )

    # ==========================================
    # 2. 检查执行器
    # ==========================================

    print("\n========== ACTUATORS ==========")

    if model.nu == 0:

        print("WARNING: No actuators found!")

    for actuator_id in range(model.nu):

        actuator_name = get_name(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_id
        )

        transmission_type = (
            model.actuator_trntype[actuator_id]
        )

        joint_id = int(
            model.actuator_trnid[actuator_id, 0]
        )

        print("\nActuator:", actuator_name)

        print(
            "Transmission type:",
            transmission_type
        )

        if (
            transmission_type
            == mujoco.mjtTrn.mjTRN_JOINT
        ):

            print(
                "Joint:",
                get_name(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_id
                )
            )

        print(
            "Gear:",
            model.actuator_gear[actuator_id]
        )

        print(
            "Gain parameters:",
            model.actuator_gainprm[actuator_id, :3]
        )

        print(
            "Bias parameters:",
            model.actuator_biasprm[actuator_id, :3]
        )

        print(
            "Control limited:",
            model.actuator_ctrllimited[actuator_id]
        )

        print(
            "Control range:",
            model.actuator_ctrlrange[actuator_id]
        )

        print(
            "Force limited:",
            model.actuator_forcelimited[actuator_id]
        )

        print(
            "Force range:",
            model.actuator_forcerange[actuator_id]
        )

    print("\n==================================")


if __name__ == "__main__":
    main()
