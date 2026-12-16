<p align="center">
  <strong>English</strong> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp; / &nbsp; <a href="README.ja.md">日本語</a>
</p>

![SO-101 Robot Control — Pinocchio × MuJoCo](assets/readme/so101.png)

<p align="center">
  <a href="#start">Quick start</a> &nbsp; · &nbsp;
  <a href="#experiments">Experiment guide</a> &nbsp; · &nbsp;
  <a href="#scenes">Control scenes</a> &nbsp; · &nbsp;
  <a href="#mpc">Linear MPC results</a> &nbsp; · &nbsp;
  <a href="#hardware">Hardware feedback</a>
</p>

**SO-101 Robot Control** is a set of Python experiments for the five arm joints of the SO-101. Use Pinocchio to predict the motion, run the same commands in MuJoCo, then compare the measured trajectory with the reference. The gripper is modeled separately.

<a name="start"></a>

## Quick start

Start with **Windows 11, PowerShell and Miniconda**. The simulation runs without a physical arm. Use the repository root for all commands after cloning.

```powershell
git clone https://github.com/yaw715/SO101-Robot-Control.git
cd SO101-Robot-Control
conda create -n so101_robotics -c conda-forge --strict-channel-priority python=3.12 pinocchio=4.1.0 numpy scipy matplotlib pandas pytest tk pip -y
conda activate so101_robotics
python -m pip install mujoco==4.1.0 osqp==1.1.3
```

With the XML, URDF and `assets/` files in `third_party/SO-ARM100/Simulation/SO101/`, you can launch the viewer directly. If your checkout lacks model files, use [model recovery](#recovery).

**Try the interactive trajectory viewer**

```powershell
python scripts/stage3_mujoco_playback_all.py
```

Select a profile, set five angles in degrees and press **执行** (Run). Press **复位** (Reset) to return to the start while keeping the targets. Switch profiles and replay the same move to compare how the arm starts and stops.

<a name="experiments"></a>

## Experiment guide

Each MuJoCo script selects its [scene](#scenes) automatically. Run the scripts from the repository root.

| Stage | Experiment | Entry points |
| :---: | :--- | :--- |
| 01 | Compare end-effector poses across the two robot models | [URDF ↔ MJCF](scripts/check_model_consistency.py) |
| 02 | Check the Jacobian by finite differences and solve inverse kinematics | [FK · Jacobian](scripts/stage2_test_kinematics.py) · [IK](scripts/stage4_pose_ik_demo.py) |
| 03 | Compare cubic, quintic, trapezoidal and S-curve profiles | [Profiles](scripts/stage3_trajectory_demo.py) · [MuJoCo](scripts/stage3_mujoco_playback_all.py) |
| 04 | Plan joint moves and straight Cartesian paths with orientation interpolation | [MoveJ](scripts/stage4_movej_demo.py) · [MoveL](scripts/stage4_movel_demo.py) · [MoveL + orientation](scripts/stage4_movel_pose_demo.py) |
| 05 | Track a MoveJ path and compare mass matrices, gravity and nonlinear terms | [Tracking](scripts/stage5_position_tracking.py) · [Dynamics](scripts/stage5_dynamics_compare.py) |
| 06 | Compute gravity torques and test compensation under disturbances | [Torque](scripts/stage6_gravity_torque_demo.py) · [MuJoCo](scripts/stage6_mujoco_gravity_comp.py) |
| 07 | Admittance control converts a filtered force into a motion reference | [Model](scripts/stage7_admittance_basic_demo.py) · [MuJoCo](scripts/stage7_mujoco_admittance.py) |
| 08 | Impedance control maps Cartesian restoring forces to joint torques | [Model](scripts/stage8_impedance_basic_demo.py) · [MuJoCo](scripts/stage8_mujoco_impedance.py) |
| 09 | Track an XY Lissajous curve with joint and workspace constraints | [Velocity QP](scripts/stage9_mujoco_qp_velocity.py) |
| 10 | Track a quintic joint trajectory over a rolling prediction horizon | [Linear MPC](scripts/stage10_mujoco_linear_mpc.py) |

**Source map** · [Kinematics](src/so101/model/pinocchio_model.py) → [Trajectory profiles](src/so101/planning/) → [Motion planner](src/so101/motion/motion_planner.py) → [Dynamics](src/so101/dynamics/) → [Controllers](src/so101/control/)

[Joint order](config/robot_config.py) runs from `shoulder_pan` through `shoulder_lift`, `elbow_flex`, `wrist_flex` to `wrist_roll`. The [demo settings](config/motion_limits.py) use radians, metres and seconds.

<a name="scenes"></a>

## Control scenes

Stages 01–05 use the base model. Stages 06–10 pair `so101_new_calib_camera.urdf` with a MuJoCo model that includes the same wrist camera and mount. Keep the scene XMLs, their included arm XMLs and the `assets/` directory together.

| Stage | Scene | Actuation |
| :---: | :--- | :--- |
| 01–05 | `scene.xml` | Base model for playback and position tracking |
| 06 | `scene_gravity_comp.xml` | Gravity compensation via joint motors |
| 07 · 09 · 10 | `scene_admittance.xml` | Joint position targets |
| 08 | `scene_impedance.xml` | Joint torques and external forces at `ee_site` |

<a name="recovery"></a>

<details>
<summary><strong>Restore missing model files · PowerShell</strong></summary>

Only needed for incomplete checkouts. Run from the project root. The script copies missing files from the pinned [SO-101 model](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) and creates any missing control scenes. Existing files are preserved.

```powershell
@'
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import xml.etree.ElementTree as ET

root = Path("third_party/SO-ARM100/Simulation/SO101")
with TemporaryDirectory() as tmp:
    repo = Path(tmp) / "SO-ARM100"
    subprocess.run(["git", "clone", "--filter=blob:none", "--sparse",
                    "https://github.com/TheRobotStudio/SO-ARM100.git", repo], check=True)
    subprocess.run(["git", "sparse-checkout", "set", "Simulation/SO101"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "141aea7bcac2744d92998e30268c413202a56f96"],
                   cwd=repo, check=True)
    source = repo / "Simulation/SO101"
    for file in source.rglob("*"):
        target = root / file.relative_to(source)
        if file.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)

for mode in ("admittance", "gravity_comp", "impedance"):
    scene = ET.parse(root / "scene.xml")
    arm = ET.parse(root / "so101_new_calib_camera.xml")
    name = f"so101_new_calib_camera_{mode}"
    scene.getroot().set("model", f"scene_{mode}")
    scene.find("include").set("file", name + ".xml")
    arm.getroot().set("model", name)
    if mode != "gravity_comp":
        site = arm.find(".//site[@name='gripperframe']")
        parent = arm.find(".//site[@name='gripperframe']/..")
        ET.SubElement(parent, "site", name="ee_site", pos=site.get("pos"),
                      quat=site.get("quat"), size="0.005", rgba="1 0 0 1")
    if mode != "admittance":
        for motor in arm.findall("./actuator/position"):
            motor.tag = "motor"
            motor.set("name", "tau_" + motor.get("joint"))
            motor.set("gear", "1")
    for tree, stem in [(arm, name), (scene, f"scene_{mode}")]:
        path = root / (stem + ".xml")
        if not path.exists():
            tree.write(path, encoding="utf-8")
'@ | python -
```

</details>

<a name="mpc"></a>

## Linear MPC results

Run the five-joint tracking experiment with `scene_admittance.xml`. The [reference generator](src/so101/control/mpc/reference.py) moves from zero to **[20°, −15°, 25°, −20°, 15°]** in four seconds, then holds for one second. Every 20 ms the [controller](src/so101/control/mpc/linear_velocity_mpc.py) optimizes 20 velocity commands over 0.4 s and applies the first one.

```powershell
python scripts/stage10_mujoco_linear_mpc.py --headless
```

Omit `--headless` to watch the arm. Each run writes `linear_mpc_log.csv`, `metrics.json` and two plots to `data/stage10/linear_mpc/`. Use `--output-dir` to keep runs separate.

![Measured joint angles and absolute tracking errors over five seconds](assets/readme/linear-mpc.png)

The left panel shows simulated joint positions. The right panel uses a logarithmic scale to reveal small errors during the final hold. The shaded interval starts at 4 s.

| Metric | Recorded run |
| :--- | ---: |
| Largest absolute joint error | 0.0484° |
| Largest per-joint RMSE | 0.00351° |
| Mean OSQP solve time | 0.129 ms |
| Mean time in `mpc.solve()` | 1.619 ms |
| Maximum reported constraint violation | 0 |

One local simulation, 250 samples. Both peak error and highest RMSE occurred at `shoulder_lift`. The timing measurements depend on the host and exclude viewer updates.

The experimental [nonlinear kinematic MPC](src/so101/control/mpc/nonlinear_kinematic_mpc.py) requires CasADi and a user-supplied symbolic forward-kinematics function. Stage 10 uses the linear OSQP controller.

<a name="hardware"></a>

## Hardware feedback

For servo measurements, configure the port and motor IDs in the [LeRobot collector](scripts/stage6_collect_servo_feedback.py). Calibrate the [encoder mapping](config/hardware_mapping.py) for your arm, then set `CSV_PATH` in the [analysis script](scripts/stage6_analyze_hardware_feedback.py) to compare current and load readings with estimated gravity torque. Use hardware-specific limits for physical experiments.

## Verification

```powershell
pytest tests -q
```

The [test suite](tests/) covers kinematics, planning, dynamics, gravity compensation, admittance, impedance and velocity QP. **52 tests passed** on 2026-12-16. The Stage 10 run above checks the MPC integration separately.

---

Robot model and meshes by [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100). The banner shows the model rendered in MuJoCo.

