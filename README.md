<p align="center">
  <strong>English</strong> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp; / &nbsp; <a href="README.ja.md">日本語</a>
</p>
Open the QP workbench with the first command. Set joint angles or select a sequence of up to five points. Saving and clearing points affects Stage 11 too. Choose MoveJ with one of four time laws, or MoveL with optional orientation planning. Both simulation and hardware track the reference through velocity QP. The second command previews the original sine demo from a hardware reading.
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
| 11 | Preview and run MoveJ (four profiles) or MoveL (straight-line XYZ) | [MoveJ / MoveL GUI](#hardware) |
| 12 | Position-loop gravity assistance and hand guiding | [CLI](scripts/stage12_gravity_comp.py) |
| 13 | Sensorless 3D admittance from joint feedback | [CLI](scripts/stage13_admittance.py) |
| 14 | Hardware impedance control | [XYZ · Joint](scripts/stage14_impedance.py) · [PWM](scripts/stage14_current_pwm.py) |
| 15 | Hardware velocity QP | [QP](scripts/stage15_qp_velocity.py) |
| 16 | Hardware linear MPC | [MPC](scripts/stage16_linear_mpc.py) |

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

## MoveJ / MoveL workbench and hardware feedback

```powershell
python -m pip install PySide6
python scripts/stage11_motion_workbench.py
```

The [workbench](scripts/stage11_motion_workbench.py) embeds MuJoCo. Preview five joint targets using sliders or numeric inputs, choose an S-curve, trapezoidal, cubic or quintic profile and press **仅仿真执行** (Simulate). Playback starts at zero or the last synchronized pose. The cyan trace follows the tool. Preview and simulation do not access the serial port.

**Choose a motion mode**

MoveJ targets the five joint angles. MoveL uses an S-curve for straight segments between tool positions derived from the sliders or saved waypoints. By default only XYZ is constrained. Check **约束末端姿态** to interpolate orientation from the start to the target of each segment. If the five-axis arm cannot follow the full pose, planning fails without falling back to XYZ.

Full-pose MoveL uses 1 mm position and 2.5° orientation tolerances for both waypoint IK and final path checks.

XYZ MoveL reduces outward joint motion within 10° of a limit. If IK fails, the error identifies the path sample and any joints within 1° of a limit.

**Save and replay waypoints**

Set the joint angles, select slot 1–5 and click **保存目标** (Save) or **覆盖目标** (Overwrite). The workbench restores waypoints from `config/local/movej_points.json` on startup. Clicking a waypoint previews it without moving the arm. Editing a joint also returns to single-target mode.

Check **按编号连续执行** and choose **连续仿真执行** (Simulate sequence) or **真机连续执行** (Run sequence on hardware). The arm visits occupied slots once in ascending order, reaching each target before starting the next segment with the same planner. Press Stop to cancel the rest of the sequence.

### Connect five STS3215 motors

```powershell
python -m pip install "lerobot[feetech]==0.7.1"
New-Item -ItemType Directory -Force config/local
if (!(Test-Path config/local/movej.json)) {
    Copy-Item config/movej.example.json config/local/movej.json
}
```

Edit the local copy of the [template](config/movej.example.json) at `config/local/movej.json` in the joint order above and restart. Git ignores this file. Before calibration, **读取真机位置** (Read) displays raw counts for IDs 1–5 and hardware execution stays disabled.

| Setting | Meaning |
| --- | --- |
| `port`, `motor_ids` | Local serial port and five arm motor IDs, excluding the gripper |
| `reference_counts`, `reference_deg` | Raw counts and model angles in degrees at the same known pose |
| `signs` | 1 if increasing counts increase the angle, −1 otherwise |
| `min_counts`, `max_counts` | Verified single-turn range without wraparound, each endpoint less than 2048 counts from the reference |
| `velocity_deg_s`, `acceleration_deg_s2`, `jerk_deg_s3` | Per-axis hardware planning limits in °/s, °/s² and °/s³. Ideal trapezoids have discontinuous acceleration at switching points |

Read the pose, verify it against the arm and simulate first. One click on **真机执行** (Run on arm) starts [preflight checks](src/so101/hardware/movej.py) and motion without a confirmation dialog. The controller compares feedback with the last command every 20 ms nominally. If the next point would lead by more than 5°, all five axes wait up to 0.5 s. A timeout or a measured error above 5° against the last command stops the move. The arm has 4 s to settle. All five motors must report stopped and stay within `goal_tolerance_deg` of the transmitted encoder targets for 0.1 s. The default is 1° for single moves and every waypoint, including the last.

**停止真机运动** (Stop) interrupts streaming and attempts to hold the measured pose. Torque stays enabled on exit. Keep a physical power cutoff accessible in case communication fails. Kinematic playback does not check collisions.

### Stage 12 · Gravity assistance

```powershell
python -m pip install pyserial
python scripts/stage12_gravity_comp.py --once
python scripts/stage12_gravity_comp.py --offline-deg 0 -20 40 -20 0
```

Stage 12 uses the port, IDs and calibration in `config/local/movej.json` with direct [FT-SCS reads](https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/). It prints the model, firmware, mode, enable state and positions without LeRobot. Omit `--once` to monitor until Ctrl+C. Offline mode never opens a serial port.

Stage 6 and Stage 12 share `so101_new_calib_camera.urdf` (20 g mount, 15 g camera, gripper at 0 rad). The default is read-only. **`--run` enables all five drives and sends position targets.** Close the workbench, support the unloaded arm, clear its workspace, keep a power cutoff accessible and verify the readings before a short trial.

```powershell
python scripts/stage12_gravity_comp.py --run --seconds 10
```

Wait for “可拖动”. Each joint follows after 0.8° displacement and holds its new reference after about 0.25 s at rest. Pause between movements to stay below the 30° continuous travel guard. Omit `--seconds 10` to continue until Ctrl+C. Stopping leaves the last targets and drives enabled. A communication fault can prevent holding.

The [STS position loop](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) uses an offset of `gain × g(q) / K` with a correction for resting position error. Defaults are `--gain 0.6`, `--max-offset 2` and `--deadband 0.8` (angles in degrees). The J1–J5 values in `--stiffness 16 16 16 16 16` are uncalibrated stiffness estimates in N·m/rad. PID registers stay unchanged. If the arm drifts or oscillates, support it and stop before reducing gain.

### Stage 13 · Sensorless admittance

Use the Stage 12 camera model, calibration and FT-SCS connection. Close other serial clients. With the arm enabled and stationary, monitor estimated base-frame XYZ force in read-only mode. Leave the tool unloaded during zeroing.

```powershell
python scripts/stage13_admittance.py --seconds 5
```

**This command enables the five motors and sends position targets.** Clear the workspace, remove payloads and keep a physical power cutoff accessible. Wait for “导纳已启动”, gently push the tool, then release. The reference decelerates toward rest. Ctrl+C or the time limit stops transmission and leaves the last target and motor enable state in place. Stop on drift or oscillation. Software cannot guarantee a stop after communication loss.

```powershell
python scripts/stage13_admittance.py --run --seconds 10
```

The [controller](src/so101/control/arm_admittance.py) estimates force from servo position error, gravity and the Jacobian. Friction, lag, inertia and contact elsewhere on the arm distort the estimate. Do not use it for force measurement or collision protection. Defaults are 0.35 kg mass, 5 N·s/m damping and zero virtual stiffness. The default reference speed limit is 120 mm/s. `--stiffness` sets estimated joint stiffness (16 N·m/rad per axis). If resting estimates approach `--deadband` (0.16 N), re-zero or increase the deadband. Omit `--seconds` for continuous operation. Release and reversal use the model’s natural damping.

`--j1-follow 45` sets base assistance independently. Above 20/s, the J1 deadband is 0.09° instead of 0.13°. Use `--j1-follow 18` for the previous response. `--follow 18` sets J2–J5 assistance with a 0.13° deadband. `--follow 0` disables all joint assistance. The force deadband applies only to XYZ. The console shows J1 deflection separately. Without encoder motion the controller cannot detect a push. The small-signal gain applies to the first 0.2° beyond the J1 deadband. Further increments use at most 30/s. When all J2–J4 residuals stay within 0.4° for 0.24 s, their input is suppressed while natural damping continues. Fresh deflection can resume tracking. Sustained light pushes may be suppressed and larger biases may still cause drift.

Stage 13 has no fixed radius around the starting pose. Leave room for continuous motion and accumulated drift. `--speed-mm-s` accepts up to 200 mm/s. Absolute joint limits and the 5° tracking error guard remain active. During motion, the console reports reference speed and the percentage of cycles that hit the Cartesian speed, joint speed or joint acceleration limit since the last report. Multiple limits can apply in one cycle. In `config/local/movej.json`, optional five-axis arrays `admittance_velocity_deg_s` and `admittance_acceleration_deg_s2` override the shared rates only for Stage 13. Missing arrays inherit the shared values. Stage 13 caps them at 40°/s and 120°/s².

**Optional lower servo gains**

For high breakaway resistance, try a short unloaded run with room to move, support available and a physical power cutoff within reach. The arm may sag when gains drop or rebound on restoration. Let zeroing finish before pushing and release the tool before the trial ends.

```powershell
python scripts/stage13_admittance.py --run --soft-servos --seconds 10
```

`--run --soft-j1` temporarily sets only J1 P/D to 8/24 and requires J1 P/D/I of 16/32/0 and lock 1. It cannot be combined with `--soft-servos`. `--run --soft-servos` changes all five axes. It requires P/D/I of 16/32/0 and [STS lock](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) 1 on all five axes. It requests P/D of 10/26 on J2 and J3 and 8/24 elsewhere. I and the lock remain unchanged. Estimated stiffness scales with P and the requested sampling interval is 10 ms. The program attempts to restore and verify each axis on exit. If disconnected or forcibly terminated, support the arm, cycle power and verify gains before reuse.

**Velocity assistance and experimental base damping**

An alpha-beta observer combines position with signed speed from address 58 using the measured sample interval. The program reads phase bit 2 at address 18 per axis and smooths quantized samples including zeros. Assistance requires motion in the direction of joint assistance and adds at most half its magnitude. `--velocity-gain` defaults to 0.2, accepts 0–0.35 and disables the extra term at zero. Velocity alone cannot initiate motion.

`--run --j1-damping` excludes both soft gain options. After five-axis position hold and tare, only J1 switches to torque setting 2, preserving register 48. The base has no active hold or commanded speed cap while guided by hand. J2–J5 retain position admittance and the 5° tracking guard. Position, speed and fault checks remain on all axes.

Support the unloaded arm and clear the base sweep. Stop base motion before exiting. The program attempts to align and verify the J1 target before restoring position hold. If restoration is unconfirmed, disconnected or interrupted, support the arm and check the mode and target before enabling or restarting.

### Stage 14 · Hardware impedance control

#### Run37 · Current PI + PWM

The [Run37 port](third_party/run37/README.md) combines five-axis impedance, current PI and PWM output. It uses the startup pose as equilibrium, local encoder offsets and the camera model. Offline replay matched all 161,400 recorded PWM commands. This checks the controller against the original model only.

```powershell
python scripts/stage14_current_pwm.py --profile run37
```

For first-time setup, use `--capture-config` to create `config/local/current_pwm.json`. The command above is read-only. Before adding `--run`, verify drive polarity and current feedback, support the unloaded arm and prepare an independent power cutoff. Start in position mode with torque disabled. **Exit disables torque and the arm can drop.**

`--seconds` accepts 0.1–200 s and defaults to 2 s. After a stable unloaded trial, supervised pushing with `--run --push` raises the speed trip threshold from 26°/s to 40°/s after one second, including the return stroke. Stop if the arm moves unexpectedly.

#### Position control · XYZ and joint impedance

The camera model and `config/local/movej.json` are reused. The stationary startup XYZ is the fixed equilibrium. Release after a gentle push to observe the return. Read-only preview requires five enabled, stationary joints. The second command enables the arm and writes position targets. Support the unloaded arm, clear the return path and keep independent power cutoff available.

```powershell
python scripts/stage14_impedance.py --seconds 5
python scripts/stage14_impedance.py --run --seconds 10
```

**Optional joint impedance.** The default `--profile xyz` retains Stage 8 behavior. `--profile joint` independently implements ideas from [huowangque’s run37 design](https://github.com/huowangque/so101-impedance-control/blob/main/docs/control.md). Five joint springs yield during outward motion. Damping decreases mid-return and recovers near center. A virtual tip correction of up to 0.2 N applies only after retreat from peak displacement. This script sends position targets. XYZ gains and the 3 N virtual limit apply only to `xyz`. The 0.2 N bound applies only to the correction term. Neither limits actual contact force. After oscillations, check read-only feedback and stability before any brief unloaded trial.

```powershell
python scripts/stage14_impedance.py --profile joint --seconds 5
python scripts/stage14_impedance.py --profile joint --run --seconds 5
```

Stage 8 supplies spring, damping and nullspace posture terms. Defaults are `--stiffness 40 40 50` in N/m and `--damping 8 8 10` in N·s/m. `--servo-stiffness` estimates each servo at 16 N·m/rad. The torque request including gravity change becomes an extra position offset of at most 2°. The 3 N cap applies only to virtual force. Actual contact force is neither measured nor bounded by it. Friction, stiffness error and quantization can leave a residual offset. Travel relative to startup is unrestricted. Leave the full return path clear. Exit leaves the last target active.

Holding still no longer triggers extra return assistance. Four vertical reversals of at least 2 mm each within two seconds stop further commands. Servos may continue holding the last target. Repeated manual pushes can also trigger this guard.

### Stage 15 · Hardware velocity QP

The first command opens the QP workbench. Set joint angles or play up to five saved points in order. Saving or clearing points affects Stage 11 too. Choose MoveJ with four time laws or MoveL with optional orientation planning. Simulation and hardware both track the planned reference through velocity QP. The second command reads the hardware starting pose and previews the original sine demo.

```powershell
python scripts/stage15_qp_velocity.py
python scripts/stage15_qp_velocity.py --demo
```

Hardware execution replans from feedback and automatically enables position control after preflight. Support the unloaded arm and keep the path clear. The custom ±30 mm per-axis tracking window follows the reference. Joint speed is capped at 25°/s or the configured limit, whichever is lower. No extra joint margin is applied. Reference and desired Cartesian speeds are capped at 50 and 60 mm/s respectively. Sequences last up to 60 s. Stop leaves the last target active. Orientation is a planning constraint and a tracking objective. Tested with a simulated bus only.

### Stage 16 · Hardware linear MPC

```powershell
python scripts/stage16_linear_mpc.py
```

Use the Stage 15 point editor to choose MoveJ or MoveL, then run **MPC simulation**. The five saved points are shared with Stages 11 and 15. Stage 16 tracks the planned joint path, including the IK solution for MoveL. Stage 10’s velocity MPC looks 20 steps ahead at 20 ms per step and applies only the first increment. Each accepted feedback sample advances one step, so serial latency can extend execution.

The camera model and `config/local/movej.json` supply kinematics and calibration. Joint speed is limited to the lower of 25°/s and the configured value. Reference speed is capped at 50 mm/s. The controller checks a ±30 mm tracking window on each Cartesian axis, a 5° joint following limit and a 40 ms cycle timeout. Hardware execution replans from measured angles and **enables motion automatically after preflight**. Support the unloaded arm, clear the path and keep an independent power cutoff available. Stopping can leave the last position target active. Verified with a simulated bus only.

### Servo feedback analysis

For servo measurements, configure the port and motor IDs in the [LeRobot collector](scripts/stage6_collect_servo_feedback.py). Calibrate the [encoder mapping](config/hardware_mapping.py) for your arm, then set `CSV_PATH` in the [analysis script](scripts/stage6_analyze_hardware_feedback.py) to compare current and load readings with estimated gravity torque. Use hardware-specific limits for physical experiments.

## Verification

```powershell
pytest tests -q
```

The [test suite](tests/) covers kinematics, planning, dynamics, gravity compensation, admittance, impedance, velocity QP, linear MPC and MoveJ and MoveL on a simulated bus. **199 tests passed** on 2026-12-18. The Stage 10 run above checks the MPC integration separately.

---

Robot model and meshes by [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100). The banner shows the model rendered in MuJoCo.

