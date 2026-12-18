<p align="center"><strong>English</strong> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp; / &nbsp; <a href="README.ja.md">日本語</a></p>

# SO-101 Robot Arm Motion Control

![SO-101 Robot Arm Motion Control · Pinocchio × MuJoCo](assets/readme/so101.png)

<p align="center">
  <a href="#start">Quick start</a> &nbsp; · &nbsp;
  <a href="#labs">Learning path</a> &nbsp; · &nbsp;
  <a href="docs/README.md">Lab manual</a> &nbsp; · &nbsp;
  <a href="docs/hardware.md">Hardware setup</a>
</p>

What changes when a simulated torque becomes a servo position command? **SO-101 Robot Control** follows that question through 17 Python labs. Build a model in Pinocchio, watch it move in MuJoCo, then compare the same control ideas on STS3215 servos. The first ten labs run without hardware.

![J1 speed profiles, a 10-second XY reference, and elbow and wrist motion with the tool tip held fixed](assets/readme/experiments.png)

<sub>J1 speed profiles, a 10-second XY reference, and elbow and wrist motion with the tool tip held fixed　·　<a href="docs/figures.py">Reproduce these plots ↗</a></sub>

<a id="start"></a>

## Run your first experiment

Windows PowerShell · Miniconda · Python 3.12. The repository includes the SO-101 models and meshes.

```powershell
git clone https://github.com/yaw715/SO101-Robot-Control.git
cd SO101-Robot-Control
conda create -n so101_robotics -c conda-forge --strict-channel-priority python=3.12 pinocchio=4.1.0 numpy scipy matplotlib pandas pytest tk pip -y
conda activate so101_robotics
$env:PYTHONUTF8 = "1"
python -m pip install mujoco==4.1.0 osqp==1.1.3
python scripts/stage3_mujoco_playback_all.py
```

In the viewer, select a profile and press **执行** (Run). Press **复位** (Reset), keep the same five targets and try another profile. Watch how the arm starts and stops.

No display? Run the [linear MPC experiment](docs/stage10_linear_mpc.md) with `python scripts/stage10_mujoco_linear_mpc.py --headless --no-plot`.

<a id="labs"></a>

## Choose a learning path

Each link opens a chapter in the **Chinese lab manual** with the underlying equations, commands, source files and an experiment to try. The table pairs each simulation with its hardware counterpart.

| Topic | Simulation & theory | Hardware & workbench |
| :--- | :--- | :--- |
| **Modeling** | [01 URDF & MJCF](docs/stage01_models.md) · [02 Kinematics & IK](docs/stage02_kinematics.md) | Offline |
| **Motion planning** | [03 Four profiles](docs/stage03_profiles.md) · [04 MoveJ & MoveL](docs/stage04_motion.md) | [11 Point editor & calibration](docs/stage11_workbench.md) |
| **Dynamics** | [05 Inertia and tracking](docs/stage05_dynamics.md) | Offline |
| **Gravity** | [06 Gravity torques](docs/stage06_gravity.md) | [12 Gravity assistance](docs/stage12_gravity_assist.md) |
| **Compliance** | [07 Admittance](docs/stage07_admittance.md) | [13 Sensorless hand guiding](docs/stage13_hand_guiding.md) |
| **Restoring forces** | [08 Impedance](docs/stage08_impedance.md) | [14 Position & current loops](docs/stage14_hardware_impedance.md) |
| **Optimization** | [09 Velocity QP](docs/stage09_velocity_qp.md) | [15 Online QP tracking](docs/stage15_hardware_qp.md) |
| **Prediction** | [10 Linear MPC](docs/stage10_linear_mpc.md) | [16 Receding-horizon control](docs/stage16_hardware_mpc.md) |
| **Tool geometry** | Project | [17 Fixed-tip RCM](docs/stage17_rcm.md) |

## Try the fixed-tip experiment

Install `PySide6` and run `python scripts/stage17_rcm.py`. Choose **仅仿真 · 推荐起姿绕圈** to simulate one orbit. The gold point should stay still while the elbow and wrist trace separate paths. Compare their travel with the wrist roll to see why the starting pose matters.

> [!WARNING]
> Before moving a physical arm, read the [hardware guide](docs/hardware.md) and verify encoder directions and limits. Hardware buttons can enable motion immediately. Position control can keep holding after exit. The experimental PWM branch disables torque on exit, so support the arm independently.

**[Environment](docs/setup.md)**　·　[Control algorithms](src/so101/control/)　·　[Test suite](tests/)　·　[Run37](third_party/run37/README.md)

---

### Credits

Robot model and meshes from [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)　·　Current control adapted from [huowangque / so101-impedance-control](https://github.com/huowangque/so101-impedance-control)　·　[Attribution & replay](third_party/run37/README.md)

