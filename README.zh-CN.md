<p align="center">
  <a href="README.md">English</a> &nbsp; / &nbsp; <strong>简体中文</strong> &nbsp; / &nbsp; <a href="README.ja.md">日本語</a>
</p>
第一条命令打开 QP 工作台。拖动关节滑块设置目标，或按编号连续执行最多五个点位。保存与清除会同步影响 Stage 11。MoveJ 可选四种规划算法，MoveL 可选姿态约束。仿真和真机均通过速度级 QP 跟踪参考轨迹。第二条命令从真机只读起点，预演原双正弦示例。
![SO-101 Robot Control — Pinocchio × MuJoCo](assets/readme/so101.png)

<p align="center">
  <a href="#start">快速开始</a> &nbsp; · &nbsp;
  <a href="#experiments">实验索引</a> &nbsp; · &nbsp;
  <a href="#scenes">控制场景</a> &nbsp; · &nbsp;
  <a href="#mpc">线性 MPC 实测结果</a> &nbsp; · &nbsp;
  <a href="#hardware">实机反馈</a>
</p>

**SO-101 Robot Control** 用一组 Python 实验串起 SO-101 机械臂的建模、规划与控制。先用 Pinocchio 计算运动学和动力学，再用 MuJoCo 执行控制指令，对照参考轨迹分析误差。实验控制五个机械臂关节，夹爪单独建模。

<a name="start"></a>

## 快速开始

以下步骤基于 **Windows 11、PowerShell 和 Miniconda**，仿真无需连接实体机械臂。克隆后，在项目根目录运行后续命令。

```powershell
git clone https://github.com/yaw715/SO101-Robot-Control.git
cd SO101-Robot-Control
conda create -n so101_robotics -c conda-forge --strict-channel-priority python=3.12 pinocchio=4.1.0 numpy scipy matplotlib pandas pytest tk pip -y
conda activate so101_robotics
python -m pip install mujoco==4.1.0 osqp==1.1.3
```

项目从 `third_party/SO-ARM100/Simulation/SO101/` 直接加载 XML、URDF 和 `assets/` 网格。文件齐全时，安装依赖后即可运行。若当前版本缺少文件，请参见[补齐模型文件](#recovery)。

**运行交互式轨迹演示**

```powershell
python scripts/stage3_mujoco_playback_all.py
```

选择规划算法，用滑块设置五个目标关节角度，点击 **执行**。点击 **复位** 后，机械臂回到起点并保留目标值。切换算法，重放同一段运动，就能观察不同的起停过程。

<a name="experiments"></a>

## 实验索引

各 MuJoCo 脚本会自动选择对应的[场景](#scenes)，从项目根目录运行即可。

| 阶段 | 实验内容 | 脚本入口 |
| :---: | :--- | :--- |
| 01 | 对照两个模型的末端位置与姿态 | [URDF ↔ MJCF](scripts/check_model_consistency.py) |
| 02 | 用有限差分校验雅可比矩阵，求解逆运动学 | [FK · Jacobian](scripts/stage2_test_kinematics.py) · [IK](scripts/stage4_pose_ik_demo.py) |
| 03 | 比较三次、五次多项式、梯形速度和 S 曲线 | [轨迹曲线](scripts/stage3_trajectory_demo.py) · [MuJoCo](scripts/stage3_mujoco_playback_all.py) |
| 04 | 规划关节运动和笛卡尔直线运动，支持姿态插值 | [MoveJ](scripts/stage4_movej_demo.py) · [MoveL](scripts/stage4_movel_demo.py) · [MoveL + 姿态](scripts/stage4_movel_pose_demo.py) |
| 05 | 跟踪 MoveJ 轨迹，对比质量矩阵、重力项和非线性项 | [位置跟踪](scripts/stage5_position_tracking.py) · [动力学](scripts/stage5_dynamics_compare.py) |
| 06 | 计算重力矩，测试扰动下的重力补偿 | [重力矩](scripts/stage6_gravity_torque_demo.py) · [MuJoCo](scripts/stage6_mujoco_gravity_comp.py) |
| 07 | 导纳控制将滤波后的外力转换为运动参考 | [基础模型](scripts/stage7_admittance_basic_demo.py) · [MuJoCo](scripts/stage7_mujoco_admittance.py) |
| 08 | 阻抗控制将笛卡尔空间恢复力映射为关节力矩 | [基础模型](scripts/stage8_impedance_basic_demo.py) · [MuJoCo](scripts/stage8_mujoco_impedance.py) |
| 09 | 在关节和工作空间约束下跟踪 XY 平面李萨如曲线 | [速度级 QP](scripts/stage9_mujoco_qp_velocity.py) |
| 10 | 滚动优化未来关节速度，跟踪五次多项式轨迹 | [线性 MPC](scripts/stage10_mujoco_linear_mpc.py) |
| 11 | 预览、仿真和执行 MoveJ（四种规划算法）或 MoveL（末端直线） | [MoveJ / MoveL GUI](#hardware) |
| 12 | 位置环近似重力补偿与手动拖动 | [CLI](scripts/stage12_gravity_comp.py) |
| 13 | 通过位置反馈估算末端外力，实现三维导纳控制 | [CLI](scripts/stage13_admittance.py) |
| 14 | 真机阻抗控制 | [XYZ · Joint](scripts/stage14_impedance.py) · [PWM](scripts/stage14_current_pwm.py) |
| 15 | 真机速度级 QP 轨迹跟踪 | [QP](scripts/stage15_qp_velocity.py) |
| 16 | 真机线性 MPC 轨迹跟踪 | [MPC](scripts/stage16_linear_mpc.py) |

**源码导航** · [运动学](src/so101/model/pinocchio_model.py) → [轨迹规划](src/so101/planning/) → [运动规划](src/so101/motion/motion_planner.py) → [动力学](src/so101/dynamics/) → [控制器](src/so101/control/)

[关节顺序](config/robot_config.py)为 `shoulder_pan` → `shoulder_lift` → `elbow_flex` → `wrist_flex` → `wrist_roll`。[演示参数](config/motion_limits.py)采用弧度、米和秒。

<a name="scenes"></a>

## 控制场景

阶段 01～05 使用基础模型。阶段 06～10 使用 `so101_new_calib_camera.urdf`，对应的 MuJoCo 模型也包含腕部相机和支架。请保留场景 XML、场景引用的机械臂 XML 和 `assets/` 目录之间的相对路径。

| 阶段 | 场景文件 | 控制方式 |
| :---: | :--- | :--- |
| 01–05 | `scene.xml` | 基础模型，用于轨迹回放与位置跟踪 |
| 06 | `scene_gravity_comp.xml` | 关节电机力矩控制，补偿重力 |
| 07 · 09 · 10 | `scene_admittance.xml` | 关节位置控制 |
| 08 | `scene_impedance.xml` | 关节力矩控制，在 `ee_site` 施加外力 |

<a name="recovery"></a>

<details>
<summary><strong>补齐模型文件 · PowerShell</strong></summary>

仅在缺少模型文件时使用。在项目根目录运行以下命令，从指定版本的 [SO-101 模型](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) 补齐缺失的文件，并生成缺少的控制场景。已有文件会保留。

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

## 线性 MPC 实测结果

五关节跟踪实验直接使用 `scene_admittance.xml`。[参考轨迹](src/so101/control/mpc/reference.py)从零位出发，4 秒内到达 **[20°、−15°、25°、−20°、15°]**，再保持 1 秒。[控制器](src/so101/control/mpc/linear_velocity_mpc.py)每 20 ms 优化未来 0.4 秒内的 20 步关节速度，每次只执行第一步。

```powershell
python scripts/stage10_mujoco_linear_mpc.py --headless
```

去掉 `--headless` 可观看仿真。每次运行会在 `data/stage10/linear_mpc/` 写入 `linear_mpc_log.csv`、`metrics.json` 和两张图。对比多次实验时，可用 `--output-dir` 分别保存。

![五秒内的关节角度与跟踪误差绝对值](assets/readme/linear-mpc.png)

左图为仿真中的实际关节角度。右图用对数纵轴显示跟踪误差，便于观察目标姿态保持阶段的微小变化。阴影从第 4 秒开始。

| 指标 | 本次仿真 |
| :--- | ---: |
| 所有关节的最大绝对误差 | 0.0484° |
| 五个关节中最大的均方根误差 | 0.00351° |
| OSQP 平均求解时间 | 0.129 ms |
| 单次 `mpc.solve()` 平均耗时 | 1.619 ms |
| 求解器报告的最大约束违反量 | 0 |

数据来自一次本地仿真的 250 个采样点。峰值误差和最大均方根误差均出现在 `shoulder_lift`。耗时与运行环境有关，统计范围不含窗口刷新。

另有实验性的[非线性运动学 MPC](src/so101/control/mpc/nonlinear_kinematic_mpc.py)，需要 CasADi 和自行提供的符号正运动学函数。阶段 10 的示例使用 OSQP 求解线性 MPC。

<a name="hardware"></a>

## MoveJ / MoveL 工作台与实机反馈

```powershell
python -m pip install PySide6
python scripts/stage11_motion_workbench.py
```

[工作台](scripts/stage11_motion_workbench.py)内嵌 MuJoCo。拖动五个滑块或输入角度即可预览目标，选择 S 曲线、梯形速度、三次或五次多项式后点击 **仅仿真执行**。回放从零位或最近同步的实测位置开始，青色轨迹显示末端路径。此过程不访问串口。

**选择运动模式**

在模型上方切换 **MoveJ** 和 **MoveL**。MoveJ 以五个关节角为目标。MoveL 从滑块或已存点位计算目标位姿，使用 S 曲线沿直线移动，默认仅约束 XYZ。勾选 **约束末端姿态** 后，每段还会从起始姿态插值到目标姿态。五轴机械臂可能无法满足整段位姿约束，规划失败时不会自动改为仅约束 XYZ。

完整位姿 MoveL 的逐点 IK 和最终路径检查均采用 1 mm 位置容差和 2.5° 姿态容差。

仅约束 XYZ 时，逆解会在关节距限位不足 10° 时降低向限位方向的运动权重。若求解失败，提示会标出直线采样序号及距限位不足 1° 的关节。

**保存与连续执行点位**

调好关节角后选择 1–5 号槽位，点击 **保存目标** 或 **覆盖目标**。点位保存在本机 `config/local/movej_points.json`，下次启动自动载入。点击点位只预览目标，手动调节关节也会切回单点模式。

勾选 **按编号连续执行**，点击 **连续仿真执行** 或 **真机连续执行**，即可按编号升序逐点运行一遍，跳过空位。每段使用同一种规划算法，到位后再开始下一段。运行中点击停止可中止剩余动作。

### 接入五轴 STS3215

```powershell
python -m pip install "lerobot[feetech]==0.7.1"
New-Item -ItemType Directory -Force config/local
if (!(Test-Path config/local/movej.json)) {
    Copy-Item config/movej.example.json config/local/movej.json
}
```

按上文的关节顺序编辑[模板](config/movej.example.json)的本机副本 `config/local/movej.json`，填好后重启。该文件由 Git 忽略。未标定时，**读取真机位置** 可按默认 ID 1～5 读取原始计数，真机执行按钮禁用。

| 配置项 | 含义 |
| --- | --- |
| `port`、`motor_ids` | 本机串口与五个舵机 ID，排除夹爪 |
| `reference_counts`、`reference_deg` | 同一已知姿态下的编码器计数与模型关节角度（度） |
| `signs` | 计数增加时关节角增大填 1，减小填 −1 |
| `min_counts`、`max_counts` | 实测可用单圈范围，端点距参考位均须小于 2048 个计数，不跨零 |
| `velocity_deg_s`、`acceleration_deg_s2`、`jerk_deg_s3` | 实机各轴规划限值，单位分别为 °/s、°/s²、°/s³。理想梯形速度在切换点无有限加加速度 |

先读取真机位置，核对姿态并仿真。单击 **真机执行** 后，[通信层](src/so101/hardware/movej.py)重新读取起点，检查通过即使能并运动，无二次弹窗。名义周期为 20 ms。若下一点相对实测位置的偏差将超过 5°，五轴同步等待，最长 0.5 秒。等待超时或实测位置与上一条已发指令偏差超过 5° 时中止。最后一帧发出后最多等待 4 秒。五轴须连续 0.1 秒报告停止，且与实际下发的编码器目标偏差均在 `goal_tolerance_deg` 以内。默认值为 1°，适用于单点和连续执行的所有点位（含终点）。

**停止真机运动** 会中止轨迹并尝试保持实测位置。退出时保留扭矩。通信中断时软件无法保证停机，请确保可直接切断驱动电源。仿真采用运动学回放，不检查碰撞。

### Stage 12 · 位置环重力辅助

```powershell
python -m pip install pyserial
python scripts/stage12_gravity_comp.py --once
python scripts/stage12_gravity_comp.py --offline-deg 0 -20 40 -20 0
```

沿用 `config/local/movej.json` 的串口、ID 和标定参数，通过 [FT-SCS 读指令](https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/) 直接读取型号、固件、模式、使能和位置，无需 LeRobot。去掉 `--once` 可连续打印，按 Ctrl+C 退出。离线命令不访问串口。

与阶段 6 共用 `so101_new_calib_camera.urdf`，含 20 g 支架和 15 g 相机，夹爪按 0 rad 计算。默认只读。加上 **`--run` 会使能五轴并写入位置目标**。先关闭工作台、托稳空载机械臂、留出运动空间，确保能直接断电。确认读数与实际姿态一致后再短时试运行。

```powershell
python scripts/stage12_gravity_comp.py --run --seconds 10
```

等到显示“可拖动”再轻推，逐轴超过 0.8° 开始跟随，停稳约 0.25 秒后保持新参考。单次连续拖动超过 30° 会停止跟随，长距离请分段停稳。去掉 `--seconds 10` 可持续运行。Ctrl+C 或超时只停止发送，舵机保留最后的目标和使能状态，通信中断时无法保证保持。

根据 [STS 内存表](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) 使用位置模式。补偿偏置为 `gain × g(q) / K`，并结合停稳时的位置偏差修正。默认 `--gain 0.6`、`--max-offset 2`（度）、`--deadband 0.8`（度）。`--stiffness 16 16 16 16 16` 为 J1–J5 等效刚度初估（N·m/rad），没有经过实机标定，不会写入 PID。若有漂移或振荡，先托稳、停止，再降低补偿比例。

### Stage 13 · 无力传感器导纳控制

沿用阶段 12 的相机版模型、五轴标定和 FT-SCS 原生串口。请先关闭其他串口程序。机械臂已使能且静止时，先只读观察基座坐标系 XYZ 的估计外力。调零时不要对末端施力。

```powershell
python scripts/stage13_admittance.py --seconds 5
```

**下条命令会使能五轴并写入位置目标。** 首次试验请空载，清空周围空间并准备好独立断电手段。等待“导纳已启动”后轻推末端，松手后观察是否减速停留。Ctrl+C 或计时结束将停止发送，保留最后目标与使能状态。出现漂移或振荡时请停止试验，通信异常时软件无法保证停机。

```powershell
python scripts/stage13_admittance.py --run --seconds 10
```

[控制器](src/so101/control/arm_admittance.py) 根据位置环静差、重力模型和雅可比估算外力。摩擦、时延、惯性和非末端接触会影响估计，不能将读数用于测力或碰撞保护。默认虚拟质量 0.35 kg、阻尼 5 N·s/m、虚拟刚度为零。默认参考速度上限为 120 mm/s。`--stiffness` 为五轴等效刚度估计，默认各 16 N·m/rad。若静止读数接近 `--deadband`（默认 0.16 N），先重新调零或增大死区。去掉 `--seconds` 可持续运行。 松手和换向时沿用导纳模型的自然阻尼。

`--j1-follow 45` 单独调节底座辅助增益。超过 20/s 时，J1 死区从 0.13° 降至 0.09°。`--j1-follow 18` 可恢复原响应。`--follow 18` 控制 J2～J5，死区为 0.13°。`--follow 0` 关闭全部关节辅助。外力死区仅影响 XYZ 导纳。终端单独显示 J1 偏转。若推动时编码器没有变化，程序无法识别推力。 J1 死区外前 0.2° 使用小偏转增益，后续增量增益最高 30/s。J2～J4 的补偿后偏转连续 0.24 秒均不超过 0.4° 时，暂停这三轴的残差输入，按自然阻尼减速。新的偏转可恢复响应。持续轻推也可能被当作静差，较大偏差仍可能引起下滑。

Stage 13 可连续拖动，参考轨迹不再受起点半径限制。请为连续运动和可能累积的漂移预留空间。`--speed-mm-s` 最大可设为 200 mm/s。硬件限位、标定限位和 5° 跟踪误差保护仍然有效。 运行时终端显示当前参考速度，以及上次刷新以来触及末端速度、关节速度、关节加速度上限的控制帧占比。同一帧可能触及多项限制。 `config/local/movej.json` 中的 `admittance_velocity_deg_s` 和 `admittance_acceleration_deg_s2` 为可选的五轴数组，仅供 Stage 13 使用。未填写的数组沿用通用配置。程序上限分别为 40°/s 和 120°/s²。

**可选的舵机柔顺档**

若起推阻力大，可在空载、清空工作区且可随时托稳和切断电源的条件下短时试用。降低增益可能造成下垂，恢复时也可能回弹。请在施力前等调零完成，结束前先松手并让机械臂停稳。

```powershell
python scripts/stage13_admittance.py --run --soft-servos --seconds 10
```

`--run --soft-j1` 仅临时将 J1 的 P/D 改为 8/24，其余四轴不写入。要求 J1 原 P/D/I 为 16/32/0 且保存锁为 1。不能与 `--soft-servos` 同用。`--run --soft-servos` 调整五轴增益。启动要求五轴 P/D/I 为 16/32/0，且 [STS 保存锁](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) 为 1。J2、J3 的 P/D 改为 10/26，其他轴改为 8/24。I 和锁保持不变。按 P 比例估算新刚度，目标采样间隔为 10 ms。退出时逐轴尝试恢复并回读原值。断线或强制结束可能导致恢复失败，请托稳机械臂，断电重启后核对增益再继续。

**速度辅助和 J1 阻尼实验**

α-β 观测器按实际采样周期融合位置和速度。程序按轴读取相位寄存器 18 的 BIT2，解码地址 58 的带方向速度，平滑包括零在内的量化值。仅当观测速度和关节辅助同向时，才附加速度辅助，最多为该轴原辅助量的一半。`--velocity-gain` 默认 0.2，范围 0～0.35，设为 0 可关闭。速度不能单独触发运动。

`--run --j1-damping` 仅用于底座实验，与两个柔顺档互斥。五轴位置保持并调零后，仅 J1 的扭矩开关切到 2，保留地址 48 的原限制。J1 不再主动保持位置，手推速度不受参考限速约束。J2～J5 继续位置导纳及 5° 跟踪保护。全轴仍检查位置、速度和报警。

首次实验请空载并托稳，清空底座旋转范围。退出前先让底座静止。退出时程序尝试对齐 J1 实测角，回读确认后恢复位置环。若未确认恢复、断线或强制退出，托稳机械臂并核对模式和目标，勿直接使能或重跑。

### Stage 14 · 真机阻抗控制

#### Run37 · Current PI + PWM

[Run37 移植版](third_party/run37/README.md) 将五轴阻抗外环、电流 PI 内环和 PWM 输出串联，以启动姿态为平衡点，使用本机编码器偏移和带相机模型。使用上游原模型离线回放时，161,400 条 PWM 指令全部匹配。

```powershell
python scripts/stage14_current_pwm.py --profile run37
```

首次部署时用 `--capture-config` 创建 `config/local/current_pwm.json`。上面的命令只读检查偏移并估算保持电流。添加 `--run` 前，先核实驱动方向与电流反馈，空载支撑机械臂并准备独立断电手段。启动时五轴应处于断使能的位置模式。**退出时会断使能，机械臂可能下落。**

`--seconds` 默认 2 秒，可设为 0.1–200 秒。确认空载稳定后，有人手推实验可用 `--run --push`。首秒速度停机阈值为 26°/s，之后为 40°/s，松手回程也适用。未触碰时若出现异常运动，请停机排查。

#### 位置控制 · XYZ 与关节阻抗

沿用相机版模型和 `config/local/movej.json`。静止调零后的末端 XYZ 为固定平衡点。轻推后松手，控制器尝试回到该点。只读预览要求五轴已使能并静止。第二条命令会使能五轴并发送位置目标，请空载、清空回弹路径、托稳并准备好独立断电。

```powershell
python scripts/stage14_impedance.py --seconds 5
python scripts/stage14_impedance.py --run --seconds 10
```

**可选关节阻抗**。默认 `--profile xyz` 保留阶段 8 的末端阻抗。`--profile joint` 参考 [huowangque 的 run37 控制原理](https://github.com/huowangque/so101-impedance-control/blob/main/docs/control.md) 独立实现五轴非线性弹簧阻尼。推开时降低阻力，回程中段减小阻尼，接近中心时恢复制动。仅在末端已从峰值回撤后加入最多 0.2 N 的虚拟位置修正。该脚本通过位置环输出关节目标。XYZ 刚度、阻尼参数仅适用于 `xyz`。`joint` 下的 0.2 N 仅指修正项，3 N 限制仅用于 `xyz`，均不代表实际接触力。此前有振荡时先只读检查，确认静止稳定后才进行短时空载实验。

```powershell
python scripts/stage14_impedance.py --profile joint --seconds 5
python scripts/stage14_impedance.py --profile joint --run --seconds 5
```

复用阶段 8 的弹簧、阻尼和零空间姿态控制。`--stiffness 40 40 50` 单位 N/m，`--damping 8 8 10` 单位 N·s/m。`--servo-stiffness` 为五轴等效刚度估值，默认各 16 N·m/rad。计算力矩及相对重力变化换算为位置偏置，附加偏置最多 2°。3 N 仅限制虚拟力，不能测量或限制实际接触力。摩擦、刚度误差和编码器量化会造成回位残差。不再限制相对起点的位移和关节偏转，请为回弹预留完整路径。退出不会主动回零或卸力，舵机可能继续执行最后目标。

已移除停滞后自动增强回位的逻辑。保持不动不会再触发额外回拉。若末端 Z 轴在 2 秒内出现 4 次至少 2 mm 的反向移动，程序停止发送新目标，舵机仍可能保持最后指令。手动反复推拉也可能触发该保护。

### Stage 15 · 真机速度级 QP 轨迹跟踪

第一条命令打开 QP 工作台。拖动关节滑块设置目标，或按编号连续执行最多五个点位。保存与清除会同步影响 Stage 11。MoveJ 可选四种规划算法，MoveL 可选姿态约束。仿真和真机均通过速度级 QP 跟踪参考轨迹。第二条命令从真机只读起点，预演原双正弦示例。

```powershell
python scripts/stage15_qp_velocity.py
python scripts/stage15_qp_velocity.py --demo
```

真机执行会从实测起点重新规划，预演通过后自动使能。请空载托稳并清空路径。自定义轨迹的各轴 ±30 mm 跟踪窗口随参考点移动，关节速度取配置值与 25°/s 中较低者，关节限位不额外留裕量。末端参考轨迹限速 50 mm/s，期望速度上限 60 mm/s，整段含稳定时间最多 60 秒。姿态约束用于 MoveL 规划，QP 将其关节解作为跟踪目标。停止后可能保持最后指令。目前仅通过模拟总线验证。

### Stage 16 · 真机线性 MPC 轨迹跟踪

```powershell
python scripts/stage16_linear_mpc.py
```

选择 MoveJ 或 MoveL，设置目标后先点击 **MPC 仿真**。五个点位与 Stage 11、15 共享。MPC 跟踪规划后的关节轨迹，MoveL 使用逆解生成的关节序列。沿用 Stage 10 的线性速度模型，每步 20 ms，向前预测 20 步，仅执行第一步。每次有效反馈推进一步，串口延迟可能延长实际运行时间。

使用带相机模型和 `config/local/movej.json`。关节速度取配置值与 25°/s 中较小者，末端参考轨迹限速 50 mm/s。保留各轴 ±30 mm 末端跟踪窗口、5° 关节跟踪误差和 40 ms 周期超时检查。点击 **MPC 真机执行** 会从实测位置重新规划，预演通过后自动使能并运动。请空载托稳、清空路径并准备独立断电手段。停止后可能保持最后位置指令。目前仅通过模拟总线验证。

### 舵机反馈分析

采集舵机数据前，先在 [LeRobot 采集脚本](scripts/stage6_collect_servo_feedback.py)中设置串口和电机 ID，按实机标定[编码器映射](config/hardware_mapping.py)。随后在[分析脚本](scripts/stage6_analyze_hardware_feedback.py)中设置 `CSV_PATH`，对照电流、负载读数与模型估计的重力矩。仿真限值仅用于演示，实机参数需单独确认。

## 验证与测试

```powershell
pytest tests -q
```

[测试集](tests/)覆盖运动学、规划、动力学、重力补偿、导纳、阻抗、速度级 QP、线性 MPC 和模拟总线 MoveJ 与 MoveL。2026-12-18 验证时 **199 项测试全部通过**。MPC 集成通过上面的阶段 10 仿真单独验证。

---

机器人模型与网格来自 [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)。页首图片使用 MuJoCo 渲染。
