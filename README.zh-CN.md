<p align="center"><a href="README.md">English</a> &nbsp; / &nbsp; <strong>简体中文</strong> &nbsp; / &nbsp; <a href="README.ja.md">日本語</a></p>

![SO-101 Robot Control · Pinocchio × MuJoCo](assets/readme/so101.png)

<p align="center">
  <a href="#start">快速开始</a> &nbsp; · &nbsp;
  <a href="#labs">学习路线</a> &nbsp; · &nbsp;
  <a href="docs/README.md">实验手册</a> &nbsp; · &nbsp;
  <a href="docs/hardware.md">真机标定</a>
</p>

# 用一台五轴机械臂，学懂从运动学到预测控制

同样的两个点，为什么 MoveJ 和 MoveL 走出的轨迹不同？轻推机械臂，怎样让它松手停留，或者自动回正？**SO-101 Robot Control** 把这些问题拆成 17 个 Python 实验。用 Pinocchio 建模，在 MuJoCo 中观察运动，再把控制器接到 STS3215 舵机。前十讲无需真机。

![J1 速度曲线、10 秒 XY 参考轨迹、固定尖端时肘部和腕部的相对运动](assets/readme/experiments.png)

<sub>J1 速度曲线、10 秒 XY 参考轨迹、固定尖端时肘部和腕部的相对运动　·　<a href="docs/figures.py">复现这三幅图 ↗</a></sub>

<a id="start"></a>

## 先让机械臂动起来

推荐 Windows PowerShell、Miniconda 与 Python 3.12。仓库已包含 SO-101 模型和网格文件。

```powershell
git clone https://github.com/yaw715/SO101-Robot-Control.git
cd SO101-Robot-Control
conda create -n so101_robotics -c conda-forge --strict-channel-priority python=3.12 pinocchio=4.1.0 numpy scipy matplotlib pandas pytest tk pip -y
conda activate so101_robotics
$env:PYTHONUTF8 = "1"
python -m pip install mujoco==4.1.0 osqp==1.1.3
python scripts/stage3_mujoco_playback_all.py
```

在面板选择一种规划方法，点击 **执行**。随后点击 **复位**，保留五个目标角，换一种方法再运行。观察起停动作，再回到上图比较两条速度曲线。

没有图形环境？运行 `python scripts/stage10_mujoco_linear_mpc.py --headless --no-plot`，按 [第 10 讲](docs/stage10_linear_mpc.md) 读取跟踪误差。

<a id="labs"></a>

## 学习路线

首次学习可按编号从 01 读到 17。已有控制基础，可以横向对照同一主题的仿真与实机实现。每个链接都指向一篇中文实验讲解，包含原理、命令、观察指标和源码入口。

| 主题 | 原理与仿真 | 工作台与真机 |
| :--- | :--- | :--- |
| **建模** | [01 URDF 与 MJCF](docs/stage01_models.md) · [02 运动学与逆解](docs/stage02_kinematics.md) | 离线实验 |
| **运动规划** | [03 四种时间律](docs/stage03_profiles.md) · [04 MoveJ 与 MoveL](docs/stage04_motion.md) | [11 点位工作台与标定](docs/stage11_workbench.md) |
| **动力学** | [05 惯量与位置跟踪](docs/stage05_dynamics.md) | 离线实验 |
| **重力补偿** | [06 重力矩与扰动](docs/stage06_gravity.md) | [12 位置环辅助](docs/stage12_gravity_assist.md) |
| **柔顺拖动** | [07 导纳控制](docs/stage07_admittance.md) | [13 无力传感器导纳](docs/stage13_hand_guiding.md) |
| **回弹控制** | [08 阻抗控制](docs/stage08_impedance.md) | [14 位置阻抗与电流闭环](docs/stage14_hardware_impedance.md) |
| **约束优化** | [09 速度级 QP](docs/stage09_velocity_qp.md) | [15 在线 QP 跟踪](docs/stage15_hardware_qp.md) |
| **预测控制** | [10 线性 MPC](docs/stage10_linear_mpc.md) | [16 滚动预测跟踪](docs/stage16_hardware_mpc.md) |
| **工具约束** | 综合实验 | [17 固定尖端 RCM](docs/stage17_rcm.md) |

## 试试固定尖端绕圈

安装 `PySide6` 后运行 `python scripts/stage17_rcm.py`，点击 **仅仿真 · 推荐起姿绕圈**。观察金色固定点，再追踪紫色肘部和蓝色腕部的路径。切换起姿后比较关节行程，就能理解为什么有时工具轴绕了一圈，整条手臂却几乎没动。

> [!WARNING]
> 接入实机前请先阅读 [标定与运行说明](docs/hardware.md)，核对编码器方向及限位。真机执行按钮可能直接使能。位置模式退出后可能继续保持，实验性 PWM 分支退出时会尝试断使能，请提供独立机械支撑。

**[环境与模型](docs/setup.md)**　·　[控制算法](src/so101/control/)　·　[测试集](tests/)　·　[Run37](third_party/run37/README.md)

---

### 致谢

机械臂模型与网格来自 [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)　·　电流闭环移植自 [huowangque / so101-impedance-control](https://github.com/huowangque/so101-impedance-control)　·　[许可与回放说明](third_party/run37/README.md)
