[课程目录](README.md)　 /　优化与几何约束　 /　15

# 15　真机 QP 跟踪

**已经规划好 MoveJ 或 MoveL，为什么执行时还要再求一次 QP？**

## 把参考轨迹与实测反馈分开

[阶段 11](stage11_workbench.md) 给出要走的路径，[阶段 09](stage09_velocity_qp.md) 在当前构型上求受约束的关节速度。本阶段把两者接起来。每帧读取实测角度计算位置和雅可比，在上一次浮点指令上积分，然后才转换为编码器计数。这样小于一格的增量也能累积。

$$
\dot x_d=\dot x_{ref}+2(x_{ref}-x),\qquad q_{cmd,k+1}=q_{cmd,k}+\Delta t\,v_k
$$

纯 XYZ MoveL 把末端速度作为任务。MoveJ 和带姿态约束的 MoveL 还跟踪规划关节解，因此腕转等对位置影响很小的运动也能保留。临近奇异位形时降低任务速度。

## 运行工作台

第一条命令打开 QP 工作台。拖动关节滑块设置目标，或按编号连续执行最多五个点位。保存与清除会同步影响 Stage 11。MoveJ 可选四种规划算法，MoveL 可选姿态约束。仿真和真机均通过速度级 QP 跟踪参考轨迹。第二条命令从真机只读起点，预演原双正弦示例。

```powershell
python scripts/stage15_qp_velocity.py
python scripts/stage15_qp_velocity.py --demo
```

先完成 [真机准备](hardware.md)，再使用只读演示或执行按钮。**命令行的 `--run` 会驱动原双正弦示例**，与工作台中刚编辑的目标无关。

真机执行会从实测起点重新规划，预演通过后自动使能。请空载托稳并清空路径。自定义轨迹的各轴 ±30 mm 跟踪窗口随参考点移动，关节速度取配置值与 25°/s 中较低者，关节限位不额外留裕量。末端参考轨迹限速 50 mm/s，期望速度上限 60 mm/s，整段含稳定时间最多 60 秒。姿态约束用于 MoveL 规划，QP 将其关节解作为跟踪目标。停止后可能保持最后指令。目前仅通过模拟总线验证。

## 一次对照实验

在工作台保存两个相距较小的点位，分别用 MoveJ 和 MoveL 做 QP 仿真。记录时长、XYZ 跟踪误差和腕部动作。自定义轨迹按 50 mm/s 统一拉长时间，60 mm/s 是反馈修正后的期望速度上限，两者都不能代替实测速度。关节加加速度参与参考规划，在线 QP 直接约束速度和加速度。

**遇到中止**　优先读错误所处阶段。预演失败不会进入使能流程。反馈或求解周期超过 40 ms 会停止后续发送。若姿态接近奇异点，先调整起点。

## 源码入口

[`stage15_qp_velocity.py`](../scripts/stage15_qp_velocity.py) · [`stage15_qp_workbench.py`](../scripts/stage15_qp_workbench.py) · [`velocity_qp.py`](../src/so101/control/qp/velocity_qp.py) · [`position_loop.py`](../src/so101/hardware/position_loop.py)

---

[← 位置阻抗与电流闭环](stage14_hardware_impedance.md)　 ·　[课程目录](README.md)　 ·　[真机线性 MPC →](stage16_hardware_mpc.md)
