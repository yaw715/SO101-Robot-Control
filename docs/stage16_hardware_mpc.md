[课程目录](README.md)　 /　优化与几何约束　 /　16

# 16　真机线性 MPC

**怎样让控制器在接近下一个点位之前就开始考虑减速？**

## 用整段参考填充预测窗口

[阶段 10](stage10_linear_mpc.md) 的速度积分模型现在接收实机关节角。先把工作台规划的多段路径拼到同一时间轴，再按 20 ms 采样 21 个位置。第一点是当前参考，后面 20 个位置和相邻差分得到的 20 个速度组成优化目标。末端超出轨迹长度的部分使用最终姿态补齐，此时参考速度自然归零。

$$
q_{k+j|k}=q_k+\Delta t\sum_{i=0}^{j-1}v_{k+i|k},\qquad j=1,\ldots,20
$$

相同的速度增量要同时满足从实测角出发的预测位置约束，以及从已发送目标出发的指令约束。两者有偏差时，单独约束前者可能让新目标越界。每次只采用第一个增量。

## 操作

```powershell
python scripts/stage16_linear_mpc.py
```

1. 从 [阶段 15](stage15_hardware_qp.md) 的共享点位选取一个短序列，保持相同的运动模式和起点。
2. 点击 **MPC 仿真**。查看青色末端轨迹、点位切换和 XYZ 误差。MoveL 先求逆解，MPC 在关节空间跟踪，因此还要检查直线偏差。
3. 实机前完成 [硬件准备](hardware.md)。点击 **MPC 真机执行** 会重新读取起点并预演，通过后自动使能。停止后可能保持最后目标。

## 对比 QP 和 MPC

| 观察量 | Stage 15 | Stage 16 |
| --- | --- | --- |
| 决策变量 | 当前 5 个关节速度 | 未来 20 步，共 100 个速度分量 |
| 参考 | 当前笛卡尔任务，可叠加关节任务 | 未来关节角、速度序列 |
| 推进方式 | 按反馈经过的时间 | 每次有效采样推进一步 |

名义预测时域为 0.4 s，串口延迟可能拉长实际运动时间。参考轨迹限速 50 mm/s，关节速度上限取配置与 25°/s 中较低者。±30 mm 工作窗口、5° 跟踪检查和 40 ms 超时仍有效。比较时同步记录峰值误差和实际用时。当前测试使用模拟总线。

## 源码入口

[`stage16_linear_mpc.py`](../scripts/stage16_linear_mpc.py) · [`stage15_qp_velocity.py`](../scripts/stage15_qp_velocity.py) · [`stage15_qp_workbench.py`](../scripts/stage15_qp_workbench.py) · [`linear_velocity_mpc.py`](../src/so101/control/mpc/linear_velocity_mpc.py)

---

[← 真机 QP 跟踪](stage15_hardware_qp.md)　 ·　[课程目录](README.md)　 ·　[固定尖端 RCM →](stage17_rcm.md)
