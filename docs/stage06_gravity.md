[课程目录](README.md)　 /　仿真控制　 /　06

# 06　重力补偿与扰动

**抵消重力以后，为什么推开机械臂，它仍不会自动回到原位？**

## 从力矩前馈开始

静止时的理论持位力矩为 $g(q)$。加入速度阻尼后，指令为

$$
\tau_{cmd}=g(q)-D\dot q.
$$

重力补偿抵消构型相关的重力项，阻尼耗散运动能量。这个公式没有指定回到哪个位置。固定平衡点需要额外的恢复项，见 [08 · 阻抗控制](stage08_impedance.md)。

```powershell
python scripts/stage6_gravity_torque_demo.py
python scripts/stage6_mujoco_gravity_comp.py
```

第一条用基础 URDF 查看重力矩。第二条配对带相机的 URDF 与 `scene_gravity_comp.xml`，先验证静态重力，再驱动关节电机。跨脚本比较数值时要把相机与支架质量计入。

## 用能量判断松手后的状态

设模型给出的补偿为 $\hat g$，令 $\Delta g=\hat g-g$。把控制律代入 [第 05 讲](stage05_dynamics.md)，得

$$
M\ddot q+c=-D\dot q+\Delta g+J_v^TF_{ext}.
$$

对动能 $T=\dot q^TM\dot q/2$ 求导。用速度二次项满足的恒等式 $\dot q^Tc=\dot q^T\dot M\dot q/2$ 消去构型变化带来的项，可得

$$
\dot T=-\dot q^TD\dot q+\dot q^T\Delta g+\dot x^TF_{ext}.
$$

理想补偿、无外力且阻尼正定时，运动消耗动能。任一静止姿态都满足方程，所以无法从动能降低推断它会回到起点。若采用单轴近似 $I\dot v+Dv=0$，松手瞬间速度为 $v_0$，则 $v=v_0e^{-Dt/I}$，此后还会走 $Iv_0/D$ 弧度。这给出了对照实验 B、C 的定量预测。

## 为什么漏掉一个支架会持续漂移

新增点质量 $m$ 的重力为 $ma_g$，作用点雅可比为 $J_p$。它给机构施加 $J_p^Tma_g$，因此需要额外前馈 $-J_p^Tma_g$。若质心到某水平轴的水平力臂为 0.12 m，增加 70 g 对应约 $0.07\times9.81\times0.12=0.0824$ N·m。这个例子只说明量级，真实支架应按模型的质量分布求和。

```powershell
python docs/motion_lab.py dynamics
python docs/motion_lab.py dynamics --camera
```

零位 J2 分别约为 −0.5386、−0.6207 N·m。用基础模型控制带相机机构，初始残差为正的 0.0821 N·m。初始加速度要由 $M^{-1}\Delta g$ 联合计算。位置变化后力臂也在变，不能把这个差值当作全工作区的常数。试着追加 `--deg 0 -20 40 -20 0`，比较 J2、J3 残差的比例。

## 三次对照

| 运行 | 在仿真脚本顶部调整 | 观察 |
| --- | --- | --- |
| A | 保持默认设置 | 无外扰时的姿态漂移 |
| B | `ENABLE_DISTURBANCE = True` | 2.0–2.2 s 的短脉冲结束后速度如何变化 |
| C | 保留外扰，令 `DAMPING_COEFFICIENTS = np.full(5, 0.05)` | 对比 B 的停稳时间和最终角度 |

若重力验证失败，先查相机模型配对、夹爪角和重力方向。降低检查精度会掩盖仿真和模型的不一致。

## 另一路实验

[舵机采集](../scripts/stage6_collect_servo_feedback.py) 与 [离线分析](../scripts/stage6_analyze_hardware_feedback.py) 是可选真机工具。先完成 [硬件配置](hardware.md)，再核对采集脚本的 `PORT`、`ARM_MOTORS`、[编码器映射](../config/hardware_mapping.py) 和分析脚本的 `CSV_PATH`。负载、电流原始值不能直接当作 N·m。

## 源码入口

[`stage6_gravity_torque_demo.py`](../scripts/stage6_gravity_torque_demo.py) · [`stage6_mujoco_gravity_comp.py`](../scripts/stage6_mujoco_gravity_comp.py) · [`pinocchio_dynamics.py`](../src/so101/dynamics/pinocchio_dynamics.py)

---

[← 质量矩阵与位置跟踪](stage05_dynamics.md)　 ·　[课程目录](README.md)　 ·　[导纳控制 →](stage07_admittance.md)
