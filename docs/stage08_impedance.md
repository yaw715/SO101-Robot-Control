[课程目录](README.md)　 /　仿真控制　 /　08

# 08　阻抗控制

**同样是轻推末端，怎样让它回到一个指定的平衡位置？**

## 从位移生成恢复力

固定参考位置 $x_0$ 时，虚拟弹簧和阻尼器在任务空间产生力，再通过雅可比转置映射到关节。

$$
F_c=K(x_0-x)-D\dot x,\qquad
\tau=J_v^T F_c+h(q,\dot q)+\tau_{null}
$$

$J_v^T$ 来自功率关系 $F^T J_v\dot q=\tau^T\dot q$。偏置项补偿重力等影响。零空间项用于调节姿态。使用阻尼投影时两种任务仍可能相互影响。

```powershell
python scripts/stage8_impedance_basic_demo.py
python scripts/stage8_mujoco_impedance.py
```

脚本在 `scene_impedance.xml` 中通过 `mj_applyFT` 施加 X 向外力，约 1 s 开始平滑增加，2.5 s 开始撤除。默认 X 刚度为 40 N/m，峰值外力 2 N。理想静态位移为 50 mm，而脚本另设 `MAX_DISPLACEMENT = 0.04`。请一并检查限幅、动态响应和测得的位移。

## 怎样判断控制效果

比较外力、恢复力、最大偏移和回程过冲。相同外力下，增大刚度通常减小静差。阻尼影响回程速度与振荡。可切换 `BIAS_SOURCE` 的 `pinocchio` 与 `mujoco`，记录偏置差和回程变化。

**与导纳的区别**　上一讲用力生成运动目标，这里用运动误差生成力矩。真机的两种执行接口见 [阶段 14](stage14_hardware_impedance.md)。

## 源码入口

[`stage8_impedance_basic_demo.py`](../scripts/stage8_impedance_basic_demo.py) · [`stage8_mujoco_impedance.py`](../scripts/stage8_mujoco_impedance.py) · [`impedance.py`](../src/so101/control/impedance.py) · [`torque_control.py`](../src/so101/control/torque_control.py)

---

[← 导纳控制](stage07_admittance.md)　 ·　[课程目录](README.md)　 ·　[速度级二次规划 →](stage09_velocity_qp.md)
