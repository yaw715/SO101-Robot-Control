[课程目录](README.md)　 /　仿真控制　 /　09

# 09　速度级二次规划

**希望末端沿曲线运动，但某个关节已经接近极限，该让哪一项让步？**

## 先画出目标

```powershell
python scripts/stage9_mujoco_qp_velocity.py
```

从初始末端位置叠加双正弦。以秒为时间单位，下式给出毫米位移。

$$
\Delta x=15\sin(2\pi\cdot0.2t),\quad
\Delta y=10\sin(2\pi\cdot0.15t),\quad
\Delta z=0
$$

10 秒内 X 走两周期，Y 走一个半周期。末端参考回到原点，此时 Y 方向速度与初始相反。要让位置和速度一起重复，需要 20 秒。

## 每次只解一个速度向量

令 $v$ 为下一步关节速度。代价函数同时惩罚末端速度误差、偏离参考姿态的趋势以及速度变化。

$$
\min_v\ \|J_vv-\dot x_d\|_W^2+\alpha\|v-v_{post}\|^2+\beta\|v-v_{prev}\|^2+\epsilon\|v\|^2
$$

参考速度叠加位置反馈，限幅至 40 mm/s，再按雅可比最小奇异值缩放。求解器把速度、加速度、下一步位置、制动距离和线性化工作区写成不等式。跟踪是可让步的目标，约束若相互冲突则可能无解。

**动手验证**　只改变 `MAX_TASK_SPEED`，比较参考与实际 XY、最小奇异值和求解时间。若日志出现 `Polishing not needed`，表示 OSQP 未找到需要进一步精修的活跃约束。是否成功仍要看求解状态与约束违反量。

## 源码入口

[`stage9_mujoco_qp_velocity.py`](../scripts/stage9_mujoco_qp_velocity.py) · [`velocity_qp.py`](../src/so101/control/qp/velocity_qp.py) · [`qp_solver.py`](../src/so101/control/qp/qp_solver.py)

---

[← 阻抗控制](stage08_impedance.md)　 ·　[课程目录](README.md)　 ·　[线性模型预测控制 →](stage10_linear_mpc.md)
