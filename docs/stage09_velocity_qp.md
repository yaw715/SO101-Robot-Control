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

## 从最小二乘到 OSQP 的矩阵

令 $J=J_v$，$b=\dot x_d$，$\|r\|_W^2=r^TWr$。第一项展开为 $v^TJ^TWJv-2b^TWJv+b^TWb$。去掉与 $v$ 无关的常量，把整个目标乘 $1/2$，写成 $\frac12v^TPv+c^Tv$。

$$
P=J^TWJ+(\alpha+\beta+\epsilon)I,\qquad
c=-J^TWb-\alpha v_{post}-\beta v_{prev}.
$$

若权重半正定且正则项为正，$P$ 正定，无约束解满足 $Pv=-c$。当 $W=I$、$\alpha=\beta=0$、$\epsilon=\lambda^2$ 时，正好得到 [第 02 讲](stage02_kinematics.md) 的阻尼最小二乘。加入 $\beta$ 会鼓励延续上一帧速度，加速度硬约束则明确规定最大改变量。两者的作用可以同时存在。

## 每一行约束的物理来源

记周期为 $h$，先看一个关节。令 $l,u$ 为含裕量的位置边界，$V,A$ 为速度和加速度上限。将下表每一行的下界取最大、上界取最小，就得到这一帧可选的速度区间。

| 条件 | 下界 | 上界 |
| --- | --- | --- |
| 额定速度 | $-V$ | $V$ |
| 速度连续性 | $v_{prev}-Ah$ | $v_{prev}+Ah$ |
| 下一位置 | $(l-q)/h$ | $(u-q)/h$ |
| 连续匀减速近似，轴在范围内 | $-\sqrt{2A(q-l)}$ | $\sqrt{2A(u-q)}$ |

最后一行来自刹停距离 $v^2/(2A)$，未计入通信延迟。若剩余 0.01 rad，$A=1$ rad/s²，制动上界约为 0.141 rad/s。若前速 0.20 rad/s、周期 0.02 s，减速后仍至少 0.18 rad/s，交集已空。调整跟踪权重无法消除这个冲突。

对笛卡尔工作区，用 $x_{next}\approx x+hJv$ 得 $(x_{min}-x)/h\le Jv\le(x_{max}-x)/h$。将这些行与单位矩阵堆叠成 $l_A\le Av\le u_A$。一条 XYZ 约束通常包含多个关节，因此逐轴裁剪可能破坏它。

## 为什么自由关节也要重算

以两个变量为例，最小化 $(v_1+v_2-1)^2+v_1^2+v_2^2$。无约束解都是 $1/3$。加上 $v_1\le0.1$ 后固定活跃边界，对 $v_2$ 求导得 $v_2=0.45$。直接裁剪会让 $v_2$ 留在 $1/3$。一般地，在活跃上界 $A_av=u_a$ 处，最优性要求 $Pv+c+A_a^T\mu=0$ 且 $\mu\ge0$。乘子表示约束对目标的影响。

```powershell
python docs/motion_lab.py optimization
```

实验单独指定 $h=0.02$ s、前速零、$A=1$ rad/s²、目标速度 $(20,10,0)$ mm/s。零位 J2 的无约束解约 0.134 rad/s，受限解为 0.020 rad/s。J5 的两组解都在界内，仍从 −0.00068 变为 −0.01128 rad/s。对照上面的二变量例子，解释变化来自哪一项。

## 源码入口

[`stage9_mujoco_qp_velocity.py`](../scripts/stage9_mujoco_qp_velocity.py) · [`velocity_qp.py`](../src/so101/control/qp/velocity_qp.py) · [`qp_solver.py`](../src/so101/control/qp/qp_solver.py)

---

[← 阻抗控制](stage08_impedance.md)　 ·　[课程目录](README.md)　 ·　[线性模型预测控制 →](stage10_linear_mpc.md)
