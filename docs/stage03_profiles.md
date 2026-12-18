[课程目录](README.md)　 /　模型与规划　 /　03

# 03　四种关节轨迹

**运动时间相同，起停更平顺的轨迹为什么可能需要更高的峰值速度？**

## 先看动画，再看导数

```powershell
python scripts/stage3_mujoco_playback_all.py
```

固定一组目标角，例如五轴依次为 `20, -15, 25, -20, 15` 度。选择一种方法，点击 **执行**，结束后点击 **复位**。保留目标切换方法。窗口中的时长来自规划结果。

```powershell
python scripts/stage3_trajectory_demo.py
```

第二个脚本打印各轴速度、加速度和时长，并绘制曲线。默认参数集中在 [motion_limits.py](../config/motion_limits.py)。

| 方法 | 时间如何确定 | 重点观察 |
| --- | --- | --- |
| 三次多项式 | 给定时长 | 两端速度为零，加速度可非零 |
| 五次多项式 | 给定时长 | 两端速度、加速度均为零 |
| 梯形速度 | 速度及加速度上限 | 短行程可能没有匀速段，加速度在切换时跳变 |
| S 曲线 | 再加入加加速度上限 | 加速度逐段变化，多轴同步完成 |

## 算一次峰值

令 $u=t/T$，关节从 $q_0$ 运动到 $q_0+\Delta q$。三次与五次的归一化进度分别为

$$
s_3=3u^2-2u^3,\qquad s_5=10u^3-15u^4+6u^5.
$$

两者的峰值速度系数分别是 1.5 和 1.875。J1 在 2 秒内走 20° 时，对应 **15°/s** 和 **18.75°/s**。这就是首页第一张图的两条曲线。

**动手验证**　只把 `POLYNOMIAL_DURATION` 加倍。峰值速度应减半，峰值加速度应降为四分之一。梯形和 S 曲线由独立的限值决定。

## 五个关节为什么能同时到达

把几何路径和进度函数分开。对于同步关节直线，所有关节共用同一个标量 $s\in[0,1]$。

$$
q_i=q_{0i}+\Delta q_i s,\quad
\dot q_i=\Delta q_i\dot s,\quad
\ddot q_i=\Delta q_i\ddot s,\quad
q_i^{(3)}=\Delta q_i s^{(3)}.
$$

把每个运动轴的限制换算到进度空间，再取交集。零位移轴保持静止，必须从除法中排除。

$$
V=\min_i\frac{v_{i,\max}}{|\Delta q_i|},\quad
A=\min_i\frac{a_{i,\max}}{|\Delta q_i|},\quad
J=\min_i\frac{j_{i,\max}}{|\Delta q_i|}.
$$

例如两轴分别要走 30° 和 10°，限速分别为 30°/s 和 5°/s。第二轴把 $V$ 限制成 0.5/s，第一轴的速度最多只有 15°/s。行程最大的轴未必决定总时长。

## 多项式系数从哪里来

对三次式 $s=a_0+a_1u+a_2u^2+a_3u^3$，起点位置、速度为零使 $a_0=a_1=0$。终点条件给出 $a_2+a_3=1$ 和 $2a_2+3a_3=0$，解得 3 与 −2。对五次式额外指定两端加速度为零，剩余三个未知数满足

$$
\begin{bmatrix}1&1&1\\3&4&5\\6&12&20\end{bmatrix}
\begin{bmatrix}a_3\\a_4\\a_5\end{bmatrix}
=\begin{bmatrix}1\\0\\0\end{bmatrix}.
$$

解为 $(10,-15,6)$。对 $u=t/T$ 求时间导数时，每求一次都要多乘 $1/T$。在 $[0,1]$ 内分别求导数绝对值的最大值即可得到下表。

| 进度 | $c_v$ | $c_a$ | $c_j$ |
| --- | ---: | ---: | ---: |
| 三次 | 1.5 | 6 | 12 |
| 五次 | 1.875 | $10/\sqrt3$ | 60 |

若只看运动段内部，满足限值的时长下界为

$$
T_{\min}=\max\left(\frac{c_v}{V},\sqrt{\frac{c_a}{A}},\sqrt[3]{\frac{c_j}{J}}\right).
$$

例如单轴五次走 20°，上限 25°/s、50°/s²、250°/s³，三个下界约为 1.50、1.52、1.69 s。最严格的是加加速度。三次轨迹与静止段拼接时加速度会跳变，表中的 12 只描述段内值。

## 梯形速度与七段 S 曲线

单位距离下，梯形速度从零加速到 $V$ 需要 $V/A$ 秒。加速和减速合计走过 $V^2/A$。若该值超过 1，就没有匀速段。

$$
T=\begin{cases}
1/V+V/A & V^2/A\le1\\
2/\sqrt A & V^2/A>1
\end{cases}
$$

后一种情形的速度峰值为 $\sqrt A$。S 曲线进一步限制加速度变化，七段的加加速度依次为 $(+J,0,-J,0,-J,0,+J)$。有些段可能缩为零。给定候选峰值速度 $v_p$，求升加速度时间 $t_j$ 与恒加速度时间 $t_a$。

$$
t_j=\min\left(\frac{A}{J},\sqrt{\frac{v_p}{J}}\right),\qquad
t_a=\max(0,v_p/A-t_j).
$$

由对称性，加速与减速总距离是 $v_p(2t_j+t_a)$。先试 $v_p=V$，距离不够时降低峰值，直至恰好走完。对应 `s_curve.py` 的 `_solve_peak_velocity`。对任一恒加加速度段，用段首状态和局部时间 $\tau$ 积分。

$$
s=s_0+v_0\tau+\tfrac12 a_0\tau^2+\tfrac16 j\tau^3,\quad
v=v_0+a_0\tau+\tfrac12 j\tau^2,\quad a=a_0+j\tau.
$$

## 从速度图追到电机负担

运行 `python docs/motion_lab.py timing`。同一条五次路径从 2 s 拉长到 4 s，J1 峰值从 18.75 降到 9.375°/s，五轴中最大的 $|\tau-g|$ 从约 0.00732 降到 0.00183 N·m。为什么后者缩为四分之一？在 [第 05 讲](stage05_dynamics.md) 用刚体方程解释这个结果。

## 源码入口

[`stage3_mujoco_playback_all.py`](../scripts/stage3_mujoco_playback_all.py) · [`stage3_trajectory_demo.py`](../scripts/stage3_trajectory_demo.py) · [`polynomial.py`](../src/so101/planning/polynomial.py) · [`trapezoidal.py`](../src/so101/planning/trapezoidal.py) · [`s_curve.py`](../src/so101/planning/s_curve.py)

---

[← 正运动学、雅可比与逆解](stage02_kinematics.md)　 ·　[课程目录](README.md)　 ·　[MoveJ 与 MoveL →](stage04_motion.md)
