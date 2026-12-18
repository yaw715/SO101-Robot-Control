[课程目录](README.md)　 /　仿真控制　 /　05

# 05　质量矩阵与位置跟踪

**重力向量几乎相等，质量矩阵的对角线为什么仍然相差 0.028？**

## 先分清比较对象

$$
M(q)\ddot q+h(q,\dot q)=\tau+J^T F_{ext}
$$

$M$ 表示关节空间惯性。$h$ 包含重力和随速度变化的项，静止时 $h(q,0)=g(q)$。在两个引擎中使用相同的关节顺序、夹爪角和重力方向，分别取出五轴子矩阵。

```powershell
python scripts/stage5_inspect_mujoco.py
python scripts/stage5_dynamics_demo.py
python scripts/stage5_dynamics_compare.py
python scripts/stage5_position_tracking.py
```

先查模型的关节和驱动器，再运行 Pinocchio 动力学、跨模型比较和 MuJoCo 跟踪。最后一条将参考关节角写入位置执行器，比较真实仿真状态与参考值。

## 从质心速度构造质量矩阵

取世界系竖直向上为 $+z$。第 $i$ 个刚体质量为 $m_i$，质心位置为 $p_i$，质心速度与角速度分别是 $J_{vi}\dot q$、$J_{\omega i}\dot q$。沿用 [第 02 讲](stage02_kinematics.md) 的叉乘公式，把求值点从工具尖端换成质心。下游关节对上游连杆没有贡献，相应列填零。若惯量张量写在质心惯性系中，先用该系到世界系的旋转 $R_i$ 变换它。

$$
\begin{aligned}
T_i&=\tfrac12 m_i\|\dot p_i\|^2+\tfrac12\omega_i^T R_i I_i R_i^T\omega_i,\\
T&=\sum_i T_i=\tfrac12\dot q^TM(q)\dot q,\\
M(q)&=\sum_i(m_iJ_{vi}^TJ_{vi}+J_{\omega i}^T R_i I_i R_i^TJ_{\omega i}).
\end{aligned}
$$

给 J2 单独加速度时，其他轴为维持零加速度所需的惯性力矩由 $M$ 的第二列给出。两轴共同搬动同一连杆就可能出现非零交叉项。由动能可知 $M$ 对称，在每个独立运动方向都有正动能时正定。夹爪固定仍有质量，它随腕部运动，求和时要保留。

## 从能量到逆动力学

记世界重力加速度为 $a_g=(0,0,-9.81)^T$。势能与持位力矩满足

$$
U=-\sum_i m_i a_g^T p_i,\qquad g=\nabla_q U=-\sum_i J_{vi}^T m_i a_g.
$$

令 $L=T-U$，将其代入 $\frac{d}{dt}\partial_{\dot q_i}L-\partial_{q_i}L=\tau_i+(J^TF_{ext})_i$。对 $M\dot q$ 求导时，既有 $M\ddot q$，也有 $\dot M\dot q$。后者与动能的构型偏导合并，得到速度二次项

$$
c_i=\frac12\sum_{j,k}
\left(\partial_{q_k}M_{ij}+\partial_{q_j}M_{ik}-\partial_{q_i}M_{jk}\right)\dot q_j\dot q_k,
\qquad h=c+g.
$$

**单摆验算**　质量 $m$ 集中在距轴 $l$ 的一点，角度从竖直向下量起。由 $T=ml^2\dot q^2/2$、$U=-mgl\cos q$ 得 $\tau=ml^2\ddot q+mgl\sin q$。这里 $g$ 表示重力加速度大小。水平时持位力矩最大，垂直时为零。若电机速度为关节速度的 $n$ 倍，转子动能还会增加 $I_r n^2\dot q^2/2$，这就解释了折算惯量为何只改变惯性项。

## 用三条计算路径互相校验

```powershell
python docs/motion_lab.py dynamics
python docs/motion_lab.py timing
```

1. `mass_matrix` 调用 `crba` 计算组合刚体惯量。取对称矩阵后检查特征值。基础模型零位最小值约 $4.03\times10^{-5}$ kg·m²。
2. `nonlinear_effects` 给出 $h$。用递归牛顿欧拉算法 `rnea` 沿运动链向外传播速度与加速度，再向内汇总各刚体受力。对无外力的相同状态，检查 $\tau_{RNEA}-M\ddot q-h$ 是否接近零。
3. 对势能做中心差分 $[U(q+\delta e_i)-U(q-\delta e_i)]/(2\delta)$。与 `computeGeneralizedGravity` 对比可以发现符号错误。三种计算共享模型，仍需跨引擎核对质量与坐标系。

将 [第 03 讲](stage03_profiles.md) 的路径写成 $q(t)=r(t/T_f)$。相同进度下速度按 $1/T_f$ 缩放，加速度和 $c$ 都按 $1/T_f^2$ 缩放。基础模型实验中，时长从 2 s 变为 4 s，所有轴、所有采样点上的最大 $|\tau-g|$ 从 0.007320 降至 0.001830 N·m。重力保持不变，若再加入黏性摩擦，其力矩只减半。

## 位置跟踪为何会有静差

用局部模型 $\tau=K_p(q_d-q)-K_v\dot q$ 理解位置执行器。令 $e=q_d-q$，无外力时整理得

$$
M\ddot e+K_v\dot e+K_p e=M\ddot q_d+K_v\dot q_d+c+g.
$$

静止后 $K_p e=g(q)$。把运动放慢只能降低右侧的速度、加速度项。记录保持段的误差，判断它是否随重力矩较大的关节而增大。实际还需考虑执行器饱和、关节摩擦和接触。

## 读懂差值的形状

MuJoCo 的 `dof_armature` 会在相应自由度上增加等效惯量。若 URDF 未加入同一项，就应检查

$$
M_{MJ}-M_{Pin}\approx\operatorname{diag}(a).
$$

默认模型中五轴的 $a_i$ 约为 0.028。脚本打印的是 Pinocchio 减 MuJoCo，因此差值对角线约为负值。先减掉已知项再看残差。若非对角项也大，应检查质量、质心、轴向与索引。

**动手验证**　记录最大质量矩阵误差与最大重力误差。前者随加速度影响力矩，后者在静止时仍可观察。本次默认运行的重力最大绝对差约为 $1.81\times10^{-6}$ N·m。

## 源码入口

[`stage5_inspect_mujoco.py`](../scripts/stage5_inspect_mujoco.py) · [`stage5_dynamics_demo.py`](../scripts/stage5_dynamics_demo.py) · [`stage5_dynamics_compare.py`](../scripts/stage5_dynamics_compare.py) · [`stage5_position_tracking.py`](../scripts/stage5_position_tracking.py) · [`pinocchio_dynamics.py`](../src/so101/dynamics/pinocchio_dynamics.py)

---

[← MoveJ 与 MoveL](stage04_motion.md)　 ·　[课程目录](README.md)　 ·　[重力补偿与扰动 →](stage06_gravity.md)
