[课程目录](README.md)　 /　模型与规划　 /　04

# 04　MoveJ 与 MoveL

**相同起点和目标，为什么夹爪会走出不同的空间路径？**

## 插值发生在哪里

MoveJ 在关节空间生成 $q(t)$，末端路径由 $f(q(t))$ 决定。MoveL 先在笛卡尔空间取直线采样点，再逐点求逆解。上一点的解可作为下一点的初值，减少跳到另一组解的风险。

$$
p(s)=(1-s)p_0+sp_1,\qquad 0\leq s\leq1
$$

完整位姿 MoveL 还要插值工具方向。五轴的可达位姿受到机构限制，即使首尾姿态都能到达，中间某点仍可能无解。时间缩放可以处理速度超限，无法消除几何不可达。

## 依次运行

```powershell
python scripts/stage4_movej_demo.py
python scripts/stage4_movel_demo.py
python scripts/stage4_movel_pose_demo.py
python scripts/stage4_mujoco_playback.py
```

前三条分别检查关节运动、直线位置、直线加姿态。最后一条在 MuJoCo 回放，脚本顶部的 `COMMAND` 默认选择 `MoveL_POSE`。只想验证单点姿态时运行 `python scripts/stage4_pose_ik_demo.py`。

## 从直线采样到连续关节轨迹

在大多数构型下 $f(q)$ 是非线性的。即使两端精确满足 $f(q_0)=p_0$ 和 $f(q_1)=p_1$，通常也有

$$
f((q_0+q_1)/2)\ne(p_0+p_1)/2.
$$

可以用一根长 1 m 的转杆手算。关节从 0° 转到 90°，圆弧中点为 $(0.707,0.707)$，弦中点为 $(0.5,0.5)$，相距约 0.293 m。单杆够不到弦中点。多关节机构有机会通过改变构型补偿这种几何差异。

### 方向也要插值时

对起止旋转 $R_0,R_1$，先提取相对转轴与转角组成的旋转向量，再按相同进度推进。

$$
\phi=\operatorname{Log}(R_0^T R_1)^\vee,\qquad
R(s)=R_0\operatorname{Exp}(s[\phi]_\times).
$$

代码中对应 `pin.log3` 和 `pin.exp3`。直接对旋转矩阵元素线性插值通常会破坏正交性。求解位姿 IK 时把角误差及角雅可比同时乘特征长度 $\ell$，与位置误差放到相同量纲。默认 $\ell=0.05$ m，1° 约等效于 0.873 mm 的优化误差。优化权重只决定迭代的取舍，最终位置与角度仍需分别验收。

### 接近关节极限时

仅位置逆解中，程序根据试探步的运动方向计算剩余行程。距离边界小于 10° 时逐渐降低对应权重。令 $W=\operatorname{diag}(w_i^2)$，则加权步长为

$$
\Delta q=WJ^T(JWJ^T+\lambda^2 I)^{-1}e.
$$

某一轴沿当前方向几乎没有余量时，它对修正的贡献趋近于零。若其他轴不能独立补足任务，残差就可能无法继续下降。检查失败点时要同时看可用行程与雅可比秩。

## 几何可行之后还要检查时间

离散逆解经过样条插值成为 $q(s)$。代码用样条的一到三阶导数与标量时间律组合。

$$
\begin{aligned}
\dot q&=q_s\dot s,\\
\ddot q&=q_{ss}\dot s^2+q_s\ddot s,\\
q^{(3)}&=q_{sss}\dot s^3+3q_{ss}\dot s\ddot s+q_s s^{(3)}.
\end{aligned}
$$

即使末端匀速，关节也可能因为 $q_{ss}$ 很大而超加速度。令三个峰值与限值之比分别为 $r_v,r_a,r_j$，整段时间乘以 $\gamma=\max(1,r_v,\sqrt{r_a},\sqrt[3]{r_j})$ 即可在理想连续路径上缩放导数。程序超限时再乘 1.05 并重新采样验证。

**手算**　速度比 1.1、加速度比 1.44、加加速度比 1.331 时，三个时间因子为 1.1、1.2、1.1，下一轮约为原时长的 1.26 倍。若报错来自样条中间的直线偏差，应回到几何采样和 IK 检查。

## 衡量直线精度

设 $d=p_1-p_0$。对每一个实际采样点 $p$，先算 $u=\operatorname{clip}((p-p_0)^Td/(d^Td),0,1)$，再记录 $\|p-(p_0+ud)\|$。若 $d=0$，直接使用 $\|p-p_0\|$。这项指标剔除了沿线进度误差，适合区分路径弯曲与单纯的时间滞后。

## 做一次公平比较

给两种方法同一组起点、终点和关节限值。对每个样本做正运动学，计算到目标线段的最短距离，取全程最大值。同时记录运动时间与峰值关节速度。只比较末端终点会掩盖中间的偏离。

**失败定位**　先看失败采样序号，再看位置残差、姿态残差及关节限位。位置已收敛而方向不满足时，先判断任务是否真的需要约束方向。

## 源码入口

[`stage4_movej_demo.py`](../scripts/stage4_movej_demo.py) · [`stage4_movel_demo.py`](../scripts/stage4_movel_demo.py) · [`stage4_movel_pose_demo.py`](../scripts/stage4_movel_pose_demo.py) · [`stage4_mujoco_playback.py`](../scripts/stage4_mujoco_playback.py) · [`motion_planner.py`](../src/so101/motion/motion_planner.py)

---

[← 四种关节轨迹](stage03_profiles.md)　 ·　[课程目录](README.md)　 ·　[质量矩阵与位置跟踪 →](stage05_dynamics.md)
