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
