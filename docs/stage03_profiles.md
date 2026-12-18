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

## 源码入口

[`stage3_mujoco_playback_all.py`](../scripts/stage3_mujoco_playback_all.py) · [`stage3_trajectory_demo.py`](../scripts/stage3_trajectory_demo.py) · [`polynomial.py`](../src/so101/planning/polynomial.py) · [`trapezoidal.py`](../src/so101/planning/trapezoidal.py) · [`s_curve.py`](../src/so101/planning/s_curve.py)

---

[← 正运动学、雅可比与逆解](stage02_kinematics.md)　 ·　[课程目录](README.md)　 ·　[MoveJ 与 MoveL →](stage04_motion.md)
