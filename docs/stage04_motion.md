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

## 做一次公平比较

给两种方法同一组起点、终点和关节限值。对每个样本做正运动学，计算到目标线段的最短距离，取全程最大值。同时记录运动时间与峰值关节速度。只比较末端终点会掩盖中间的偏离。

**失败定位**　先看失败采样序号，再看位置残差、姿态残差及关节限位。位置已收敛而方向不满足时，先判断任务是否真的需要约束方向。

## 源码入口

[`stage4_movej_demo.py`](../scripts/stage4_movej_demo.py) · [`stage4_movel_demo.py`](../scripts/stage4_movel_demo.py) · [`stage4_movel_pose_demo.py`](../scripts/stage4_movel_pose_demo.py) · [`stage4_mujoco_playback.py`](../scripts/stage4_mujoco_playback.py) · [`motion_planner.py`](../src/so101/motion/motion_planner.py)

---

[← 四种关节轨迹](stage03_profiles.md)　 ·　[课程目录](README.md)　 ·　[质量矩阵与位置跟踪 →](stage05_dynamics.md)
