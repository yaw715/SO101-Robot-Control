[课程目录](README.md)　 /　模型与规划　 /　01

# 01　对齐 URDF 与 MJCF

**同一组关节角，为什么两个引擎会给出相差约 90° 的工具方向？**

## 把同一个姿态交给两个引擎

Pinocchio 读取 URDF 并沿关节树累乘刚体变换。MuJoCo 从 MJCF 创建模型，把关节角写入对应的 `qpos` 地址后调用 `mj_forward`。比较时必须选择同一个物理点、同一组关节角和同一坐标基准。注意五个受控关节之外还有夹爪自由度。

```powershell
python scripts/check_model_consistency.py
```

脚本先打印未经对齐的相对旋转，再把 MuJoCo 的 `gripperframe` 坐标轴转换到 URDF 的 `gripper_frame_link`。局部坐标变换要右乘，左乘会改变旋转所相对的基准。

$$
R_{aligned}=R_{MJ}R_y(\pi/2),\qquad
e_p=\|p_{URDF}-p_{MJ}\|_2,\quad
e_R=\|R_{URDF}-R_{aligned}\|_F
$$

## 怎样看结果

| 输出 | 仓库默认姿态的一次运行 | 读法 |
| --- | ---: | --- |
| Relative rotation angle | 89.9994° | 对齐前的坐标轴差异 |
| Position error | 0.00000197 m | 两个原点相距约 2 微米 |
| Rotation matrix error | 0.00001932 | 对齐后矩阵差的 Frobenius 范数，无量纲 |

两个最终误差都小于 `1e-4` 才打印 `SUCCESS`。这只验证当前姿态和工具坐标定义。质量、阻尼、驱动器等参数留到第 05 讲比较。

**动手验证**　在临时副本中改变一个关节，确保两边写入相同的角度后再比较。如果角度误差几乎固定，先查参考系。如果位置误差随运动放大，先核对关节映射和连杆长度。

## 源码入口

[`check_model_consistency.py`](../scripts/check_model_consistency.py) · [`robot_config.py`](../config/robot_config.py) · [`pinocchio_model.py`](../src/so101/model/pinocchio_model.py)

---

[课程目录](README.md)　 ·　[正运动学、雅可比与逆解 →](stage02_kinematics.md)
