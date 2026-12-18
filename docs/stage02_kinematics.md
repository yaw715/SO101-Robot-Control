[课程目录](README.md)　 /　模型与规划　 /　02

# 02　正运动学、雅可比与逆解

**末端向前移动 1 mm，各关节该转多少？**

## 先验证局部线性模型

正运动学给出位置 $x=f(q)$ 和旋转矩阵 $R$。旋转矩阵应满足 $R^T R=I$ 且行列式接近 1。在同一姿态附近，位置雅可比 $J_v$ 把五维关节增量映射为三维位移。

$$
\Delta x\approx J_v(q)\Delta q,\qquad
J_v[:,i]\approx\frac{f(q+h e_i)-f(q-h e_i)}{2h}
$$

逐列扰动能发现关节顺序、符号、单位错误。完整雅可比还有三行角速度分量。这里先用位置部分，避免直接对欧拉角做差。

```powershell
python scripts/stage2_test_kinematics.py
```

依次看旋转正交性、解析与数值雅可比的最大绝对差、逆解迭代次数及终点误差。默认案例的一次运行用了 7 次迭代，位置残差约 0.057 mm。

## 直接调用模型

在项目根目录的 PowerShell 中粘贴下面的代码。只把 J3 增加 0.1°，分别用两次正运动学和一次雅可比乘法估计位移。

```powershell
@'
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path("src").resolve()))
from config.robot_config import URDF_PATH
from so101.model.pinocchio_model import SO101PinocchioModel

arm = SO101PinocchioModel(URDF_PATH)
q = np.zeros(5)
dq = np.deg2rad([0, 0, 0.1, 0, 0])
p0 = arm.forward_kinematics(q)["position"].copy()
p1 = arm.forward_kinematics(q + dq)["position"]
print("FK (mm)", 1000 * (p1 - p0))
print("J dq (mm)", 1000 * (arm.compute_position_jacobian(q) @ dq))
'@ | python -
```

默认输入下，两种方法得到的 Z 位移均约为 −0.513 mm。把 0.1° 改成 10°，两行输出开始分离。雅可比只描述当前姿态处的切线，较大位移需要重新计算。

## 从导数走回目标

阻尼最小二乘用下面的更新方向缓和奇异姿态附近的放大。

$$
\Delta q=J_v^T(J_vJ_v^T+\lambda^2 I)^{-1}(x_{goal}-x)
$$

五轴只约束 XYZ 时，常有多个关节解。判断逆解是否成功，应把解送回正运动学检查误差。若还要控制姿态，任意六维目标未必可达。

**动手验证**　改变逆解初值，记录末端误差和最终关节角。用 [姿态逆解示例](../scripts/stage4_pose_ik_demo.py) 比较增加旋转约束后发生了什么。

## 源码入口

[`stage2_test_kinematics.py`](../scripts/stage2_test_kinematics.py) · [`pinocchio_model.py`](../src/so101/model/pinocchio_model.py) · [`differential_ik.py`](../src/so101/control/differential_ik.py)

---

[← 对齐 URDF 与 MJCF](stage01_models.md)　 ·　[课程目录](README.md)　 ·　[四种关节轨迹 →](stage03_profiles.md)
