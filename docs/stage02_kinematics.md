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

## 从转轴几何推导雅可比的每一列

在基座坐标中，关节 $i$ 的轴为 $a_i$，轴上一点为 $o_i$，工具点为 $p$。只转这个关节时，工具点做圆周运动。由刚体速度关系可直接写出

$$
J_{v,i}=a_i\times(p-o_i),\qquad J_{\omega,i}=a_i,\qquad
\begin{bmatrix}\dot p\\\omega\end{bmatrix}
=\begin{bmatrix}J_v\\J_\omega\end{bmatrix}\dot q .
$$

这里使用 Pinocchio 的 `LOCAL_WORLD_ALIGNED`，速度取在工具原点，分量按世界轴表示。$J_v$ 的形状是 $3\times5$，完整雅可比是 $6\times5$。当工具点恰在某转轴上，该列的线速度为零，角速度仍可能很大。这正是仅靠 XYZ 误差无法判断腕转是否正确的原因。

若把控制点从工具原点移到偏置点 $p+r$，其中 $r$ 已转到世界系，则 $v'=v+\omega\times r$，所以 $J_v'=J_v-[r]_\times J_\omega$。改变工具长度后必须连雅可比一起改。

## 手算一个退化姿态

取平面二连杆 $l_1=0.20$ m、$l_2=0.15$ m，令 $c_{12}=\cos(q_1+q_2)$，正弦记法相同。

$$
p=\begin{bmatrix}l_1c_1+l_2c_{12}\\l_1s_1+l_2s_{12}\end{bmatrix},
\quad
J=\begin{bmatrix}
-l_1s_1-l_2s_{12}&-l_2s_{12}\\
l_1c_1+l_2c_{12}&l_2c_{12}
\end{bmatrix}.
$$

展开得 $\det J=l_1l_2\sin q_2$。机械臂伸直时 $q_1=q_2=0$，第一行全零。此刻关节转动只能产生一阶 Y 向速度。即使目标朝内且几何上可达，纯 X 方向误差也可能令基于当前雅可比的迭代停住。试着给肘部一个很小的非零初值再求解。

## 为什么加入阻尼

从最小化 $\|J\Delta q-e\|^2+\lambda^2\|\Delta q\|^2$ 开始，对 $\Delta q$ 求导并令梯度为零，得到正规方程

$$
(J^TJ+\lambda^2I)\Delta q=J^Te.
$$

将 $J=U\Sigma V^T$ 代入。每个方向上，普通伪逆增益是 $1/\sigma_i$，阻尼后变为 $\sigma_i/(\sigma_i^2+\lambda^2)$。当 $\sigma_i=0.01$、$\lambda=0.02$ 时，增益从 100 降到 20。代价是这个方向上的误差只在一步内消除一部分。

当 $J_v$ 满行秩时，秩为 3，五轴还有两个局部自由方向。精确伪逆下的通解为

$$
\dot q=J_v^+\dot x+(I-J_v^+J_v)z .
$$

任取 $z$ 都不改变一阶末端速度。换成阻尼逆后，第二项会有泄漏。[第 08 讲](stage08_impedance.md) 会看到它对恢复力矩的影响。

## 用 SO-101 检查线性近似

```powershell
python docs/motion_lab.py kinematics
python docs/motion_lab.py kinematics --deg 0 -20 40 -20 0
```

基础模型零位的三个位置奇异值约为 0.4701、0.3526、0.0826 m/rad。只转 J3，比较真实位移与 $J_v\Delta q$ 的差。

| J3 增量 | 线性化误差 |
| ---: | ---: |
| 0.1° | 0.000448 mm |
| 1° | 0.0448 mm |
| 10° | 4.476 mm |

步长放大十倍，误差近似放大一百倍，符合一阶 Taylor 展开余项为二阶的判断。这与中心差分验证雅可比本身是两个不同的实验。

## 源码入口

[`stage2_test_kinematics.py`](../scripts/stage2_test_kinematics.py) · [`pinocchio_model.py`](../src/so101/model/pinocchio_model.py) · [`differential_ik.py`](../src/so101/control/differential_ik.py)

---

[← 对齐 URDF 与 MJCF](stage01_models.md)　 ·　[课程目录](README.md)　 ·　[四种关节轨迹 →](stage03_profiles.md)
