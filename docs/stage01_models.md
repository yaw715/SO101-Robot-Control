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

## 从一根连杆推到完整运动链

用 ${}^{A}T_B$ 表示把 B 系坐标变换到 A 系的齐次矩阵。前三列分别是 B 系三根单位轴在 A 系中的方向，最后一列是 B 系原点的位置。同一个工具点在两套坐标系中的数值不同，但代表的是同一个空间点。

$$
{}^{A}T_B=\begin{bmatrix}R_{AB}&p_{AB}\\0&1\end{bmatrix},
\qquad R^T R=I,\quad \det R=1.
$$

先把点从 C 系变到 B 系，再变到 A 系。展开矩阵乘法得到

$$
R_{AC}=R_{AB}R_{BC},\qquad p_{AC}=p_{AB}+R_{AB}p_{BC}.
$$

第二项最容易写错。假设夹爪的局部 $+Z$ 此时正好指向基座 $+X$，装上沿局部 $+Z$ 延伸 50 mm 的工具，变化的是基座坐标的 X 分量。直接在末端世界坐标的 Z 上加 0.05 会把方向弄错。[第 17 讲](stage17_rcm.md) 的工具偏置就用到了这一点。

### URDF 中的轴怎么变成旋转矩阵

对一个转动关节，先应用 URDF 的固定安装变换，再绕关节坐标系中的单位轴 $a_i$ 旋转。设 $[a]_\times b=a\times b$，Rodrigues 公式给出

$$
R_i(q_i)=I+\sin q_i[a_i]_\times+(1-\cos q_i)[a_i]_\times^2.
$$

令 $B$ 为基座、$E$ 为工具系，五轴正运动学就是有序乘积

$$
{}^BT_E=\prod_{i=1}^{5}\left(T_{\mathrm{origin},i}
\begin{bmatrix}R_i(q_i)&0\\0&1\end{bmatrix}\right)T_{\mathrm{tool}}.
$$

相邻固定关节可以合并进安装变换。若自行读取 URDF，固定轴 RPY 对列向量使用 $R_z(y)R_y(p)R_x(r)$。先前关节的旋转会改变后续所有轴的世界方向，所以不能把五个角直接相加。

### 姿态差到底是多少度

令 $R_e=R_1^TR_2$。绕任意轴旋转 $\theta$ 时，矩阵迹为 $1+2\cos\theta$，因此

$$
\theta=\arccos\!\left(\operatorname{clip}\left(\frac{\operatorname{tr}(R_e)-1}{2},-1,1\right)\right),
\quad \|R_1-R_2\|_F=2\sqrt 2\sin(\theta/2).
$$

截断是为了处理浮点舍入。小角度时矩阵误差约为角误差弧度值的 $\sqrt 2$ 倍。下面表格中的 0.00001932 约等于 0.00078°。这解释了为什么不能直接把矩阵范数标成角度。

**代码核对**　脚本通过同名关节查 Pinocchio 的 `idx_q` 和 MuJoCo 的 `jnt_qposadr`，还显式设置了夹爪角。若要比较速度或质量矩阵，需改用速度自由度索引。包含四元数关节时，配置长度与速度长度甚至可能不同。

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
