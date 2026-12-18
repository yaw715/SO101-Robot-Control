[课程目录](README.md)　 /　仿真控制　 /　08

# 08　阻抗控制

**同样是轻推末端，怎样让它回到一个指定的平衡位置？**

## 从位移生成恢复力

固定参考位置 $x_0$ 时，虚拟弹簧和阻尼器在任务空间产生力，再通过雅可比转置映射到关节。

$$
F_c=K(x_0-x)-D\dot x,\qquad
\tau=J_v^T F_c+h(q,\dot q)+\tau_{null}
$$

$J_v^T$ 来自功率关系 $F^T J_v\dot q=\tau^T\dot q$。偏置项补偿重力等影响。零空间项用于调节姿态。使用阻尼投影时两种任务仍可能相互影响。

```powershell
python scripts/stage8_impedance_basic_demo.py
python scripts/stage8_mujoco_impedance.py
```

脚本在 `scene_impedance.xml` 中通过 `mj_applyFT` 施加 X 向外力，约 1 s 开始平滑增加，2.5 s 开始撤除。默认 X 刚度为 40 N/m，峰值外力 2 N。理想静态位移为 50 mm，而脚本另设 `MAX_DISPLACEMENT = 0.04`。请一并检查限幅、动态响应和测得的位移。

## 为什么同一个弹簧在不同姿态手感不同

记 $y=x-x_0$，令 $J=J_v$。先假设偏置完全抵消，忽略接触以外的附加力矩和零空间项。由 $\dot x=J\dot q$ 再求一次导数，

$$
\begin{aligned}
M\ddot q&=J^T(-Ky-D\dot y+F_{ext}),\\
\ddot x&=JM^{-1}J^T(-Ky-D\dot y+F_{ext})+\dot J\dot q.
\end{aligned}
$$

当 $J$ 满行秩，定义末端等效惯量 $\Lambda=(JM^{-1}J^T)^{-1}$。在静止平衡点附近冻结构型、忽略速度二次项，得到 $\Lambda\ddot y+D\dot y+Ky\approx F_{ext}$。同一个 $K,D$ 下，伸直与收拢手臂的 $\Lambda$ 不同，动态响应也不同。接近奇异位形时某些方向很难加速，不能直接求逆。

沿近似解耦的方向取等效质量 $m_e$，特征根为 $(-d\pm\sqrt{d^2-4m_e k})/(2m_e)$。临界阻尼 $d_c=2\sqrt{m_e k}$。以 X 轴 $k=40$、$d=8$ 为例，临界对应 $m_e=0.4$ kg。这个值是分界条件，实际惯量需要代入该姿态的 $M,J$ 求出。

## 用功率检查恢复力方向

弹簧势能 $V_s=y^TKy/2$。固定目标与对称刚度下，

$$
\dot q^TJ^TF_c=\dot y^TF_c=-\dot V_s-\dot y^TD\dot y.
$$

向正 X 推开 20 mm 后停住，X 恢复力应为 −0.8 N。若此时仍向外运动 30 mm/s，阻尼再贡献 −0.24 N。回程时阻尼变号，始终消耗能量。这个符号检查比单看回程动画更容易定位坐标系错误。

## 零空间与实验终止条件

代码用 $(I-J^T(J^\#)^T)\tau_{post}$ 调姿。要完全不影响末端瞬时加速度，需要 $JM^{-1}\tau_{null}=0$。普通运动学投影未包含 $M^{-1}$，阻尼逆又使投影不精确。可在仿真中比较开关姿态项前后的末端偏差。

**先预测能否观察到稳态**　若 `MAX_DISPLACEMENT` 为 40 mm，X 轴弹簧在该处只能提供 1.6 N。2 N 恒力的理想平衡点已在范围外。脚本检测到超范围会退出循环，曲线提前结束时不能把最后一帧当稳态。先在仿真把外力降到 1 N，预测 25 mm，再量峰值、稳态值和撤力后的过冲。

## 怎样判断控制效果

比较外力、恢复力、最大偏移和回程过冲。相同外力下，增大刚度通常减小静差。阻尼影响回程速度与振荡。可切换 `BIAS_SOURCE` 的 `pinocchio` 与 `mujoco`，记录偏置差和回程变化。

**与导纳的区别**　上一讲用力生成运动目标，这里用运动误差生成力矩。真机的两种执行接口见 [阶段 14](stage14_hardware_impedance.md)。

## 复算末端惯量

运行 `python docs/motion_lab.py compliance`，再追加 `--deg 0 -20 40 -20 0`。基础模型零位的 $\Lambda_{xx}$ 约为 0.359 kg，$\Lambda_{yy}$ 约为 0.0965 kg。沿 X 加速且要求 Y、Z 加速度为零时，第一列给出单位加速度所需的三个力分量。若改成只施加 X 向力、允许另外两轴自由运动，应计算 $\ddot x=\Lambda^{-1}F$，一般不能只除以 $\Lambda_{xx}$。这组数据取自 URDF，比较 MuJoCo 前需按 [第 05 讲](stage05_dynamics.md) 核对附加惯量。

## 源码入口

[`stage8_impedance_basic_demo.py`](../scripts/stage8_impedance_basic_demo.py) · [`stage8_mujoco_impedance.py`](../scripts/stage8_mujoco_impedance.py) · [`impedance.py`](../src/so101/control/impedance.py) · [`torque_control.py`](../src/so101/control/torque_control.py)

---

[← 导纳控制](stage07_admittance.md)　 ·　[课程目录](README.md)　 ·　[速度级二次规划 →](stage09_velocity_qp.md)
