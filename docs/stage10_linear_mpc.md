[课程目录](README.md)　 /　仿真控制　 /　10

# 10　线性模型预测控制

**如果知道接下来 20 步的参考，能否提前为转弯和减速做准备？**

## 展开一个预测窗口

线性速度 MPC 使用 $q_{k+1}=q_k+\Delta t\,v_k$。在窗口内优化一串五维速度，代价包含位置误差、参考速度误差和速度变化。末步位置权重更大。施加关节位置、速度和加速度约束后，只执行第一步，下一帧根据反馈重算。这里的预测模型是运动学积分器，MuJoCo 负责模拟实际执行。

## 手工组装两步预测

单轴、周期 $h$，令 $U=[v_0,v_1]^T$。位置是速度的累加，速度变化是相邻差分。第二步的位置同时依赖两个决策变量。

$$
\begin{aligned}
X&=\begin{bmatrix}q_1\\q_2\end{bmatrix}
=\begin{bmatrix}q_0\\q_0\end{bmatrix}
+h\begin{bmatrix}1&0\\1&1\end{bmatrix}U,\\
\Delta U&=\begin{bmatrix}1&0\\-1&1\end{bmatrix}U-
\begin{bmatrix}v_{prev}\\0\end{bmatrix}.
\end{aligned}
$$

取 $q_0=0.1$ rad、$v_{prev}=0.1$ rad/s、$U=[0.12,0.13]^T$ rad/s、$h=0.02$ s。预测位置为 0.1024、0.1050 rad，加速度为 1、0.5 rad/s²。若忘记第一行的历史速度，首步加速度会误算成 6 rad/s²。

## 五轴与 N 步的紧凑写法

将上面的每个标量换成它乘 $I_5$，按时间堆叠。累加矩阵 $G=h\,\mathrm{tril}(\mathbf 1_{N\times N})\otimes I_5$，差分矩阵 $D$ 的主对角块是 $I_5$、次对角块是 $-I_5$。记 $X_0=\mathbf1_N\otimes q_0$、$b=[v_{prev}^T,0,\ldots,0]^T$，则 $X=X_0+GU$、$\Delta U=DU-b$。

$$
\mathcal J=\|X-X_r\|_{\bar Q}^2+\|U-U_r\|_{\bar R}^2+\|DU-b\|_{\bar S}^2.
$$

$\bar Q$ 按步排入位置权重，最后一块用 $Q_f$。$\bar R$ 约束速度跟踪误差，$\bar S$ 惩罚速度突变。与 [第 09 讲](stage09_velocity_qp.md) 一样展开 $\mathcal J/2$ 得

$$
\begin{aligned}
P&=G^T\bar QG+\bar R+D^T\bar SD,\\
c&=G^T\bar Q(X_0-X_r)-\bar R U_r-D^T\bar S b.
\end{aligned}
$$

把 $I,G,D$ 纵向堆叠分别限制速度、相对起点的位移、速度差。位置上下界要减 $X_0$，速度差上下界要加 $b$。固定步长和权重时，矩阵结构不变，可仅更新线性项与上下界并利用上次的解热启动。20 步对应 100 个变量，三个约束块共 300 行。

## 预见未来会怎样改变第一步

运行 `python docs/motion_lab.py optimization`。实验让 J1 的参考增量为 $0.02(1-\cos(4t))$ rad，保持首段参考完全相同。预测 1、5、20 步时，首个命令约为 0.00126、0.00498、0.00434 rad/s。增加时域既引入后续参考，也改变末端权重的位置，首步速度未必单调变化。

**验证顺序**　先对输出速度逐帧累加，检查与 `predicted_q` 一致。再用下一帧反馈减去一步预测，测量积分模型的误差。前者检验矩阵实现，后者检验模型能否描述执行器。提高终端权重会强调窗口末端的精度，单凭这一项无法保证闭环稳定或下一帧仍有可行解。

## 复现并比较

```powershell
python scripts/stage10_mujoco_linear_mpc.py --headless --output-dir data/stage10/n20
python scripts/stage10_mujoco_linear_mpc.py --headless --horizon 5 --output-dir data/stage10/n05
```

去掉 `--headless` 可打开窗口。默认运动 4 s、保持 1 s。采样时间由模型时间步和 `--control-substeps` 决定。默认 20 步，每步 20 ms，预测 0.4 s。每个目录包含 `linear_mpc_log.csv` 和 `metrics.json`。加 `--no-plot` 可跳过出图。

![五关节角度与各轴绝对跟踪误差](../assets/readme/linear-mpc.png)

左图为关节角，右图用对数轴显示绝对误差。第 4 秒后进入保持阶段。先看峰值出现在哪个关节，再区分运动段和保持段。

| 指标 | 一次默认无窗口运行 |
| --- | ---: |
| 样本数 | 250 |
| 最大关节绝对误差 | 0.0484° |
| 最大单轴 RMSE | 0.00351° |
| OSQP 平均求解时间 | 0.095 ms |
| MPC 调用平均耗时 | 0.202 ms |
| 最大约束违反量 | 0 |

JSON 中的关节误差单位为 rad。以上为本地仿真样本，耗时受环境影响。比较 N=5 与 N=20 时应保持步长、权重和目标不变，分别记录峰值误差与计算耗时。

[非线性运动学 MPC](../src/so101/control/mpc/nonlinear_kinematic_mpc.py) 是独立实验，需要 CasADi 与符号正运动学函数。阶段 10 和 16 均使用线性 MPC。

## 源码入口

[`stage10_mujoco_linear_mpc.py`](../scripts/stage10_mujoco_linear_mpc.py) · [`reference.py`](../src/so101/control/mpc/reference.py) · [`linear_velocity_mpc.py`](../src/so101/control/mpc/linear_velocity_mpc.py)

---

[← 速度级二次规划](stage09_velocity_qp.md)　 ·　[课程目录](README.md)　 ·　[运动工作台与真机标定 →](stage11_workbench.md)
