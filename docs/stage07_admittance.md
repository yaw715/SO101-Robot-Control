[课程目录](README.md)　 /　仿真控制　 /　07

# 07　导纳控制

**给机械臂一段恒力，松手后它应该停在哪里？**

## 把力变成运动参考

令 $z$ 为相对初始位置的虚拟位移。导纳模型先计算加速度，再积分得到参考速度和位置。

$$
M_d\ddot z+D_d\dot z+K_d z=F_{filtered}
$$

仿真默认各轴质量 1 kg、阻尼 25 N·s/m、刚度为零。理想连续模型对 1 N 恒力的稳态速度是 40 mm/s，时间常数约 40 ms。实际响应还受滤波、0.15 N 死区和限速影响。

```powershell
python scripts/stage7_admittance_basic_demo.py
python scripts/stage7_mujoco_admittance.py
```

第一个脚本单独看虚拟系统。第二个脚本把参考送入阻尼微分逆解，叠加姿态调节并生成关节位置目标。输入信号由 `external_force_profile` 合成。

| 时刻 | 输入 | 读图重点 |
| --- | --- | --- |
| 0–1 s | 零 | 初始稳定性 |
| 1–3 s | +X，1 N | 速度建立过程 |
| 3–4 s | −Y，1 N | 两个方向的过渡 |
| 4–6 s | 零 | 速度衰减，位移保留 |

**动手验证**　记录松手一秒后的位移，再在仿真中为三个方向加入小的正刚度。若有回程，说明虚拟弹簧提供了恢复力。真机的力输入来自估计，见 [阶段 13](stage13_hand_guiding.md)。

## 对一段力脉冲做解析预测

各向同性、各轴独立且未触发限幅时，只需研究一轴。零初值下对方程做拉普拉斯变换，位移导纳为 $Z(s)/F(s)=1/(ms^2+ds+k)$。若 $k>0$，恒力下的平衡位移为 $F/k$，自然频率 $\omega_n=\sqrt{k/m}$，阻尼比 $\zeta=d/(2\sqrt{mk})$。

令 $k=0$，把速度当作状态。施加恒力 $F_0$ 持续 $T$ 秒，记 $\tau=m/d$，从加力瞬间开始计时。

$$
\begin{aligned}
v(t)&=\frac{F_0}{d}(1-e^{-t/\tau}),\\
z(t)&=\frac{F_0}{d}[t-\tau(1-e^{-t/\tau})],\qquad 0\le t\le T,\\
v(T+t')&=v(T)e^{-t'/\tau},\qquad t'\ge 0.
\end{aligned}
$$

松手后再滑行 $\tau v(T)$。两段相加得 $z(\infty)=F_0T/d$。也可直接积分运动方程，初末速度均为零时 $d\Delta z=\int F\,dt$。质量影响起停过程，阻尼决定相同冲量下的总位移。

**代入仿真**　X 向 1 N 持续 2 s，理想位移为 80 mm。按向量模长扣除 0.15 N 死区后，有效恒力为 0.85 N，对应 34 mm/s 和 68 mm。单位直流增益低通会延迟响应，完整积分到尾部衰减时仍保留输入面积。加速度截断和工作区边界会破坏上述面积关系。

## 把微分方程写成循环

记采样周期为 $h$。对限幅、死区后的输入 $f_k$ 做一阶滤波，$\alpha=h/(0.03+h)$。接着先算速度，再用新速度更新位置。

$$
\begin{aligned}
\bar f_k&=(1-\alpha)\bar f_{k-1}+\alpha f_k,\\
a_k&=(\bar f_k-dv_k-k_s z_k)/m,\\
v_{k+1}&=v_k+h a_k,\qquad z_{k+1}=z_k+h v_{k+1}.
\end{aligned}
$$

这里 $k_s$ 表示刚度。零刚度、撤力且滤波尾项消失后，速度每步乘 $1-hd/m$。衰减需要 $0<hd/m<2$，若超过 1 会交替变号。默认参数下取 10 ms 得 0.75，取 60 ms 得 −0.5。这个判断只针对独立虚拟速度环。代码还限制加速度、速度和位移模长，到达球面时去掉向外速度分量，切向仍可移动。

## 从虚拟位移到五个电机

令 $x_r=x_{start}+z$，任务速度取 $\dot z+K_x(x_r-x)$。用 [第 02 讲](stage02_kinematics.md) 的阻尼逆 $J^\#$ 得

$$
\dot q_r=J^\#(\dot z+K_x(x_r-x))+(I-J^\#J)k_p(q_{post}-q).
$$

若 $JJ^\#\approx I$ 且关节能立即执行，误差近似满足 $\dot e=-K_xe$。默认 $K_x=4$ 时，跟踪误差时间常数约 0.25 s，明显长于虚拟质量的 40 ms。分别画出 $z$、$x-x_{start}$，即可分辨延迟来自虚拟系统还是执行层。

## 自查离散积分

运行 `python docs/motion_lab.py compliance`。脚本单独积分扣除死区后的 X 向力，省去滤波和限幅。1 ms 和 10 ms 两组在撤力瞬间分别走了 66.674、66.980 mm，最终都停在 68 mm。60 ms 一组只有 33 个完整加力步，实际作用 1.98 s，故终值为 $0.85\times1.98/25=67.32$ mm。此时速度极点为 −0.5，撤力后第一步会反向。这也解释了为什么比较离散控制器前要核对输入的总冲量。

## 源码入口

[`stage7_admittance_basic_demo.py`](../scripts/stage7_admittance_basic_demo.py) · [`stage7_mujoco_admittance.py`](../scripts/stage7_mujoco_admittance.py) · [`admittance.py`](../src/so101/control/admittance.py) · [`differential_ik.py`](../src/so101/control/differential_ik.py)

---

[← 重力补偿与扰动](stage06_gravity.md)　 ·　[课程目录](README.md)　 ·　[阻抗控制 →](stage08_impedance.md)
