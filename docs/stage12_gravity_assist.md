[课程目录](README.md)　 /　真机与交互　 /　12

# 12　位置环重力辅助

**位置舵机只接受目标角度，怎样让它承担一部分重力？**

## 等效弹簧近似

把舵机在工作点附近的静态响应近似为 $\tau\approx K_s(q_{cmd}-q)$。已知模型预测的重力矩后，在保持参考上加一个小角度偏置。

$$
\Delta q_i=\operatorname{clip}\left(\alpha\frac{g_i(q)}{K_{s,i}},-\delta,\delta\right)
$$

力矩除以等效刚度得到弧度。阶段 06 直接向仿真电机写入力矩，这里输出的是角度。摩擦、回差和舵机内部控制都会影响近似效果。

## 单轴静力平衡与残余下垂

在一个姿态附近，把减速器和位置环折算到输出轴。用 $I$ 表示局部等效惯量，$B$ 表示等效阻尼，$K_{real}$ 表示实际刚度，$q_r$ 表示期望保持角。忽略摩擦时，

$$
I\ddot q+B\dot q+g(q)=K_{real}(q_r+\Delta q-q)+\tau_{ext}.
$$

无外力、无截断且 $\Delta q=\alpha\hat g/K_s$ 时，静止误差满足

$$
q_r-q=\frac{g(q)}{K_{real}}-\alpha\frac{\hat g(q)}{K_s}.
$$

若模型和刚度准确，剩余误差为未补偿时的 $1-\alpha$ 倍。刚度估低会给出过大的偏置。以相机模型零位 J2 为例，运行 `python docs/motion_lab.py dynamics --camera` 得 $g_2\approx-0.621$ N·m。取 $K_s=16$ N·m/rad、$\alpha=0.6$，算出 −0.0233 rad，即 −1.33°。若偏置上限为 2°，该刚度下最多模拟约 0.559 N·m 的附加力矩。实际输出还取决于内部位置环。

## 为什么不能每帧照抄实测角再加偏置

若每帧都设 $q_{cmd}=q+\Delta q$，代回上式后，固定参考产生的恢复力消失。任何持续的重力估计误差都可能导致慢速爬行。程序在停稳时记下位置环的实际静差。令 $b(q)$ 为截断后的重力偏置，$u$ 为当前命令，记录

$$
r=u_{stop}-q_{stop}-b(q_{stop}),\qquad e=q+b(q)+r-u.
$$

原姿态下 $e=0$。开始跟随后，程序从 $e$ 的幅值扣掉半个拖动死区，按允许的行程裁剪得到 $e_{free}$，再做一阶更新

$$
u_{next}=u+(1-e^{-h/0.06})e_{free}.
$$

周期 20 ms 时每次约跟进剩余自由误差的 28.3%，随后还受速度限制。停止跟随后重新记录静差。**读日志时**，若不触碰也在持续跟随，先检查 $r$ 是否在静止状态建立。若目标已保持而反馈仍变化，重点看负载和舵机保持能力。

## 从离线到实机

```powershell
python scripts/stage12_gravity_comp.py --offline-deg 0 -20 40 -20 0
```

先算一组离线姿态的重力矩。完成 [硬件准备](hardware.md) 后再读取总线。

```powershell
python scripts/stage12_gravity_comp.py --once
```

沿用 `config/local/movej.json` 的串口、ID 和标定参数，通过 [FT-SCS 读指令](https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/) 直接读取型号、固件、模式、使能和位置，无需 LeRobot。去掉 `--once` 可连续打印，按 Ctrl+C 退出。离线命令不访问串口。

与阶段 6 共用 `so101_new_calib_camera.urdf`，含 20 g 支架和 15 g 相机，夹爪按 0 rad 计算。默认只读。加上 **`--run` 会使能五轴并写入位置目标**。先关闭工作台、托稳空载机械臂、留出运动空间，确保能直接断电。确认读数与实际姿态一致后再短时试运行。

```powershell
python scripts/stage12_gravity_comp.py --run --seconds 10
```

等到显示“可拖动”再轻推，逐轴超过 0.8° 开始跟随，停稳约 0.25 秒后保持新参考。单次连续拖动超过 30° 会停止跟随，长距离请分段停稳。去掉 `--seconds 10` 可持续运行。Ctrl+C 或超时只停止发送，舵机保留最后的目标和使能状态，通信中断时无法保证保持。

根据 [STS 内存表](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) 使用位置模式。补偿偏置为 `gain × g(q) / K`，并结合停稳时的位置偏差修正。默认 `--gain 0.6`、`--max-offset 2`（度）、`--deadband 0.8`（度）。`--stiffness 16 16 16 16 16` 为 J1–J5 等效刚度初估（N·m/rad），没有经过实机标定，不会写入 PID。若有漂移或振荡，先托稳、停止，再降低补偿比例。

**练习**　在离线命令中只改变肘关节角度，比较肩关节的重力矩。原因是肘部构型改变了下游质量相对肩关节的力臂。

## 源码入口

[`stage12_gravity_comp.py`](../scripts/stage12_gravity_comp.py) · [`gravity_assist.py`](../src/so101/control/gravity_assist.py) · [`position_loop.py`](../src/so101/hardware/position_loop.py)

---

[← 运动工作台与真机标定](stage11_workbench.md)　 ·　[课程目录](README.md)　 ·　[无力传感器导纳 →](stage13_hand_guiding.md)
