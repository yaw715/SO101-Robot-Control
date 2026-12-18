[课程目录](README.md)　 /　真机与交互　 /　12

# 12　位置环重力辅助

**位置舵机只接受目标角度，怎样让它承担一部分重力？**

## 等效弹簧近似

把舵机在工作点附近的静态响应近似为 $\tau\approx K_s(q_{cmd}-q)$。已知模型预测的重力矩后，在保持参考上加一个小角度偏置。

$$
\Delta q_i=\operatorname{clip}\left(\alpha\frac{g_i(q)}{K_{s,i}},-\delta,\delta\right)
$$

力矩除以等效刚度得到弧度。阶段 06 直接向仿真电机写入力矩，这里输出的是角度。摩擦、回差和舵机内部控制都会影响近似效果。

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
