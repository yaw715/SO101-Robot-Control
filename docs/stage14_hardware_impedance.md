[课程目录](README.md)　 /　真机与交互　 /　14

# 14　位置阻抗与电流闭环

**要让末端被推开后回到平衡点，控制器最终能给舵机发送什么？**

## 先选执行接口

先完成 [硬件准备](hardware.md)。两个程序都以启动附近的姿态作为平衡参考，输出量和退出行为不同。

| 程序 | 控制链 | 停止时 |
| --- | --- | --- |
| `stage14_impedance.py` | 虚拟恢复力 → 关节力矩 → 有限的位置偏置 | 可能继续保持 |
| `stage14_current_pwm.py` | 五轴阻抗 → 目标电流 → 电流 PI → PWM | 尝试断使能，可能下落 |

## A　位置环阻抗

沿用相机版模型和 `config/local/movej.json`。静止调零后的末端 XYZ 为固定平衡点。轻推后松手，控制器尝试回到该点。只读预览要求五轴已使能并静止。加上 `--run` 后的命令会使能五轴并发送位置目标，请空载、清空回弹路径、托稳并准备好独立断电。

```powershell
python scripts/stage14_impedance.py --seconds 5
python scripts/stage14_impedance.py --profile joint --seconds 5
```

**可选关节阻抗**。默认 `--profile xyz` 保留阶段 8 的末端阻抗。`--profile joint` 参考 [huowangque 的 run37 控制原理](https://github.com/huowangque/so101-impedance-control/blob/main/docs/control.md) 独立实现五轴非线性弹簧阻尼。推开时降低阻力，回程中段减小阻尼，接近中心时恢复制动。仅在末端已从峰值回撤后加入最多 0.2 N 的虚拟位置修正。该脚本通过位置环输出关节目标。XYZ 刚度、阻尼参数仅适用于 `xyz`。`joint` 下的 0.2 N 仅指修正项，3 N 限制仅用于 `xyz`，均不代表实际接触力。此前有振荡时先只读检查，确认静止稳定后才进行短时空载实验。

确认位置反馈可信后，以下命令会实际输出位置目标。一次只运行一项。

```powershell
python scripts/stage14_impedance.py --run --seconds 10
python scripts/stage14_impedance.py --profile joint --run --seconds 5
```

复用阶段 8 的弹簧、阻尼和零空间姿态控制。`--stiffness 40 40 50` 单位 N/m，`--damping 8 8 10` 单位 N·s/m。`--servo-stiffness` 为五轴等效刚度估值，默认各 16 N·m/rad。计算力矩及相对重力变化换算为位置偏置，附加偏置最多 2°。3 N 仅限制虚拟力，不能测量或限制实际接触力。摩擦、刚度误差和编码器量化会造成回位残差。不再限制相对起点的位移和关节偏转，请为回弹预留完整路径。退出不会主动回零或卸力，舵机可能继续执行最后目标。

保持不动时不额外增强回拉。若末端 Z 轴在 2 秒内出现 4 次至少 2 mm 的反向移动，程序停止发送新目标，舵机仍可能保持最后指令。手动反复推拉也可能触发该保护。

## B　Run37 电流环

[Run37 移植版](../third_party/run37/README.md) 将五轴阻抗外环、电流 PI 内环和 PWM 输出串联，以启动姿态为平衡点，使用本机编码器偏移和带相机模型。使用上游原模型离线回放时，161,400 条 PWM 指令全部匹配。

```powershell
python scripts/stage14_current_pwm.py --profile run37
```

首次部署时用 `--capture-config` 创建 `config/local/current_pwm.json`。上面的命令只读检查偏移并估算保持电流。添加 `--run` 前，先核实驱动方向与电流反馈，空载支撑机械臂并准备独立断电手段。启动时五轴应处于断使能的位置模式。**退出时会断使能，机械臂可能下落。**

`--seconds` 默认 2 秒，可设为 0.1–200 秒。确认空载稳定后，有人手推实验可用 `--run --push`。首秒速度停机阈值为 26°/s，之后为 40°/s，松手回程也适用。未触碰时若出现异常运动，请停机排查。

俯仰三轴使用力矩与电流平方根的辨识关系，底座和腕转使用相对摩擦尺度。内环根据反馈误差更新 PI，并叠加按驱动方向拟合的前馈。把位置偏置的系数直接复制到 PWM 分支会混淆单位。

**离线练习**　按 [Run37 数据及许可说明](../third_party/run37/README.md) 取得上游固定版本。在本地检出目录替换下方示例路径。加 `--full` 会从关节角重算整个外环。

```powershell
python scripts/stage14_replay_current.py C:/path/to/so101-impedance-control --full
```

回放验证实现与记录的一致性。它无法验证本机的电流极性、供电、通信时延和机械零位。

## 源码入口

[`stage14_impedance.py`](../scripts/stage14_impedance.py) · [`stage14_current_pwm.py`](../scripts/stage14_current_pwm.py) · [`stage14_replay_current.py`](../scripts/stage14_replay_current.py) · [`arm_impedance.py`](../src/so101/control/arm_impedance.py) · [`run37.py`](../src/so101/control/run37.py) · [`current_loop.py`](../src/so101/control/current_loop.py)

---

[← 无力传感器导纳](stage13_hand_guiding.md)　 ·　[课程目录](README.md)　 ·　[真机 QP 跟踪 →](stage15_hardware_qp.md)
