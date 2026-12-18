[课程目录](README.md)　 /　真机与交互　 /　14

# 14　位置阻抗与电流闭环

**要让末端被推开后回到平衡点，控制器最终能给舵机发送什么？**

## 先选执行接口

先完成 [硬件准备](hardware.md)。两个程序都以启动附近的姿态作为平衡参考，输出量和退出行为不同。

| 程序 | 控制链 | 停止时 |
| --- | --- | --- |
| `stage14_impedance.py` | 虚拟恢复力 → 关节力矩 → 有限的位置偏置 | 可能继续保持 |
| `stage14_current_pwm.py` | 五轴阻抗 → 目标电流 → 电流 PI → PWM | 尝试断使能，可能下落 |

## 两种接口怎样实现同一个恢复意图

从 [第 08 讲](stage08_impedance.md) 的 XYZ 阻抗出发。小位移时 $\delta x\approx J_v\delta q$，故关节恢复力矩近似为

$$
\tau_s\approx-J_v^TK_xJ_v\delta q,\qquad K_q=J_v^TK_xJ_v.
$$

$K_q$ 是五阶矩阵，秩最多为 3。若 $\delta q$ 在位置零空间里，末端弹簧几乎感觉不到这一扰动。要求 XYZ 回到中心与要求五个关节都回到原角度有不同的自由度需求。比较两种 profile 时，分别记录 $\|x-x_0\|$ 和各关节偏差。

位置接口记录初始保持量 $b=u_0-q_0$。忽略附加调姿项，XYZ 模式的计算目标为

$$
u^*=q+b+\mathrm{clip}\left(K_s^{-1}[g(q)-g(q_0)+J_v^TF_c],\,-\delta,\delta\right).
$$

初始保持量已承担起始姿态的负载，故只加入重力变化。各轴偏置限制为 2°，目标还需经过变化率限制。若某轴需要 0.1 N·m 的增量，刚度 16 N·m/rad 时换算得 0.358°，约四格。通过这条链可以解释为什么很小的恢复力会淹没在摩擦与量化中。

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

## 顺着 Run37 的单位追踪一次 PWM 输出

从直流电机近似式 $L\dot i+Ri+k_e\omega=V$、$\tau_m=k_t i$ 出发，同一占空比下，转速改变会改变反电势和电流。电流反馈能纠正部分误差。减速器摩擦、效率、测量分辨率依然影响输出轴力矩，不能仅凭电流推断接触力。

1. **外环**　`run37.py` 对俯仰轴 J2–J4 使用拟合关系。令 $r$ 为处理重力和反馈等项后的请求量，$a$ 为该轴拟合系数，则 $i^*=-\mathrm{sgn}(r)(r/a)^2$。J1、J5 将归一化反馈和附加修正之和乘以负的摩擦电流系数。两类输入的单位不同，负号沿用驱动映射。
2. **前馈**　`current_loop.py` 依据方向选择系数 $f$，从目标电流幅值计算 $n_{ff}=30\sqrt{|i^*|/f}$ 并限幅。这里电流目标以 mA 表示，PWM 满量程为 1000 计数。
3. **反馈**　方向稳定且反馈检查通过后，用至多五个电流幅值样本的均值 $\bar i$，将误差换成 A，计算暂定积分与占空比。

$$
e=10^{-3}(|i^*|-\bar i),\qquad
I'=I+100he,\qquad
d_{raw}=10^{-3}n_{ff}+2e+I'.
$$

**手算抗积分饱和**　假设已进入反馈阶段，误差为 2 mA、周期 4 ms、原积分为零、前馈为 20 格。比例贡献 0.004，积分候选为 0.0008，合计请求 24.8 格。若上帧为 15 格且上限足够，每帧最多增 5 格，实际只能到 20 格。此时 $(d_{raw}-d)e>0$，继续积分会加深饱和，因此放弃本次积分更新。允许更新时积分仍限制在 ±0.007。换向会先清空积分与采样历史，并经零输出检查。这个算例用于阅读回放数据，未给定实机输出参数。

## 源码入口

[`stage14_impedance.py`](../scripts/stage14_impedance.py) · [`stage14_current_pwm.py`](../scripts/stage14_current_pwm.py) · [`stage14_replay_current.py`](../scripts/stage14_replay_current.py) · [`arm_impedance.py`](../src/so101/control/arm_impedance.py) · [`run37.py`](../src/so101/control/run37.py) · [`current_loop.py`](../src/so101/control/current_loop.py)

---

[← 无力传感器导纳](stage13_hand_guiding.md)　 ·　[课程目录](README.md)　 ·　[真机 QP 跟踪 →](stage15_hardware_qp.md)
