[课程目录](README.md)　 /　真机准备

# 从编码器到关节角

> [!WARNING]
> 首次调试请卸下负载、托稳机械臂并清空运动范围，确保可独立切断电源。仿真预演不包含完整的碰撞、线缆和负载检查。软件停止按钮依赖进程与通信。请勿使用未经核对的标定文件。

## 1　安装通信依赖

先完成[仿真环境](setup.md)。Stage 11 工作台、Stage 15/16 的读取按钮及 Stage 17 移至起姿使用 LeRobot。多个实时控制循环直接使用 pySerial。一个串口同时只开一个程序。

```powershell
python -m pip install PySide6 pyserial "lerobot[feetech]==0.7.1"
New-Item -ItemType Directory -Force config/local
if (!(Test-Path config/local/movej.json)) {
    Copy-Item config/movej.example.json config/local/movej.json
}
```

## 2　填写本地副本

五轴数组按 J1 到 J5 排列，依次为 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`。夹爪不在数组里。

按上文的关节顺序编辑[模板](../config/movej.example.json)的本机副本 `config/local/movej.json`，填好后重启。该文件由 Git 忽略。未标定时，**读取真机位置** 可按默认 ID 1～5 读取原始计数，真机执行按钮禁用。

| 配置项 | 含义 |
| --- | --- |
| `port`、`motor_ids` | 本机串口与五个舵机 ID，排除夹爪 |
| `reference_counts`、`reference_deg` | 同一已知姿态下的编码器计数与模型关节角度（度） |
| `signs` | 计数增加时关节角增大填 1，减小填 −1 |
| `min_counts`、`max_counts` | 实测可用单圈范围，端点距参考位均须小于 2048 个计数，不跨零 |
| `velocity_deg_s`、`acceleration_deg_s2`、`jerk_deg_s3` | 实机各轴规划限值，单位分别为 °/s、°/s²、°/s³。理想梯形速度在切换点无有限加加速度 |
| `goal_tolerance_deg` | 到位时每个关节允许的偏差，模板为 1°。要求大于 0°、小于 5°。Stage 17 推荐起姿另取更严格的值 |

这是应用层的关节映射。LeRobot 的标定 JSON 与这里的字段不同，不能直接改名替换。不要提交 `config/local/` 或把模板中的 `null` 当作零。

## 3　把计数映射到模型

对每个关节，从已知姿态的参考角 $q_0$ 和计数 $c_0$ 出发，单圈编码器采用下式。

$$
q=q_0+s(c-c_0)\frac{2\pi}{4096},\qquad s\in\{-1,1\}
$$

1. 关闭占用串口的上位机。打开 [Stage 11](stage11_workbench.md)，核对端口、ID 和原始计数。
2. 记录同一物理姿态对应的模型角度和计数。在有支撑的情况下核对每个关节的正方向，确认虚拟模型与机械臂一致。
3. 从实际可用范围中选取保守的单圈上下界，并填入运动限值。更换舵机、改变零偏或重新装配后重新核对。模板未提供通用限速值。
4. 重启工作台。先读位置，再仿真一个小幅单轴动作。只读与模型一致后，才进行短距离空载试验。

## 4　看清退出状态

| 入口 | 启动与退出行为 |
| --- | --- |
| 11、15、16、17 工作台 | 启动不打开串口。真机执行按钮可能直接使能。停止后舵机可能保持最后目标 |
| 12、13、14 位置控制 | 默认诊断或只读，部分模式要求已使能。加 `--run` 会运动。临时增益或阻尼实验另见各章 |
| 14 PWM | 独立分支，另需校验电流参数。退出时尝试清零、断使能并恢复位置模式，必须提供独立机械支撑 |

**出错时**　跟踪误差看已发指令与反馈，到位超时看最后目标、偏差及 Moving 状态。收紧容差只改变成功条件。遇到方向错误、非预期运动或振荡，先停止并检查映射和机构。不要靠放宽阈值来处理方向问题。

[从第 11 讲开始 →](stage11_workbench.md)
