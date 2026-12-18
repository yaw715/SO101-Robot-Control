# Run37 five-axis impedance and current control

Based on [huowangque/so101-impedance-control](https://github.com/huowangque/so101-impedance-control/tree/e0772798963a0a754cec1056d291998e14315af0), commit `e0772798963a0a754cec1056d291998e14315af0`, under the [Apache License 2.0](LICENSE).

[run37.py](../../src/so101/control/run37.py) adapts controller/forearm_law.py, gravity.py and upright_control.py. [current_loop.py](../../src/so101/control/current_loop.py) adapts the upstream current filter, feedforward and PI. The local [driver](../../src/so101/hardware/current_pwm.py) handles serial I/O and shutdown.

The three original files are runs/current_arm/bent.json, runs/five_axes.json and runs/upright_current/run37/selected.json. The replay tool derives feed_ma.json from pulse01 through pulse03 in negative, positive order per axis. The original recordings are not bundled.

## Reproduce the controller comparison

From the project root with the Python environment active, point the replay tool at a checkout of the upstream commit above. It opens no serial port.

```powershell
python scripts/stage14_replay_current.py C:/path/to/so101-impedance-control --full
```

With --full the replay computes current targets from the recorded joint and reference angles using the original model. It checks the fitted feedforward coefficients and compares every PWM command against runs/upright_current/run37/current.csv.gz. All 161,400 commands matched across 32,280 frames. Omit --full for the inner loop alone.

## 本机 PWM 实验

已有本机采集文件时，先执行只读检查。

```powershell
python scripts/stage14_current_pwm.py --profile run37
```

首次部署缺少 `config/local/current_pwm.json` 时用 `--capture-config` 采集。Run37 核对本机 ID、phase、偏移、movej.json 和相机 URDF 指纹，忽略模板的空项。当前适配范围为型号 777、固件 3.10、ID 1 至 5、phase 12、位置方向全部 +1。J1 和 J5 按摩擦电流换算，J2 至 J4 使用平方反算，五轴沿用上游负向 PWM 映射。只读估算无法验证实际电流响应或极性。

真机以启动姿态为平衡点，用 so101_new_calib_camera.xml 计算重力与雅可比。保留本机 150 PWM、200 mA、26°/s 和 8 ms 保护，电压检查范围 10 至 12.6 V。没有自动起降流程。先按[上游硬件说明](https://github.com/huowangque/so101-impedance-control/blob/main/docs/hardware.md)核对实物与关节方向，确认电流反馈有效、有独立支撑和紧急断电手段后，才可在断使能的位置模式下执行短时空载试验。退出会失去支撑。

```powershell
python scripts/stage14_current_pwm.py --profile run37 --run --seconds 2
```

### 手推实验与速度保护

`--seconds` 可设为 0.1–200 秒，默认 2 秒。确认空载接管稳定后，才进行有人看护的手推实验。

```powershell
python scripts/stage14_current_pwm.py --profile run37 --run --push --seconds 10
```

| 模式 | 首秒 | 之后（含回程） |
| --- | ---: | ---: |
| 默认 | 26°/s | 26°/s |
| Run37 加 `--push` | 26°/s | 40°/s |

任一关节的九帧拟合速度或滤波速度超过阈值都会中止实验。报错会列出关节编号、带方向的速度、阈值和启动后的时间。程序无法识别是否有人施力。未触碰时若自行加速、下落或振荡，请停机排查，勿放宽阈值。

## 自定义本机参数

默认 `--profile local` 使用 JointReturn 和本机标定表。只有这个分支需要填写以下字段。

| 本机字段 | 含义 |
| --- | --- |
| `drive_sign` | 按 J1 至 J5 排列，模型正力矩对应的 PWM 方向，逐轴实测 +1 或 -1。与编码器方向分开 |
| `pitch_nm_per_sqrt_ma` | J2、J3、J4 的力矩幅值除以电流幅值平方根，单位 N·m/√mA |
| `rotation_ma_per_nm` | J1、J5 的等效电流增益，单位 mA/(N·m)。本项目输出单位为 N·m，上游归一化摩擦电流不能直接填入 |
| `feed_ma` | 每轴一对负、正向系数 b，按同向稳态样本拟合电流幅值 I(mA) = b × (PWM/30)² |
| `pwm_limit` | 五轴独立整数计数上限，每个计数 0.1%，程序最多接受 150。上限不是推荐值 |
| `current_limit_ma` | 五轴请求与反馈电流绝对值停发阈值，单位 mA，最多 200 |
| `voltage_v` | 本机允许的最低和最高电压，单位 V |

仅在有独立机械支撑、外部断电手段、已确认电流反馈和驱动方向且完成本机标定的台架上使用 `--run`。五轴须处于断使能的位置模式，EEPROM 锁定，44 号目标为零。实验使用启动角度，保留相机重力模型，目标周期 4 ms，超过 8 ms 退出。默认 2 秒，`--seconds` 允许 0.1 至 200 秒。切换至 33 号运行模式 2 与 40 号阻尼输出 2 含义不同。实验结束时尝试 PWM 清零、断使能、恢复位置模式并回读，不会自动回到位置保持。机械臂可能下落。通信中断、进程卡死或断电时软件不能保证清零或保持。Windows 调度和 USB 时延可能不满足时序。此分支未在实机验证。
