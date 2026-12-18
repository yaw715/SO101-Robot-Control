[课程目录](README.md)　 /　环境准备

# 第一次运行 SO-101

以下命令使用 Windows PowerShell 与 Miniconda。已经克隆项目的读者从仓库根目录执行第三行及后续命令即可。前十讲的仿真实验无需机械臂。

```powershell
git clone https://github.com/yaw715/SO101-Robot-Control.git
cd SO101-Robot-Control
conda create -n so101_robotics -c conda-forge --strict-channel-priority python=3.12 pinocchio=4.1.0 numpy scipy matplotlib pandas pytest tk pip -y
conda activate so101_robotics
$env:PYTHONUTF8 = "1"
python -m pip install mujoco==4.1.0 osqp==1.1.3
python scripts/stage3_mujoco_playback_all.py
```

看到 MuJoCo 和轨迹面板后，在面板中点击 **执行**。关闭窗口后进入 [第 01 讲](stage01_models.md)，检查坐标系。无图形显示时可以直接运行下面两条命令。

```powershell
python scripts/check_model_consistency.py
python scripts/stage10_mujoco_linear_mpc.py --headless --no-plot
```

## 按用途增加依赖

| 需求 | 在同一环境中执行 |
| --- | --- |
| Stage 11、15、16、17 工作台及完整测试集 | `python -m pip install PySide6 pyserial` |
| 串口、编码器与 LeRobot | [真机准备](hardware.md) |
| 本地回归 | `python -m pytest tests -q` |
| 重建首页三联图 | `python docs/figures.py` |

Tk 面板与 PySide6 工作台都需要桌面显示。无窗口 MPC 只做数值实验。安装后若提示 `No module named so101`，先确认当前路径能看到 `pytest.ini`、`scripts` 和 `src`，再用已激活环境的 `python -m pytest`。PowerShell 重开后若重定向日志遇到 GBK 编码错误，在当前会话重新设置 `$env:PYTHONUTF8 = "1"`。

## 选择正确的模型

阶段 01～05 使用基础模型。阶段 06～10 的 MuJoCo 控制实验使用 `so101_new_calib_camera.urdf`，对应的 MuJoCo 模型也包含腕部相机和支架。请保留场景 XML、场景引用的机械臂 XML 和 `assets/` 目录之间的相对路径。

| 阶段 | 场景文件 | 控制方式 |
| :---: | :--- | :--- |
| 01–05 | `scene.xml` | 基础模型，用于轨迹回放与位置跟踪 |
| 06 | `scene_gravity_comp.xml` | 关节电机力矩控制，补偿重力 |
| 07 · 09 · 10 | `scene_admittance.xml` | 关节位置控制 |
| 08 | `scene_impedance.xml` | 关节力矩控制，在 `ee_site` 施加外力 |

模型默认随仓库分发。普通克隆无须额外下载。若报 mesh 路径错误，先核对 [SO101 模型目录](../third_party/SO-ARM100/Simulation/SO101/) 和大小写，再考虑下面的恢复流程。

<details>
<summary><strong>补齐模型文件 · PowerShell</strong></summary>

仅在缺少模型文件时使用。在项目根目录运行以下命令，从指定版本的 [SO-101 模型](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) 补齐缺失的文件，并生成缺少的控制场景。已有文件会保留。

```powershell
@'
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import xml.etree.ElementTree as ET

root = Path("third_party/SO-ARM100/Simulation/SO101")
with TemporaryDirectory() as tmp:
    repo = Path(tmp) / "SO-ARM100"
    subprocess.run(["git", "clone", "--filter=blob:none", "--sparse",
                    "https://github.com/TheRobotStudio/SO-ARM100.git", repo], check=True)
    subprocess.run(["git", "sparse-checkout", "set", "Simulation/SO101"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "141aea7bcac2744d92998e30268c413202a56f96"],
                   cwd=repo, check=True)
    source = repo / "Simulation/SO101"
    for file in source.rglob("*"):
        target = root / file.relative_to(source)
        if file.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)

for mode in ("admittance", "gravity_comp", "impedance"):
    scene = ET.parse(root / "scene.xml")
    arm = ET.parse(root / "so101_new_calib_camera.xml")
    name = f"so101_new_calib_camera_{mode}"
    scene.getroot().set("model", f"scene_{mode}")
    scene.find("include").set("file", name + ".xml")
    arm.getroot().set("model", name)
    if mode != "gravity_comp":
        site = arm.find(".//site[@name='gripperframe']")
        parent = arm.find(".//site[@name='gripperframe']/..")
        ET.SubElement(parent, "site", name="ee_site", pos=site.get("pos"),
                      quat=site.get("quat"), size="0.005", rgba="1 0 0 1")
    if mode != "admittance":
        for motor in arm.findall("./actuator/position"):
            motor.tag = "motor"
            motor.set("name", "tau_" + motor.get("joint"))
            motor.set("gear", "1")
    for tree, stem in [(arm, name), (scene, f"scene_{mode}")]:
        path = root / (stem + ".xml")
        if not path.exists():
            tree.write(path, encoding="utf-8")
'@ | python -
```

</details>

[进入第 01 讲 →](stage01_models.md)
