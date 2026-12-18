<p align="center">
  <a href="README.md">English</a> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp; / &nbsp; <strong>日本語</strong>
</p>
最初のコマンドで QP ワークベンチを開きます。スライダーで目標を設定するか、最大 5 点を番号順に実行します。保存と削除はステージ 11 にも反映されます。MoveJ は 4 方式、MoveL は姿勢拘束の有無を選べます。シミュレーションと実機は速度 QP で追従します。次のコマンドは実機の位置を読み、従来の正弦波をプレビューします。
![SO-101 Robot Control — Pinocchio × MuJoCo](assets/readme/so101.png)

<p align="center">
  <a href="#start">クイックスタート</a> &nbsp; · &nbsp;
  <a href="#experiments">実験ガイド</a> &nbsp; · &nbsp;
  <a href="#scenes">制御用シーン</a> &nbsp; · &nbsp;
  <a href="#mpc">線形 MPC の計測結果</a> &nbsp; · &nbsp;
  <a href="#hardware">実機のフィードバック</a>
</p>

**SO-101 Robot Control** は、SO-101 のアーム 5 関節を対象とした Python の実験集です。Pinocchio で運動学と動力学を計算し、MuJoCo で制御指令を実行して、目標軌道と実際の応答を比較できます。グリッパは別に扱います。

<a name="start"></a>

## クイックスタート

以下は **Windows 11、PowerShell、Miniconda** での手順です。シミュレーションに実機は不要です。クローン後はリポジトリのルートで作業します。

```powershell
git clone https://github.com/yaw715/SO101-Robot-Control.git
cd SO101-Robot-Control
conda create -n so101_robotics -c conda-forge --strict-channel-priority python=3.12 pinocchio=4.1.0 numpy scipy matplotlib pandas pytest tk pip -y
conda activate so101_robotics
python -m pip install mujoco==4.1.0 osqp==1.1.3
```

XML、URDF、`assets/` のメッシュが `third_party/SO-ARM100/Simulation/SO101/` にそろっていれば、そのまま実行できます。ファイルが不足している場合は[モデルの復元](#recovery)を参照してください。

**対話式の軌道再生を試す**

```powershell
python scripts/stage3_mujoco_playback_all.py
```

軌道の種類を選び、スライダーで 5 関節の目標角度を度単位で設定し、**执行**（実行）を押します。**复位**（リセット）で目標値を保ったまま初期姿勢に戻せます。軌道を切り替えて同じ動作を再生すると、加速と減速の違いを確認できます。

<a name="experiments"></a>

## 実験ガイド

各 MuJoCo スクリプトは対応する[シーン](#scenes)を自動で選択します。リポジトリのルートから実行してください。

| ステージ | 実験内容 | 実行スクリプト |
| :---: | :--- | :--- |
| 01 | 両モデルの手先位置と姿勢を照合 | [URDF ↔ MJCF](scripts/check_model_consistency.py) |
| 02 | 有限差分でヤコビ行列を検証し、逆運動学を解く | [FK · Jacobian](scripts/stage2_test_kinematics.py) · [IK](scripts/stage4_pose_ik_demo.py) |
| 03 | 3 次・5 次多項式、台形速度、S 字軌道を比較 | [軌道比較](scripts/stage3_trajectory_demo.py) · [MuJoCo](scripts/stage3_mujoco_playback_all.py) |
| 04 | 関節空間の移動と姿勢補間を伴う直線経路を計画 | [MoveJ](scripts/stage4_movej_demo.py) · [MoveL](scripts/stage4_movel_demo.py) · [MoveL + 姿勢](scripts/stage4_movel_pose_demo.py) |
| 05 | MoveJ の追従と質量行列・重力項・非線形項の比較 | [位置追従](scripts/stage5_position_tracking.py) · [動力学](scripts/stage5_dynamics_compare.py) |
| 06 | 重力トルクを算出し、外乱下で重力補償を検証 | [重力トルク](scripts/stage6_gravity_torque_demo.py) · [MuJoCo](scripts/stage6_mujoco_gravity_comp.py) |
| 07 | アドミッタンス制御でフィルタ処理した外力から目標運動を生成 | [基本モデル](scripts/stage7_admittance_basic_demo.py) · [MuJoCo](scripts/stage7_mujoco_admittance.py) |
| 08 | インピーダンス制御で手先の復元力を関節トルクに変換 | [基本モデル](scripts/stage8_impedance_basic_demo.py) · [MuJoCo](scripts/stage8_mujoco_impedance.py) |
| 09 | 関節と作業空間の制約下で XY 平面のリサージュ曲線に追従 | [速度レベル QP](scripts/stage9_mujoco_qp_velocity.py) |
| 10 | 有限区間の関節速度を逐次最適化し、5 次多項式軌道に追従 | [線形 MPC](scripts/stage10_mujoco_linear_mpc.py) |
| 11 | MoveJ（4 種類の軌道）と MoveL（手先の直線移動）のプレビュー、シミュレーション、実行 | [MoveJ / MoveL GUI](#hardware) |
| 12 | 位置制御による重力補償と手動誘導 | [CLI](scripts/stage12_gravity_comp.py) |
| 13 | 関節角から手先の外力を推定する三次元アドミッタンス制御 | [CLI](scripts/stage13_admittance.py) |
| 14 | 実機のインピーダンス制御 | [XYZ · Joint](scripts/stage14_impedance.py) · [PWM](scripts/stage14_current_pwm.py) |
| 15 | 実機の速度レベル QP 軌道追従 | [QP](scripts/stage15_qp_velocity.py) |
| 16 | 実機の線形 MPC 軌道追従 | [MPC](scripts/stage16_linear_mpc.py) |

**ソースコード** · [運動学](src/so101/model/pinocchio_model.py) → [軌道生成](src/so101/planning/) → [動作計画](src/so101/motion/motion_planner.py) → [動力学](src/so101/dynamics/) → [制御器](src/so101/control/)

[関節の順序](config/robot_config.py)は `shoulder_pan` → `shoulder_lift` → `elbow_flex` → `wrist_flex` → `wrist_roll` です。[デモの設定](config/motion_limits.py)はラジアン、メートル、秒を使います。

<a name="scenes"></a>

## 制御用シーン

ステージ 01〜05 は基本モデルを使用します。06〜10 では `so101_new_calib_camera.urdf` と、同じ手首カメラと取付具を含む MuJoCo モデルを組み合わせます。シーン XML、参照先のアーム XML、`assets/` の相対パスを維持してください。

| ステージ | シーン | 制御方式 |
| :---: | :--- | :--- |
| 01–05 | `scene.xml` | 軌道再生と位置追従用の基本モデル |
| 06 | `scene_gravity_comp.xml` | 関節モータのトルクによる重力補償 |
| 07 · 09 · 10 | `scene_admittance.xml` | 関節位置指令 |
| 08 | `scene_impedance.xml` | 関節トルク指令と `ee_site` への外力 |

<a name="recovery"></a>

<details>
<summary><strong>モデルの復元 · PowerShell</strong></summary>

ファイルが不足している場合だけ、リポジトリのルートで実行してください。指定リビジョンの [SO-101 モデル](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101) から不足分をコピーし、欠けている制御用シーンを生成します。既存のファイルは保持されます。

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

<a name="mpc"></a>

## 線形 MPC の計測結果

5 関節の追従実験には `scene_admittance.xml` を使用します。[目標軌道](src/so101/control/mpc/reference.py)はゼロ姿勢から 4 秒で **[20°, −15°, 25°, −20°, 15°]** に達し、1 秒間保持します。[制御器](src/so101/control/mpc/linear_velocity_mpc.py)は 20 ms ごとに 0.4 秒先までの 20 ステップの関節速度を最適化し、先頭の指令を適用します。

```powershell
python scripts/stage10_mujoco_linear_mpc.py --headless
```

`--headless` を外すと動作を観察できます。`data/stage10/linear_mpc/` に `linear_mpc_log.csv`、`metrics.json` と 2 枚のグラフが保存されます。実験ごとに保存先を変えるには `--output-dir` を指定します。

![5 秒間の関節角度と追従誤差の絶対値](assets/readme/linear-mpc.png)

左図はシミュレーションでの関節角度です。右図は追従誤差の絶対値を対数軸で示し、4 秒以降の網掛け部分で姿勢保持中の微小な変化を確認できます。

| 指標 | 計測値 |
| :--- | ---: |
| 全関節での最大絶対誤差 | 0.0484° |
| 各関節の RMSE の最大値 | 0.00351° |
| OSQP の平均求解時間 | 0.129 ms |
| `mpc.solve()` の平均処理時間 | 1.619 ms |
| 報告された制約違反量の最大値 | 0 |

ローカルでのシミュレーション 1 回分、250 サンプルの結果です。最大絶対誤差と最大 RMSE はいずれも `shoulder_lift` で記録しました。処理時間は実行環境に依存し、画面更新を含みません。

実験用の[非線形運動学 MPC](src/so101/control/mpc/nonlinear_kinematic_mpc.py)には CasADi と、利用者が用意する記号式の順運動学関数が必要です。ステージ 10 のデモは OSQP で線形 MPC を解きます。

<a name="hardware"></a>

## MoveJ / MoveL ワークベンチと実機フィードバック

```powershell
python -m pip install PySide6
python scripts/stage11_motion_workbench.py
```

[ワークベンチ](scripts/stage11_motion_workbench.py)には MuJoCo を内蔵しています。スライダーまたは数値入力で 5 関節の目標を確認し、S 字、台形速度、3 次・5 次多項式から選んで **仅仿真执行**（シミュレーション）を押します。ゼロ姿勢または最後に同期した姿勢から再生し、手先の軌跡を水色で表示します。プレビューとシミュレーション中はシリアル通信を行いません。

**動作モードの選択**

モデル上部で **MoveJ** と **MoveL** を切り替えます。MoveJ は 5 軸の関節角を目標とします。MoveL はスライダーや保存した点から目標位置・姿勢を求め、S 字速度パターンで直線移動します。既定では XYZ のみを拘束します。**约束末端姿态** を選ぶと各区間の始点から目標まで姿勢も補間します。5 軸で制約を満たせない場合、計画は失敗し、XYZ のみの動作には自動で切り替わりません。

姿勢を拘束する MoveL では、各点の逆運動学と最終経路の検証に位置 1 mm、姿勢 2.5° の許容誤差を適用します。

XYZ のみの逆運動学では、関節限界まで 10° 未満になると限界に向かう動きの重みを下げます。解が得られない場合は経路上のサンプル番号と限界まで 1° 未満の関節を表示します。

**ウェイポイントの保存と連続実行**

関節角を調整し、1～5 番のスロットを選んで **保存目标**（保存）または **覆盖目标**（上書き）を押します。次回起動時に `config/local/movej_points.json` から自動で読み込みます。点をクリックすると目標姿勢をプレビューできます。関節角を手動で調整した場合も単点モードに戻ります。

**按编号连续执行** にチェックを入れ、**连续仿真执行**（シミュレーション）または **真机连续执行**（実機）を押すと、空きスロットを飛ばして番号順に一度ずつ移動します。各点に到達してから同じ手法で次の区間を実行します。停止ボタンで残りの動作を中止できます。

### STS3215 を 5 軸接続する

```powershell
python -m pip install "lerobot[feetech]==0.7.1"
New-Item -ItemType Directory -Force config/local
if (!(Test-Path config/local/movej.json)) {
    Copy-Item config/movej.example.json config/local/movej.json
}
```

[テンプレート](config/movej.example.json)をコピーした `config/local/movej.json` を上記の関節順で編集し、再起動します。このファイルは Git の管理対象外です。校正前は **读取真机位置**（実機位置の読取り）で ID 1〜5 の生のカウント値を確認できます。実機実行は無効です。

| 設定 | 内容 |
| --- | --- |
| `port`、`motor_ids` | シリアルポートとグリッパを除く 5 軸の ID |
| `reference_counts`、`reference_deg` | 同じ既知の姿勢でのカウント値とモデルの関節角度（度） |
| `signs` | カウントの増加に伴って角度が増える場合は 1、減る場合は −1 |
| `min_counts`、`max_counts` | ゼロをまたがず、両端が基準値から 2048 カウント未満の実測範囲 |
| `velocity_deg_s`、`acceleration_deg_s2`、`jerk_deg_s3` | 各軸の計画上限（°/s、°/s²、°/s³）。理想的な台形速度では切替点で加速度が不連続になります |

実機位置を読み、姿勢を照合してシミュレーションします。**真机执行**（実機実行）を押すと、[通信モジュール](src/so101/hardware/movej.py)が始点を再取得し、点検後に確認ダイアログなしで動作を開始します。標準周期は 20 ms です。次の指令と実測値の差が 5° を超える場合、全軸が最大 0.5 秒待機します。待機時間を超えるか、直前の指令と実測値の差が 5° を超えると中断します。最終指令の送信後、最大 4 秒待機します。全軸が 0.1 秒間連続して停止を示し、送信したエンコーダ目標に対する誤差が `goal_tolerance_deg` 以内であれば完了です。既定値は 1° で、単点と終点を含む全ウェイポイントに適用されます。

**停止真机运动**（停止）で送信を中断し、実測位置での保持を試みます。終了後もトルクを保持します。通信断に備え、駆動電源を直接遮断できるようにしてください。運動学による再生では衝突を検査しません。

### ステージ 12 · 重力補償

```powershell
python -m pip install pyserial
python scripts/stage12_gravity_comp.py --once
python scripts/stage12_gravity_comp.py --offline-deg 0 -20 40 -20 0
```

`config/local/movej.json` のポート、ID、校正値を使用し、LeRobot を介さず [FT-SCS](https://ftservo.github.io/ftservo-wiki/reference/protocol/ft-scs/) で型番、ファームウェア、モード、有効状態、位置を読み取ります。`--once` を省略すると Ctrl+C まで連続表示します。オフライン時はシリアルポートを開きません。

ステージ 6 と同じ `so101_new_calib_camera.urdf`（ブラケット 20 g、カメラ 15 g、グリッパー 0 rad）を使います。既定は読み取り専用です。**`--run` で 5 軸を有効化し、目標位置を送信します。** ワークベンチを閉じ、無負荷のアームを支え、周囲の空間と電源遮断手段を確保し、実測値を確認してから短時間試してください。

```powershell
python scripts/stage12_gravity_comp.py --run --seconds 10
```

「可拖动」が表示された後、各軸は 0.8° の変位で追従し、約 0.25 秒静止すると新しい基準位置を保持します。連続変位が 30° を超えると停止するため、途中で静止してください。`--seconds 10` を省くと Ctrl+C まで続行します。停止後も最後の目標と通電状態が維持されます。通信障害時の保持は保証できません。

[STS の位置制御](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) で `gain × g(q) / K` に静止時の位置偏差を加味します。既定値は `--gain 0.6`、`--max-offset 2`、`--deadband 0.8`（角度は度）です。`--stiffness 16 16 16 16 16` は各軸の未校正の推定剛性（N·m/rad）で、PID は変更しません。ドリフトや振動が生じた場合はアームを支え、停止してからゲインを下げてください。

### ステージ 13 · 力センサーなしのアドミッタンス制御

ステージ 12 と同じカメラ付きモデル、校正値、FT-SCS 通信を使用します。他のシリアル接続を閉じてください。5 軸が有効で静止した状態で、ベース座標系の XYZ 推定外力を読み取り専用で確認します。ゼロ調整中は手先に力を加えないでください。

```powershell
python scripts/stage13_admittance.py --seconds 5
```

**次のコマンドは 5 軸を有効化し、目標位置を送信します。** 無負荷で周囲を空け、電源をすぐ遮断できるようにします。「导纳已启动」の表示後に手先を軽く押し、離すと減速して停止します。Ctrl+C または時間切れで送信を停止し、最後の目標と通電状態を維持します。ドリフトや振動があれば中止してください。通信障害時の停止は保証できません。

```powershell
python scripts/stage13_admittance.py --run --seconds 10
```

[制御器](src/so101/control/arm_admittance.py) は位置偏差、重力モデル、ヤコビ行列から外力を推定します。摩擦、遅延、慣性、手先以外の接触の影響を受けるため、力計測や衝突保護には使えません。既定の仮想質量は 0.35 kg、減衰は 5 N·s/m、仮想剛性はゼロです。既定の目標速度上限は 120 mm/s です。`--stiffness` は各軸の推定剛性（各 16 N·m/rad）です。静止時の推定値が `--deadband`（0.16 N）に近い場合は再調整するか不感帯を広げてください。`--seconds` を省略すると連続動作します。 解放時と反転時はモデルの自然減衰を用います。

`--j1-follow 45` は台座の補助ゲインです。20/s を超えると J1 の不感帯は 0.13° から 0.09° に変わります。`--j1-follow 18` で以前の応答に戻せます。`--follow 18` は J2～J5 に適用し、不感帯は 0.13° です。`--follow 0` で全軸の補助を無効にします。力の不感帯は XYZ のみに適用します。端末には J1 の偏差を個別に表示します。エンコーダに変化がない場合は押す力を検出できません。 J1 は不感帯を超えた最初の 0.2° に小変位ゲインを使い、それ以降の増分は最大 30/s です。J2～J4 の全偏差が 0.24 秒間 0.4° 以内なら、その入力を抑えて自然減衰させます。新たな偏差で再開できます。弱い押力にも反応しなくなる場合や、大きな偏差でドリフトする場合があります。

ステージ 13 では開始位置からの半径に制限がなく、連続して誘導できます。連続動作とドリフトの蓄積を考慮して周囲を空けてください。`--speed-mm-s` は最大 200 mm/s です。絶対関節限界と 5° の追従誤差保護は有効です。 実行中は現在の目標速度と、前回の表示から手先速度、関節速度、関節加速度の各上限に達した制御周期の割合を表示します。複数の制限が同時に働く場合があります。 `config/local/movej.json` にステージ 13 専用の 5 軸配列 `admittance_velocity_deg_s` と `admittance_acceleration_deg_s2` を指定できます。省略した配列には共通設定を使用します。上限はそれぞれ 40°/s と 120°/s² です。

**サーボゲインを一時的に下げるオプション**

動き始めが重い場合は、無負荷で動作範囲を空け、アームを支えられ、すぐに電源を切れる状態で短時間試してください。ゲイン低下時の垂れ下がりや復帰時の反動に注意し、ゼロ調整後に手先を押し、終了前に手を離して静止させます。

```powershell
python scripts/stage13_admittance.py --run --soft-servos --seconds 10
```

`--run --soft-j1` は J1 のみ P/D を一時的に 8/24 に変更します。J1 の初期 P/D/I は 16/32/0、ロックは 1 が必要です。`--soft-servos` とは併用できません。`--run --soft-servos` は全軸を変更します。全軸の P/D/I が 16/32/0、[STS ロック](https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/) が 1 の場合に限り、J2・J3 の P/D を 10/26、他の軸を 8/24 に変更します。I とロックは変更しません。推定剛性は P に比例して調整し、目標サンプリング間隔は 10 ms です。終了時に軸ごとに元の値への復帰と読み戻しを試みます。通信断や強制終了時はアームを支え、電源を入れ直し、ゲインを確認してください。

**速度補助と J1 の減衰実験**

α-β 観測器は実測周期に基づき、位置とアドレス 58 の符号付き速度を統合します。各軸のアドレス 18 の BIT2 で単位を判定し、ゼロを含む量子化値を平滑化します。観測速度が関節補助と同方向の場合だけ、その補助量の半分を上限に加算します。`--velocity-gain` は既定 0.2、範囲 0～0.35、0 で無効です。速度だけでは動き始めません。

`--run --j1-damping` は両方の柔軟設定と排他です。全軸の位置保持とゼロ調整後、J1 のみトルクスイッチを 2 にし、アドレス 48 は変更しません。台座の能動的な位置保持はなく、手動回転は目標速度制限の対象外です。J2～J5 は位置制御と 5° の追従保護を維持し、全軸の位置、速度、異常を監視します。

無負荷でアームを支え、回転範囲を空けてください。終了前に台座を静止させてください。終了時は J1 の目標を実測位置に合わせ、読み戻してから位置保持に戻します。復帰未確認、通信断、強制終了時はアームを支え、モードと目標を確認するまで再有効化や再実行を避けてください。

### ステージ 14 · 実機のインピーダンス制御

#### Run37 · Current PI + PWM

[Run37 移植版](third_party/run37/README.md) は五軸インピーダンス制御、電流 PI 制御、PWM 出力を組み合わせます。起動姿勢を平衡点とし、実機のエンコーダーオフセットとカメラ付きモデルを使用します。上流のモデルによるオフライン再生では、全 161,400 件の PWM 指令が一致しました。

```powershell
python scripts/stage14_current_pwm.py --profile run37
```

初回は `--capture-config` で `config/local/current_pwm.json` を作成します。上のコマンドは読み取り専用です。`--run` を追加する前に駆動方向と電流応答を確認し、無負荷のアームを支え、非常時に電源を切れるようにしてください。位置モードでトルクを無効にして開始します。**終了時にトルクが切れ、アームが落下するおそれがあります。**

`--seconds` は既定で 2 秒、範囲は 0.1～200 秒です。無負荷で安定を確認後、手押し試験では `--run --push` を使用できます。速度停止のしきい値は最初の 1 秒が 26°/s、以降は復帰中も 40°/s です。意図しない動きがあれば停止してください。

#### 位置制御 · XYZ と関節インピーダンス

カメラ付きモデルと `config/local/movej.json` を使います。静止時に取得した手先 XYZ を平衡点とし、軽く押して離すとそこに戻ろうとします。読み取り専用では全 5 軸が有効で静止している必要があります。2 番目のコマンドは全軸を有効にして位置指令を送信します。無負荷でアームを支え、復帰経路を空け、独立した電源遮断手段を用意してください。

```powershell
python scripts/stage14_impedance.py --seconds 5
python scripts/stage14_impedance.py --run --seconds 10
```

**関節インピーダンスの選択**。既定の `--profile xyz` はステージ 8 の手先制御です。`--profile joint` は [huowangque の run37 の原理](https://github.com/huowangque/so101-impedance-control/blob/main/docs/control.md) を参考に独自実装しました。押す方向では関節ばねを弱め、復帰中は減衰を抑え、中心近くで戻します。最大変位から戻り始めた後だけ手先補正を加えます。このスクリプトは目標位置を出力します。XYZ ゲインと 3 N の上限は `xyz` 専用です。`joint` の 0.2 N は手先補正のみの上限で、実際の接触力は制限しません。振動があった場合は読み取り専用で安定を確認してから無負荷で短時間試してください。

```powershell
python scripts/stage14_impedance.py --profile joint --seconds 5
python scripts/stage14_impedance.py --profile joint --run --seconds 5
```

ステージ 8 のばね・減衰・零空間姿勢制御を使います。既定値は `--stiffness 40 40 50`（N/m）、`--damping 8 8 10`（N·s/m）、`--servo-stiffness` は各軸 16 N·m/rad です。重力変化を含む要求トルクを最大 2° の追加位置偏差に変換します。3 N は仮想力の上限で、実際の接触力は計測・制限できません。摩擦や剛性誤差、量子化で復帰誤差が残ります。開始位置からの変位と関節角の変化には制限がありません。復帰経路を空けてください。終了後も最後の目標が残ります。

静止時に復帰力を増す補助を削除しました。手先の上下方向に 2 mm 以上の反転が 2 秒以内に 4 回あると指令更新を停止します。最後の目標は保持される場合があります。手動で繰り返し押し引きしても作動します。

### ステージ 15 · 実機の速度レベル QP 軌道追従

最初のコマンドで QP ワークベンチを開きます。スライダーで目標を設定するか、最大 5 点を番号順に実行します。保存と削除はステージ 11 にも反映されます。MoveJ は 4 方式、MoveL は姿勢拘束の有無を選べます。シミュレーションと実機は速度 QP で追従します。次のコマンドは実機の位置を読み、従来の正弦波をプレビューします。

```powershell
python scripts/stage15_qp_velocity.py
python scripts/stage15_qp_velocity.py --demo
```

実機では現在位置から再計画し、事前検証後に自動で駆動します。無負荷のアームを支え、経路を空けてください。各軸 ±30 mm の追従範囲は目標とともに移動します。関節速度は設定値と 25°/s の低い方を採用し、関節限界に追加の余裕を設けません。手先の参照軌道は 50 mm/s、目標速度は 60 mm/s が上限です。全体で最長 60 秒です。姿勢拘束は計画に適用し、QP はその関節解を追従します。停止後も最後の指令が保持されます。模擬バスのみで検証済みです。

### ステージ 16 · 実機の線形 MPC 軌道追従

```powershell
python scripts/stage16_linear_mpc.py
```

MoveJ または MoveL を選び、まず MPC シミュレーションを実行します。5 点の保存先はステージ 11、15 と共通です。MoveL では逆運動学で得た関節軌道を追従します。ステージ 10 の線形速度モデルを使い、20 ms 刻みで 20 ステップ先まで予測し、最初の 1 ステップを適用します。通信遅延により実行時間が延びる場合があります。

カメラ付きモデルと `config/local/movej.json` を使用します。関節速度は設定値と 25°/s の低い方、手先の参照速度は最大 50 mm/s です。各軸 ±30 mm の追従範囲、関節追従誤差 5°、周期 40 ms のタイムアウトを確認します。実機では現在位置から再計画し、事前検証後に自動で駆動します。無負荷のアームを支え、周囲を空け、電源を切れるようにしてください。停止後も最後の位置指令が保持される場合があります。模擬バスのみで検証済みです。

### サーボのフィードバック解析

サーボの計測には [LeRobot の収集スクリプト](scripts/stage6_collect_servo_feedback.py)でポートとモータ ID を設定し、実機に合わせて[エンコーダの対応関係](config/hardware_mapping.py)を校正します。[解析スクリプト](scripts/stage6_analyze_hardware_feedback.py)の `CSV_PATH` を指定すると、電流や負荷の値を推定重力トルクと比較できます。実機の制限値はシミュレーション用とは別に確認してください。

## 動作確認

```powershell
pytest tests -q
```

[テスト](tests/)は運動学、軌道・動作計画、動力学、重力補償、アドミッタンス、インピーダンス、速度レベル QP、線形 MPC、模擬バス上の MoveJ と MoveL を対象としています。2026-12-18 に **199 件すべてが合格** しました。MPC の統合動作は上記のステージ 10 で別途確認しています。

---

ロボットモデルとメッシュは [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) を使用しています。冒頭の画像は MuJoCo でレンダリングしました。
