<p align="center"><a href="README.md">English</a> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp; / &nbsp; <strong>日本語</strong></p>

# SO-101 ロボットアームの運動制御

![SO-101 ロボットアームの運動制御 · Pinocchio × MuJoCo](assets/readme/so101.png)

<p align="center">
  <a href="#start">クイックスタート</a> &nbsp; · &nbsp;
  <a href="#labs">学習ガイド</a> &nbsp; · &nbsp;
  <a href="docs/README.md">実験ノート</a> &nbsp; · &nbsp;
  <a href="docs/hardware.md">実機の準備</a>
</p>

同じ目標点でも MoveJ と MoveL の軌跡はなぜ違うのでしょうか。手を離したとき、その場に止まる動作と元の位置に戻る動作はどう作り分けるのでしょうか。**SO-101 Robot Control** は、Pinocchio によるモデル化、MuJoCo での検証、STS3215 を使った実機制御を 17 の Python 実験で学べる教材です。最初の 10 章は実機なしで実行できます。

![J1 の速度曲線、10 秒間の XY 目標軌道、工具先端を固定したときの肘と手首の動き](assets/readme/experiments.png)

<sub>J1 の速度曲線、10 秒間の XY 目標軌道、工具先端を固定したときの肘と手首の動き　·　<a href="docs/figures.py">グラフを再現する ↗</a></sub>

<a id="start"></a>

## 最初の実験

Windows PowerShell、Miniconda、Python 3.12 を使用します。SO-101 のモデルとメッシュはリポジトリに含まれています。

```powershell
git clone https://github.com/yaw715/SO101-Robot-Control.git
cd SO101-Robot-Control
conda create -n so101_robotics -c conda-forge --strict-channel-priority python=3.12 pinocchio=4.1.0 numpy scipy matplotlib pandas pytest tk pip -y
conda activate so101_robotics
$env:PYTHONUTF8 = "1"
python -m pip install mujoco==4.1.0 osqp==1.1.3
python scripts/stage3_mujoco_playback_all.py
```

軌道の種類を選んで **执行**（実行）を押します。**复位**（リセット）で開始姿勢に戻し、目標角度を変えずに別の軌道を試してください。動き始めと停止時の違いを上の速度曲線と比較できます。

画面がない環境では `python scripts/stage10_mujoco_linear_mpc.py --headless --no-plot` を実行し、[第 10 章](docs/stage10_linear_mpc.md) で追従誤差の読み方を確認できます。

<a id="labs"></a>

## 学習ガイド

初めての方は 01 から順番に進めてください。テーマ別に学ぶ場合は、表の左右でシミュレーションと実機を比較できます。各リンク先の**中国語の実験ノート**に原理、コマンド、観察のポイント、ソースコードをまとめました。

| テーマ | 理論とシミュレーション | 実機とワークベンチ |
| :--- | :--- | :--- |
| **モデル化** | [01 URDF と MJCF](docs/stage01_models.md) · [02 運動学と逆解](docs/stage02_kinematics.md) | オフライン |
| **動作計画** | [03 4 種類の軌道](docs/stage03_profiles.md) · [04 MoveJ と MoveL](docs/stage04_motion.md) | [11 教示点とキャリブレーション](docs/stage11_workbench.md) |
| **動力学** | [05 慣性と位置追従](docs/stage05_dynamics.md) | オフライン |
| **重力補償** | [06 重力トルクと外乱](docs/stage06_gravity.md) | [12 位置制御による補助](docs/stage12_gravity_assist.md) |
| **手動誘導** | [07 アドミッタンス制御](docs/stage07_admittance.md) | [13 力センサーなしの手動誘導](docs/stage13_hand_guiding.md) |
| **復帰動作** | [08 インピーダンス制御](docs/stage08_impedance.md) | [14 位置制御と電流制御](docs/stage14_hardware_impedance.md) |
| **制約付き最適化** | [09 速度レベル QP](docs/stage09_velocity_qp.md) | [15 オンライン QP 追従](docs/stage15_hardware_qp.md) |
| **予測制御** | [10 線形 MPC](docs/stage10_linear_mpc.md) | [16 予測軌道追従](docs/stage16_hardware_mpc.md) |
| **工具の拘束** | 総合実験 | [17 工具先端固定 RCM](docs/stage17_rcm.md) |

## 工具先端を固定して一周させる

`PySide6` をインストールして `python scripts/stage17_rcm.py` を実行します。**仅仿真 · 推荐起姿绕圈** を選ぶと、推奨姿勢からシミュレーションが始まります。金色の固定点と、紫色の肘、青色の手首の軌跡を見比べてください。開始姿勢によって各関節の動きが変わります。

> [!WARNING]
> 実機の操作前に [実機の準備](docs/hardware.md) を読み、エンコーダーの向きと関節限界を確認してください。実行ボタンを押すとすぐに動く場合があります。位置制御では終了後も保持が続くことがあります。実験用 PWM 制御は終了時にトルクを切るため、アームを外部から支えてください。

**[環境とモデル](docs/setup.md)**　·　[制御アルゴリズム](src/so101/control/)　·　[テスト](tests/)　·　[Run37](third_party/run37/README.md)

---

### 謝辞

モデルとメッシュの提供元 [TheRobotStudio / SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)　·　電流制御の移植元 [huowangque / so101-impedance-control](https://github.com/huowangque/so101-impedance-control)　·　[ライセンスと再生方法](third_party/run37/README.md)
