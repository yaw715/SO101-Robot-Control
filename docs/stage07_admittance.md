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

## 源码入口

[`stage7_admittance_basic_demo.py`](../scripts/stage7_admittance_basic_demo.py) · [`stage7_mujoco_admittance.py`](../scripts/stage7_mujoco_admittance.py) · [`admittance.py`](../src/so101/control/admittance.py) · [`differential_ik.py`](../src/so101/control/differential_ik.py)

---

[← 重力补偿与扰动](stage06_gravity.md)　 ·　[课程目录](README.md)　 ·　[阻抗控制 →](stage08_impedance.md)
