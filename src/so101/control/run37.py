"""Run37 five-axis outer loop, adapted from huowangque/so101-impedance-control.

Apache-2.0, see third_party/run37. Combines gravity.py, upright_control.py
and forearm_law.py with local model selection and a serial-independent API.
"""
from collections.abc import Mapping
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from config.robot_config import SO101_MODEL_DIR, ARM_JOINT_NAMES

JOINTS = tuple(ARM_JOINT_NAMES)
SITE = "gripperframe"
ARM_AXES = (1, 2, 3)
DEG = 360 / 4095
ROOT = Path(__file__).resolve().parents[3] / "third_party" / "run37"


def parameters(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def smooth(value):
    x = min(1.0, max(0.0, value))
    return x * x * (3.0 - 2.0 * x)


class GravityModel:
    """使用独立的 MuJoCo 状态计算重力矩。一条控制循环使用一个实例。"""

    def __init__(self, model_path: Path | str, *, tilt_deg: float = 0.0):
        self._model = mujoco.MjModel.from_xml_path(str(Path(model_path).resolve()))
        if tilt_deg:
            # 底板绕模型 +Y 轴旋转，正角表示 +X 端向下。重力转回底板坐标。
            angle = np.deg2rad(tilt_deg)
            g = np.linalg.norm(self._model.opt.gravity)
            self._model.opt.gravity[:] = (g * np.sin(angle), 0, -g * np.cos(angle))
        self._data = mujoco.MjData(self._model)

        # 既要查询 qpos 的下标，也要查询广义力的下标。两者在 MuJoCo 中含义不同。
        joint_names = (*JOINTS, "gripper")
        joint_ids = np.array([self._model.joint(name).id for name in joint_names])
        if np.any(self._model.jnt_type[joint_ids] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("SO-101 的五个臂关节和夹爪都必须是转动关节")
        self._angle_indices = self._model.jnt_qposadr[joint_ids]
        self._arm_dof_indices = self._model.jnt_dofadr[joint_ids[:-1]]
        self._joint_limits_rad = self._model.jnt_range[joint_ids]
        self._joint_has_limit = self._model.jnt_limited[joint_ids].astype(bool)
        self._default_gripper_deg = float(np.rad2deg(self._model.qpos0[self._angle_indices[-1]]))

        self._site_id = self._model.site(SITE).id
        self._site_body_id = int(self._model.site_bodyid[self._site_id])
        self._bias_nm = np.empty(self._model.nv)
        self._point_jacobian = np.empty((3, self._model.nv))
        self._hinges = joint_ids[1:4]

    def gripper_kinematics(self):
        """使用最近一次重力计算的位姿。返回固定爪参考点的基座坐标和 3×5 雅可比，单位 m、m/rad。"""
        m, d, body = self._model, self._data, self._site_body_id
        p = d.xpos[body] + d.xmat[body].reshape(3, 3) @ m.site_pos[self._site_id]
        mujoco.mj_jac(m, d, self._point_jacobian, None, p, body)
        return p, self._point_jacobian[:, self._arm_dof_indices]

    def forearm_coordinate(self):
        """在刚计算重力的姿态，返回前臂标记点的水平坐标及其对肩、肘的导数。

        水平轴随底座转动，沿臂所在竖直平面。原点取肩心。
        标记点在肘腕连线 63% 处，肩、肘两轴平行，其余三轴对此坐标的导数为零。
        """
        d = self._data
        shoulder, elbow, wrist = self._hinges
        p = forearm_point(d.xanchor, elbow, wrist)
        r = p - d.xanchor[shoulder]
        ax = d.xaxis[shoulder]
        # SO-101 的俯仰轴水平，方向为 ax × world_z。
        x = ax[1] * r[0] - ax[0] * r[1]
        return x, r[2], p[2] - d.xanchor[elbow, 2]

    def holding_torque_nm(
        self,
        model_deg: Mapping[str, float],
        *,
        gripper_deg: float | None = None,
        payload_kg: float = 0.0,
        payload_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, float]:
        """返回五轴在模型正向上的持位力矩，单位 N·m。

        model_deg 使用五个关节名和模型角度。gripper_deg 省略时沿用 XML
        的夹爪初始角。payload_kg 为附加负载质量，payload_offset_m 为
        负载质心在 gripperframe 下的坐标。输入姿态须在模型关节限位内。
        输出包含裸臂和附加负载的静态重力项。
        """
        if set(model_deg) != set(JOINTS):
            raise ValueError(f"关节角需要包含五个臂关节（{', '.join(JOINTS)}）")
        if gripper_deg is None:
            gripper_deg = self._default_gripper_deg
        angles_deg = [model_deg[joint] for joint in JOINTS] + [gripper_deg]
        angles_rad = np.deg2rad(np.asarray(angles_deg, dtype=float))
        if angles_rad.shape != (6,) or not np.isfinite(angles_rad).all():
            raise ValueError("五轴与夹爪角度须为有限数值")

        lower_rad, upper_rad = self._joint_limits_rad.T
        outside = (angles_rad < lower_rad - 1e-12) | (angles_rad > upper_rad + 1e-12)
        for joint, limited, violates_limit in zip((*JOINTS, "gripper"), self._joint_has_limit, outside):
            if limited and violates_limit:
                raise ValueError(f"{joint} 角度超出 MuJoCo 关节限位")

        payload_kg = float(payload_kg)
        offset_m = np.asarray(payload_offset_m, dtype=float)
        if not np.isfinite(payload_kg) or payload_kg < 0:
            raise ValueError("附加负载质量须为有限且非负的数值")
        if offset_m.shape != (3,) or not np.isfinite(offset_m).all():
            raise ValueError("负载质心须为夹爪坐标系中的三个有限坐标")

        self._data.qpos[self._angle_indices] = angles_rad
        self._data.qvel.fill(0.0)
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)
        mujoco.mj_comVel(self._model, self._data)
        # 逆动力学不计加速度项，且速度为零，所以此处只留下 g(q)。
        mujoco.mj_rne(self._model, self._data, 0, self._bias_nm)
        torque_nm = self._bias_nm[self._arm_dof_indices]

        gravity_disabled = self._model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
        if payload_kg > 0 and not gravity_disabled:
            rotation_to_world = self._data.site_xmat[self._site_id].reshape(3, 3)
            point_world_m = self._data.site_xpos[self._site_id] + rotation_to_world @ offset_m
            mujoco.mj_jac(self._model, self._data, self._point_jacobian, None, point_world_m, self._site_body_id)

            # 负载的实际重力映射到关节为 Jᵀ m g。持位需要施加其反向力矩。
            payload_force_n = payload_kg * self._model.opt.gravity
            torque_nm -= self._point_jacobian[:, self._arm_dof_indices].T @ payload_force_n

        if not np.isfinite(torque_nm).all():
            raise ValueError("静态力矩计算超出浮点数范围，请检查模型和负载参数")
        return {joint: float(torque) for joint, torque in zip(JOINTS, torque_nm)}


def forearm_point(anchors, elbow=2, wrist=3):
    """示意图、受力模型、控制与离线复算共用的前臂标记点，单位 m。"""
    return 0.37 * anchors[elbow] + 0.63 * anchors[wrist]


class Base:
    def __init__(self, reference_deg, *, camera=False):
        self.cfg = SimpleNamespace(**parameters("selected.json")["gains"])
        axes = parameters("five_axes.json")
        fit = parameters("bent.json")["fit"]
        self.loss = np.array([axes[j]["fitted_friction_nm"] if i in ARM_AXES else 1.
                              for i, j in enumerate(JOINTS)])
        self.gain = np.array([fit[j]["gain"] if i in ARM_AXES else axes[j]["friction_current_ma"]
                              for i, j in enumerate(JOINTS)])
        if not np.isfinite([self.gain, self.loss]).all() or min(self.gain) <= 0:
            raise ValueError("Run37 calibration invalid")
        self.reference = np.array(reference_deg, dtype=float, copy=True)
        self.old = self.reference.copy()
        self.velocity = np.zeros(5)
        self.peak = np.zeros(5)
        self.extra = np.zeros(5)
        model = "so101_new_calib_camera.xml" if camera else "so101_new_calib.xml"
        self.gravity = GravityModel(SO101_MODEL_DIR / model)
        self.holding(self.reference)
        self.task = {"x0_m": self.gravity.forearm_coordinate()[0]}

    def holding(self, q):
        return self.gravity.holding_torque_nm(dict(zip(JOINTS, q, strict=True)), gripper_deg=22.3)

    def targets(self, angles_deg, dt):
        """Calculate signed mA. Rotation requests use friction units, pitch uses N m."""
        q = np.asarray(angles_deg, dtype=float)
        if q.shape != (5,) or not np.isfinite(q).all() or not 0 < dt < math.inf:
            raise ValueError("Run37 input invalid")
        self.velocity += dt / (0.030 + dt) * (np.deg2rad(q - self.old) / dt - self.velocity)
        self.old = q.copy()
        g = self.holding(q)
        self.task["x_m"] = self.gravity.forearm_coordinate()[0]
        err = np.deg2rad(self.reference - q)
        _, _, _, fb = self.response(dt, q, g, err, self.velocity)
        ma = np.empty(5)
        for i, j in enumerate(JOINTS):
            if i in ARM_AXES:
                requested = g[j] + fb[i] + self.extra[i]
                ma[i] = -math.copysign((requested / self.gain[i]) ** 2, requested)
            else:
                ma[i] = -(fb[i] + self.extra[i]) * self.gain[i]
        if not np.isfinite(ma).all():
            raise ValueError("Run37 current invalid")
        return ma


class WholeArm(Base):
    """五轴固定平衡点。俯仰三轴用模型力矩，底座和腕转按各自辨识的摩擦电流换算。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.turning = np.zeros(5)
        self.closest_deg = np.zeros(5)

    @staticmethod
    def damping_velocity(speed):
        # 非线性粘性阻尼。制动力矩随速度单调增加，快速过中心时减小增量。
        # 不改测速、位置反馈或手推状态。
        return speed / (1.0 + (speed / 0.305) ** 6) ** (1.0 / 6.0)

    def refine(self, err, fb, v):
        """逐轴跟踪该次偏转峰值。用实际回程激活近中心补偿，重新推开即撤销。"""
        for i in range(5):
            deviation = math.degrees(err[i])
            a = abs(deviation)
            # 不因单格编码器抖动丢掉回程状态。
            if (
                self.turning[i] * deviation <= 0
                or a > abs(self.turning[i])
                or a > self.closest_deg[i] + 4 * DEG
            ):
                self.turning[i] = deviation
                self.closest_deg[i] = a
            self.closest_deg[i] = min(a, self.closest_deg[i])
            returning = smooth((abs(self.turning[i]) - a - DEG) / (3 * DEG))
            s = math.copysign(1.0, err[i])
            along = s * v[i]
            away = max(0.0, -along)
            fast = self.cfg.quick_return
            if fast and along > 0.0 and i == 1:
                # 低摩擦下回程加快，连续撤去加速项并增加阻尼，避免穿过平衡点。
                brake = smooth((along - 0.22) / 0.16)
                fb[i] -= brake * 0.32 * self.damping_velocity(v[i])
            # 保持推开方向的力小。速度回零时由弹簧自身恢复，不使用计时器。
            if i == 2:
                release = away**2 / (away**2 + 0.015**2)
                fb[i] = 0.207 * math.tanh(3.15 * err[i] / 0.207) * (1.0 - 0.91 * release) - (
                    (
                        0.63 * (1.0 - 0.94 * release)
                        if along < 0
                        else 0.63 - 0.30 / (1.0 + (along / 0.18) ** 4)
                    )
                    * v[i]
                )
            if i in (0, 3, 4):
                # 腕部屈伸在重力抵消回复作用的一侧需要更多准静态补偿。
                gain = (0.118 if s > 0 else 0.076) if i == 3 else 1.08
                slow = 1.0 / (1.0 + (v[i] / (0.135 if i == 3 else 0.11)) ** 2)
                low = math.tanh(err[i] / (0.009 if i == 3 else 0.008))
                if fast:
                    # 底座和腕部只在向外时卸力。回程中段减阻尼，到中心前恢复。
                    unload = away**2 / (away**2 + 0.028**2)
                    fb[i] *= 1.0 - 0.65 * unload
                    middle = smooth((a - 0.6) / 2.5)
                    if along > 0:
                        fb[i] += (
                            0.44 * self.cfg.damping[i] * v[i] * middle / (1.0 + (along / 0.26) ** 4)
                        )
                    if i == 3:
                        gain = 0.144 if s > 0 else 0.079
                        low = math.tanh(err[i] / 0.006)
                        slow = 1.0 / (1.0 + (v[i] / 0.177) ** 2)
                    else:
                        slow = 1.0 / (1.0 + (v[i] / 0.148) ** 2)
                extent = 1.0 if i == 3 else 1.0 / (1.0 + (err[i] / 0.084) ** 2)
                w = (
                    max(returning, smooth((a - 1.3) / 2.0))
                    * extent
                    / (1.0 + (away / 0.037) ** 2)
                )
                self.extra[i] += w * (gain * low * slow - self.extra[i])
            else:
                region = 1.0 / (1.0 + (a / (3.0 if i == 1 else 4.0)) ** 4)
                gain = (0.152 if s < 0 else 0.122) if i == 1 else 0.178
                if fast:
                    gain = (0.228 if s < 0 else 0.183) if i == 1 else 0.203
                wanted = (
                    gain
                    * math.tanh(err[i] / (0.0058 if fast else 0.009))
                    / (1.0 + (v[i] / 0.093) ** 2)
                )
                w = returning * region / (1.0 + (away / 0.038) ** 2)
                self.extra[i] += w * (wanted - self.extra[i])
            if fast and i == 1:
                # 反推时同时降低阻力；原先仅在回到原位附近才改变指令。
                if s > 0 and away > 0:
                    fb[i] *= 1.0 - 0.60 * away**2 / (away**2 + 0.030**2)
                if along > 0:
                    middle = smooth((a - 0.5) / 2.2)
                    boost = (
                        (0.055 if s > 0 else 0.104)
                        * math.tanh(along / 0.076)
                        / (1.0 + (along / 0.28) ** 6)
                    )
                    fb[i] += returning * middle * s * boost
            if i == 1 and along > 0.0:
                # 只在回程中段减阻尼，靠近中心或速度上升时恢复制动。
                w = returning * smooth((a - 1.5) / 3.0) / (1.0 + (along / 0.205) ** 4)
                fb[i] += w * (0.36 * v[i] + s * 0.041 * math.tanh(along / 0.05))

    def soften_elbow_and_center(self, err, fb, x, v):
        """按关节运动方向卸力。回程中段减阻尼，实际回程才在中心附近补摩擦。"""
        # 肘轴向外时，减少弹簧和阻尼。大角度不再叠加静摩擦矩。
        out = max(-np.sign(err[2]) * v[2], 0.0)
        moving = out**2 / (out**2 + 0.024**2)
        inward = max(np.sign(err[2]) * v[2], 0.0)
        damp = 0.63 - 0.17 / (1.0 + (inward / 0.16) ** 4) if inward else 0.63
        fb[2] = 0.207 * math.tanh(3.15 * err[2] / 0.207) * (1.0 - 0.84 * moving) - damp * v[2] * (
            1.0 - 0.88 * moving
        )
        self.extra[2] = 0.0
        # 只减小朝向平衡点的中段阻尼，低速启动和快到中心时保留制动。
        if err[1] * v[1] > 0 and err[1] * x < 0:
            middle = smooth((abs(x) - 0.008) / 0.012)
            fb[1] += 0.56 * middle * v[1] / (1.0 + (v[1] / 0.22) ** 4)
        for i, scale, spread in ((1, 0.95, 0.055), (2, 0.88, 0.085)):
            # peak 带符号。缩短至少三格判为回程，过中心或被再次推离时撤去。
            e = err[i]
            if e * self.peak[i] <= 0 or abs(e) > abs(self.peak[i]):
                self.peak[i] = e
            shrinking = abs(self.peak[i]) - abs(e)
            if e * v[i] < 0 and abs(v[i]) > 0.04:
                self.peak[i] = e
                shrinking = 0.0
            returning = smooth(
                (shrinking - np.deg2rad(2 * DEG)) / np.deg2rad(2 * DEG)
            )
            region = 1.0 / (1.0 + (e / spread) ** 4)
            bonus = scale * self.loss[i] * math.tanh(e / 0.015) / (1.0 + (v[i] / 0.068) ** 2)
            self.extra[i] += returning * region * (bonus - self.extra[i])

    def response(self, dt, q, g, err, v):
        c = self.cfg
        scale = np.asarray(c.spring_scale)
        spring = scale * np.tanh(c.stiffness * err / scale)
        if c.pwm[0] is None:
            # 同一个关节弹簧始终指向原平衡点。阻尼只取决于当前运动状态。
            away = np.maximum(-np.sign(err) * v, 0.0)
            relief = away**2 / (away**2 + 0.060**2)
            damping = c.damping * v * (1.0 - 0.82 * relief)
            shoulder_v = self.damping_velocity(v[1]) if c.quick_return else v[1]
            damping[1] = c.damping[1] * shoulder_v * (1.0 - 0.82 * relief[1])
            fb = spring * (1.0 - 0.55 * relief) - damping
            # 只有肩轴偏差与前臂偏移在同一方向时才混合。前、后两侧都指向原平衡点。
            x = self.task["x_m"] - self.task["x0_m"]
            direction = 1.0 if c.bidirectional and x < 0 else -1.0
            distance = -direction * x
            near = smooth((distance - 0.003) / 0.005) * smooth(
                (0.030 - distance) / 0.012
            )
            w = smooth((distance - 0.003) / 0.006) * smooth(
                direction * err[1] / 0.04
            )
            recovery = direction * 0.285 * (1.0 - 0.55 * relief[1]) - 1.25 * shoulder_v * (
                1.0 - 0.82 * relief[1]
            )
            fb[1] += w * (recovery - fb[1])
            self.extra[:] = (
                self.loss * np.tanh(err / 0.036) * 0.40 * (1.0 - relief) / (1.0 + (v / 0.085) ** 2)
            )
            slow = direction * self.loss[1] * near * (1.0 - relief[1]) / (1.0 + (v[1] / 0.085) ** 2)
            self.extra[1] += w * (slow - self.extra[1])
            if c.soft_elbow:
                self.soften_elbow_and_center(err, fb, x, v)
            if c.refine_return:
                self.refine(err, fb, v)
            # 这两轴没有重力项。原位附近的 1 格跳动无需正反向交替驱动。
            for i in (0, 4):
                if c.idle_ticks and abs(self.reference[i] - q[i]) <= c.idle_ticks * DEG + 1e-9:
                    fb[i] = self.extra[i] = 0.0
            return dt, q, g, fb
        # run24 的原始控制律只供逐拍复算。
        # 向外移动时减少弹簧和阻尼，松开后靠连续状态反馈恢复。没有定时加力。
        outward = np.maximum(-np.sign(err) * v, 0.0)
        relief = (outward**2 / (outward**2 + 0.045**2)) / (1.0 + (outward / 0.30) ** 4)
        fb = spring * (1.0 - 0.58 * relief) - c.damping * v * (1.0 - 0.72 * relief)
        # 减小低速回程的静差。只朝平衡点，静止零位不施加额外驱动。
        weight = np.clip((abs(err) - np.deg2rad(0.4)) / np.deg2rad(2.0), 0.0, 1.0)
        self.extra[:] = (
            np.sign(err) * self.loss * 0.55 * weight * (1.0 - relief) / (1.0 + (v / 0.09) ** 2)
        )
        return dt, q, g, fb


class Run34(WholeArm):
    """推开时减弱非重力反馈，回程中段重标定阻尼，近中心恢复原制动。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ratio = np.asarray(self.cfg.return_ratio, dtype=float)
        self.width = np.deg2rad(self.cfg.center_width_deg)
        self.rolloff = np.asarray(self.cfg.rolloff_rad_s, dtype=float)

    def response(self, dt, q, g, err, v):
        along = np.sign(err) * v
        distance = np.abs(err)
        # 速度的正方向指向平衡点。只改变阻抗计算中的速度尺度，保留真实速度和时间戳。
        active = np.clip((distance - np.deg2rad(0.20)) / self.width, 0.0, 1.0)
        active = active**2 * (3 - 2 * active)
        inward = np.clip(along / 0.05, 0.0, 1.0)
        motion = active * inward**2 * (3 - 2 * inward)
        gain = (self.ratio - 1.0) * motion / (1.0 + (v / self.rolloff) ** 6)
        if err[1] > 0:
            gain[1] = (
                (self.cfg.reverse_ratio - 1.0)
                * motion[1]
                / (1.0 + (v[1] / self.cfg.reverse_damping_scale) ** 6)
            )
        # 肩、肘都在回程且肩仍有偏差时，补偿肘轴因两段臂联动而变慢的部分。
        gain[2] += (
            self.cfg.elbow_coupled * motion[1] * motion[2] / (1.0 + (v[2] / self.rolloff[2]) ** 6)
        )
        shaped = v / (1.0 + gain)
        dt, q, g, fb = super().response(dt, q, g, err, shaped)
        # 用每根关节的实际运动方向判断，重力补偿仍按实测姿态求解。
        away = np.clip(-along / 0.04, 0.0, 1.0)
        away *= np.clip((distance - np.deg2rad(0.1)) / np.deg2rad(0.35), 0.0, 1.0)
        # 超过 run33 的推开速度时平滑回到基准阻抗，避免轻载下突然加速。
        low, high = self.cfg.fast_motion_rad_s
        away *= np.clip((high + along) / (high - low), 0.0, 1.0)
        scale = 1.0 - (1.0 - self.cfg.outward_ratio) * away**2 * (3.0 - 2.0 * away)
        fb *= scale
        self.extra *= scale
        # 已经回程的两个旋转轴在小偏差处补偿静摩擦。推开、反向或接近零位即退掉。
        for i in (0, 4):
            if along[i] >= 0.0 and active[i] > 0:
                reduction = abs(self.turning[i]) - math.degrees(distance[i])
                returning = smooth((reduction - DEG) / (4 * DEG))
                weight = (
                    active[i]
                    * returning
                    / (1.0 + (v[i] / 0.15) ** 2)
                    / (1.0 + (distance[i] / 0.105) ** 4)
                )
                self.extra[i] += math.copysign(self.cfg.yaw_roll_trim * weight, err[i])
        return dt, q, g, fb


class Run36(Run34):
    """手推时保持柔顺。空间目标从接管角锁定，缩回时用真实夹爪偏差补足末段。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target, _ = self.gravity.gripper_kinematics()
        self.target.setflags(write=False)
        self.farthest_m = 0.0

    def shoulder_ramp(self, angle, side, outward_speed):
        start = self.cfg.onset_rad[side]
        return smooth((angle - start) / (self.cfg.bend_rad[side] - start))

    def response(self, dt, q, g, err, v):
        dt, q, g, fb = super().response(dt, q, g, err, v)
        c = self.cfg
        pos, jac = self.gravity.gripper_kinematics()
        delta = self.target - pos
        distance = float(np.linalg.norm(delta))
        toward = np.sign(err) * v
        # 只有向外速度很快时才渐进增加阻尼，不用偏角、距离或试推计时来停发。
        fast = smooth((-toward[1] - 0.48) / 0.26)
        # 向外的小偏差仍用低刚度。长推时，逐渐恢复承重所需的弹簧，速度降到零不突加。
        side = int(err[1] > 0)
        progress = self.shoulder_ramp(abs(err[1]), side, -toward[1])
        fade = 1.0 - smooth(toward[1] / 0.09)
        amount = c.progressive_nm[side] * progress
        amount += c.outbound_damping_nm * fast * (1.0 - progress)
        fb[1] += math.copysign(fade * max(0.0, amount - abs(fb[1])), err[1])

        # 肘端缓慢停滞时补静摩擦。向外一动就退出，避免在继续推时顶手。
        direction = 1 if err[2] > 0 else -1
        slow = 1.0 / (1.0 + (v[2] / 0.13) ** 2)
        away = 1.0 / (1.0 + (min(0.0, toward[2]) / 0.016) ** 2)
        active = smooth((abs(err[2]) - 0.006) / 0.038)
        wanted = c.elbow_breakaway_nm[int(direction > 0)]
        # 肩已回程且肘的重力负担下降时，才加足克服肘静摩擦所需的余量。
        if direction < 0 and self.farthest_m > distance:
            back = smooth((self.farthest_m - distance) / 0.025)
            light = smooth((0.235 - abs(g["elbow_flex"])) / 0.070)
            wanted += (c.elbow_settle_nm - wanted) * back * light
        missing = max(0.0, wanted - direction * (fb[2] + self.extra[2]))
        self.extra[2] += direction * slow * away * active * missing

        # 只在确有回程、距离较小、速度变慢且各轴未重新向外时，微调 XYZ。
        closing = float(delta @ (jac @ v)) / max(distance, 0.0001)
        if distance < 0.001 or closing < -0.006:
            self.farthest_m = distance
        self.farthest_m = max(self.farthest_m, distance)
        returning = smooth((self.farthest_m - distance - 0.0007) / 0.0025)
        window = returning * smooth((0.034 - distance) / 0.020)
        window *= smooth((distance - 0.00075) / 0.002)
        window /= 1.0 + (closing / 0.038) ** 2
        correction = (jac.T @ delta) * (c.trim_n * window / max(0.002, distance))
        # 俯仰轴用 N·m。无绝对力矩标定的底座和腕旋转沿用各自的摩擦电流控制。
        for i in ARM_AXES:
            if err[i] * correction[i] > 0.0 and toward[i] >= -0.008:
                self.extra[i] += correction[i] * smooth((abs(err[i]) - 0.0015) / 0.008)
        for i, name in enumerate("xyz"):
            self.task["tip_" + name + "_m"] = pos[i]
            self.task["target_" + name + "_m"] = self.target[i]
        self.task["tip_error_mm"] = 1000.0 * distance
        self.task["tip_trim"] = window
        return dt, q, g, fb


class Run37(Run36):
    """向前推开的力矩按位移渐增，过渡两端斜率为零，中央斜率恒定。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stroke_speed = 0.0

    def shoulder_ramp(self, angle, side, outward_speed):
        original = super().shoulder_ramp(angle, side, outward_speed)
        c = self.cfg
        a, b = c.forward_span_rad
        if side or outward_speed <= 0.0:
            self.stroke_speed = 0.0
            return original
        self.stroke_speed = max(self.stroke_speed, outward_speed)
        if angle <= a or angle >= b:
            return original
        x = (angle - a) / (b - a)
        r = c.blend_end_fraction
        if x < r:
            u = x * x / (2 * r * (1 - r))
        elif x > 1 - r:
            u = 1 - (1 - x) ** 2 / (2 * r * (1 - r))
        else:
            u = (x - 0.5 * r) / (1 - r)
        floor = c.light_nm / c.progressive_nm[0]
        desired = floor + (1.0 - floor) * u
        # 快推时保留原来的阻尼与承重余量，减速时不突然撤掉。反向即复位。
        fast = smooth((self.stroke_speed - 0.56) / 0.16)
        weight = smooth(outward_speed / 0.045) * (1.0 - fast)
        return original - weight * max(0.0, original - desired)
