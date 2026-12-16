import casadi as ca


class NonlinearKinematicMPC:

    def __init__(

        self,

        fk_casadi,

        n_dof,

        horizon,

        dt,

        q_min,

        q_max,

        qdot_max,

        qddot_max,

    ):

        self.n = n_dof

        self.N = horizon

        self.dt = dt

        self.fk = fk_casadi

        self.q_min = q_min

        self.q_max = q_max

        self.qdot_max = qdot_max

        self.qddot_max = qddot_max

        self.opti = ca.Opti()

        # ======================================
        # 1. 优化变量
        # ======================================

        self.Q = self.opti.variable(
            self.n,
            self.N + 1
        )

        self.U = self.opti.variable(
            self.n,
            self.N
        )

        # ======================================
        # 2. 参数
        # ======================================

        self.q0 = self.opti.parameter(
            self.n
        )

        self.qdot_previous = (
            self.opti.parameter(
                self.n
            )
        )

        self.position_reference = (
            self.opti.parameter(
                3,
                self.N + 1
            )
        )

        # ======================================
        # 3. 初始状态约束
        # ======================================

        self.opti.subject_to(
            self.Q[:, 0] == self.q0
        )

        # ======================================
        # 4. 目标函数
        # ======================================

        cost = 0

        wp = 100.0

        wv = 0.1

        ws = 0.1

        # ======================================
        # 5. MPC 预测
        # ======================================

        for k in range(self.N):

            q_next = (

                self.Q[:, k]

                + self.dt
                * self.U[:, k]

            )

            self.opti.subject_to(

                self.Q[:, k + 1]
                == q_next

            )

            # 关节位置约束

            self.opti.subject_to(

                self.opti.bounded(

                    self.q_min,

                    self.Q[:, k + 1],

                    self.q_max

                )

            )

            # 关节速度约束

            self.opti.subject_to(

                self.opti.bounded(

                    -self.qdot_max,

                    self.U[:, k],

                    self.qdot_max

                )

            )

            # 关节加速度约束

            if k == 0:

                previous = (
                    self.qdot_previous
                )

            else:

                previous = (
                    self.U[:, k - 1]
                )

            self.opti.subject_to(

                self.opti.bounded(

                    -self.qddot_max * self.dt,

                    self.U[:, k] - previous,

                    self.qddot_max * self.dt

                )

            )

            # 非线性正运动学

            p = self.fk(
                self.Q[:, k + 1]
            )

            # 末端位置跟踪误差

            position_error = (

                p

                - self.position_reference[
                    :, k + 1
                ]

            )

            cost += (
                wp
                * ca.sumsqr(position_error)
            )

            # 控制输入代价

            cost += (
                wv
                * ca.sumsqr(
                    self.U[:, k]
                )
            )

            # 控制输入平滑

            cost += (
                ws
                * ca.sumsqr(
                    self.U[:, k] - previous
                )
            )

        # ======================================
        # 6. 设置优化目标
        # ======================================

        self.opti.minimize(
            cost
        )

        # ======================================
        # 7. 配置 IPOPT
        # ======================================

        self.opti.solver(

            "ipopt",

            {

                "expand": True

            },

            {

                "max_iter": 100,

                "print_level": 0,

                "tol": 1e-4,

            }

        )

    def solve(

        self,

        q_current,

        qdot_previous,

        position_reference,

    ):

        self.opti.set_value(

            self.q0,

            q_current

        )

        self.opti.set_value(

            self.qdot_previous,

            qdot_previous

        )

        self.opti.set_value(

            self.position_reference,

            position_reference

        )

        solution = self.opti.solve()

        qdot_sequence = (
            solution.value(
                self.U
            )
        )

        return qdot_sequence[:, 0]