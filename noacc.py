import src.mujoco_viewer as mujoco_viewer
import mujoco
import numpy as np
import matplotlib.pyplot as plt
import pinocchio as pin


class PandaEnv(mujoco_viewer.CustomViewer):
    def __init__(self, scene_xml, arm_xml):
        super().__init__(scene_xml, 3, azimuth=-45, elevation=-30)
        self.scene_xml = scene_xml
        self.arm_xml = arm_xml

        # Initialize from the first keyframe.
        self.initial_pos = self.model.key_qpos[0]
        self.data.qpos[:7] = self.initial_pos[:7]
        self.data.qvel[:7] = np.zeros(7)

        self.step = 0
        self.max_steps = 9000

        self.time_list = []
        self.ee_pos_list = []
        self.des_pos_list = []
        self.pos_err_norm_list = []
        self.task_tau_list = []
        self.total_tau_list = []

    def runBefore(self):
        # Pinocchio model
        self.pin_model = pin.RobotWrapper.BuildFromMJCF(self.arm_xml).model
        self.pin_data = self.pin_model.createData()

        # End-effector frame
        self.ee_frame_name = "ee_center_body"
        self.ee_frame_id = self.pin_model.getFrameId(self.ee_frame_name)
        if self.ee_frame_id >= len(self.pin_model.frames):
            raise ValueError(f"Frame {self.ee_frame_name} not found in Pinocchio model.")

        q0 = np.concatenate((self.initial_pos[:7], np.zeros(2)))
        pin.forwardKinematics(self.pin_model, self.pin_data, q0)
        pin.updateFramePlacements(self.pin_model, self.pin_data)

        M0 = self.pin_data.oMf[self.ee_frame_id].copy()
        self.R_des = M0.rotation.copy()

        # A/B waypoints for simplified pick-and-place (same height plane).
        self.point_a = M0.translation.copy()
        self.point_b = self.point_a + np.array([0.0, 0.32, 0.0]) ## distance between point a and point b
        self.point_b[2] = self.point_a[2]

        # One-way time (A->B or B->A)
        self.half_cycle_time = 4.0

        # Desired pose container, updated online.
        self.M_des = pin.SE3(self.R_des, self.point_a)

        # Cartesian impedance gains (position + orientation).
        self.Kx = np.diag([130.0, 130.0, 160.0, 30.0, 30.0, 30.0])
        self.Dx = np.diag([35.0, 35.0, 40.0, 8.0, 8.0, 8.0])

        # Integral action on translational error for disturbance rejection.
        self.Ki_pos = np.diag([0, 0, 0])
        ##self.Ki_pos = np.diag([18.0, 18.0, 22.0])
        self.int_err_pos = np.zeros(3)
        self.int_err_limit = np.array([0.05, 0.05, 0.05])

        # Extra joint damping + safety torque limit.
        self.joint_damping = 1.8
        self.tau_limit = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])

        # Visualize A/B target points.
        self.addVisuGeom(
            geoms_pos=np.vstack([self.point_a, self.point_b]),
            geoms_type=["sphere", "sphere"],
            geoms_size=np.array([[0.015, 0.0, 0.0], [0.015, 0.0, 0.0]]),
            geoms_rgba=np.array([
                [0.2, 0.8, 0.2, 0.8],
                [0.9, 0.5, 0.1, 0.8],
            ]),
        )

    def _smoothstep_ab_ba(self, t):
        """Generate smooth A<->B motion with zero speed at the turning points."""
        t_half = self.half_cycle_time
        cycle_time = 2.0 * t_half
        phase = np.mod(t, cycle_time)

        if phase < t_half:
            s = phase / t_half
            direction = self.point_b - self.point_a
            start = self.point_a
        else:
            s = (phase - t_half) / t_half
            direction = self.point_a - self.point_b
            start = self.point_b

        blend = 0.5 * (1.0 - np.cos(np.pi * s))
        blend_dot = 0.5 * np.pi * np.sin(np.pi * s) / t_half

        pos_des = start + direction * blend
        vel_des = direction * blend_dot
        return pos_des, vel_des

    def runFunc(self):
        dt = self.model.opt.timestep
        t = self.step * dt

        # MuJoCo current joint state
        q7 = self.data.qpos[:7].copy()
        v7 = self.data.qvel[:7].copy()

        # Panda in Pinocchio is 9 DoF (7 arm + 2 fingers)
        q = np.concatenate((q7, np.zeros(2)))
        v = np.concatenate((v7, np.zeros(2)))

        # 1) Gravity compensation
        tau_g = pin.computeGeneralizedGravity(self.pin_model, self.pin_data, q)

        # 2) Kinematics
        pin.forwardKinematics(self.pin_model, self.pin_data, q, v)
        pin.updateFramePlacements(self.pin_model, self.pin_data)

        M_cur = self.pin_data.oMf[self.ee_frame_id]
        ee_pos_cur = M_cur.translation.copy()

        ## Update desired end-effector position 
        pos_des, _ = self._smoothstep_ab_ba(t)
        self.M_des = pin.SE3(self.R_des, pos_des)

        # Pose error in se(3)
        M_err = M_cur.actInv(self.M_des)
        err_se3 = pin.log6(M_err).vector

        # End-effector spatial velocity (LOCAL frame)
        v_frame = pin.getFrameVelocity(
            self.pin_model,
            self.pin_data,
            self.ee_frame_id,
            pin.ReferenceFrame.LOCAL,
        ).vector

        # Jacobian in LOCAL frame
        J = pin.computeFrameJacobian(
            self.pin_model,
            self.pin_data,
            q,
            self.ee_frame_id,
            pin.ReferenceFrame.LOCAL,
        )

        # Integral term on translational error (anti-windup).
        self.int_err_pos += err_se3[:3] * dt
        self.int_err_pos = np.clip(self.int_err_pos, -self.int_err_limit, self.int_err_limit)

        # 3) Cartesian impedance with integral compensation
        F_task = self.Kx @ err_se3 - self.Dx @ v_frame
        F_task[:3] += self.Ki_pos @ self.int_err_pos

        tau_task = J.T @ F_task

        # 4) Control law (no acceleration compensation)
        tau = tau_g + tau_task
        ####tau[:7] -= self.joint_damping * v7
        ####tau[:7] = np.clip(tau[:7], -self.tau_limit, self.tau_limit)
        self.data.ctrl[:7] = tau[:7]

        # Logging
        self.time_list.append(t)
        self.ee_pos_list.append(ee_pos_cur)
        self.des_pos_list.append(pos_des)
        self.pos_err_norm_list.append(np.linalg.norm(ee_pos_cur - pos_des))
        self.task_tau_list.append(tau_task[:7].copy())
        self.total_tau_list.append(tau[:7].copy())

        if self.step % 250 == 0:
            print(
                f"t={t:5.2f}s | ||e_pos||={np.linalg.norm(ee_pos_cur - pos_des):.4f} m"
            )

        self.step += 1
        if self.step == self.max_steps:
            self.plotResults()

    def plotResults(self):
        t = np.array(self.time_list)
        ee_pos = np.array(self.ee_pos_list)
        des_pos = np.array(self.des_pos_list)
        err_norm = np.array(self.pos_err_norm_list)
        task_tau = np.array(self.task_tau_list)
        total_tau = np.array(self.total_tau_list)

        # 1) Cartesian position tracking
        fig_pos, axes_pos = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        fig_pos.suptitle("Pick-and-place-like Cartesian tracking (A<->B, same height)", fontsize=14, fontweight="bold")
        names = ["x", "y", "z"]
        min_spans = np.array([0.20, 0.30, 0.20])  # Keep a reasonable visual scale for each axis.
        for i in range(3):
            axes_pos[i].plot(t, ee_pos[:, i], label=f"actual_{names[i]}", color="tab:blue", linewidth=1.5)
            axes_pos[i].plot(t, des_pos[:, i], label=f"desired_{names[i]}", color="tab:orange", linestyle="--", linewidth=1.4)
            y_all = np.concatenate([ee_pos[:, i], des_pos[:, i]])
            y_min = float(np.min(y_all))
            y_max = float(np.max(y_all))
            span = y_max - y_min
            if span < min_spans[i]:
                center = 0.5 * (y_min + y_max)
                y_min = center - 0.5 * min_spans[i]
                y_max = center + 0.5 * min_spans[i]
            pad = 0.05 * (y_max - y_min)
            axes_pos[i].set_ylim(y_min - pad, y_max + pad)
            axes_pos[i].set_ylabel(f"{names[i]} (m)")
            axes_pos[i].grid(True, alpha=0.3)
            axes_pos[i].legend(loc="upper right")
        axes_pos[-1].set_xlabel("time (s)")
        plt.tight_layout()

        # 2) XY path view
        fig_xy = plt.figure(figsize=(8, 6))
        ax_xy = fig_xy.add_subplot(111)
        ax_xy.plot(des_pos[:, 0], des_pos[:, 1], "--", color="tab:orange", linewidth=2.0, label="desired path")
        ax_xy.plot(ee_pos[:, 0], ee_pos[:, 1], color="tab:blue", linewidth=1.5, label="actual path")
        ax_xy.scatter(self.point_a[0], self.point_a[1], c="tab:green", s=80, label="A")
        ax_xy.scatter(self.point_b[0], self.point_b[1], c="tab:red", s=80, label="B")
        ax_xy.set_xlabel("x (m)")
        ax_xy.set_ylabel("y (m)")
        ax_xy.set_title("End-effector XY trajectory")
        ax_xy.axis("equal")
        ax_xy.grid(True, alpha=0.3)
        ax_xy.legend(loc="best")
        plt.tight_layout()

        # 3) Error norm
        fig_err = plt.figure(figsize=(10, 4.5))
        ax_err = fig_err.add_subplot(111)
        ax_err.plot(t, err_norm, color="tab:purple", linewidth=1.7, label="||x - x_d||")
        ax_err.set_xlabel("time (s)")
        ax_err.set_ylabel("position error norm (m)")
        ax_err.set_title("Tracking error")
        ax_err.grid(True, alpha=0.3)
        ax_err.legend(loc="upper right")
        plt.tight_layout()

        # 4) Joint torques
        fig_tau, axes_tau = plt.subplots(7, 1, figsize=(10, 13), sharex=True)
        fig_tau.suptitle("Joint torque: task part and total command", fontsize=14, fontweight="bold")
        for i in range(7):
            axes_tau[i].plot(t, task_tau[:, i], label="task_tau", color="tab:red", linewidth=1.0)
            axes_tau[i].plot(t, total_tau[:, i], label="total_tau", color="tab:blue", linewidth=1.0)
            axes_tau[i].set_ylabel(f"j{i+1} (N*m)")
            axes_tau[i].grid(True, alpha=0.3)
            axes_tau[i].legend(loc="upper right")
        axes_tau[-1].set_xlabel("time (s)")
        plt.tight_layout()

        plt.show()


if __name__ == "__main__":
    SCENE_XML = "model/franka_emika_panda/scene_tau.xml"
    ARM_XML = "model/franka_emika_panda/panda_tau.xml"

    env = PandaEnv(SCENE_XML, ARM_XML)
    env.run_loop()
