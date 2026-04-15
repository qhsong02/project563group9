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

        # Circular trajectory in XY plane.
        self.circle_radius = 0.16
        self.circle_period = 8.0
        self.circle_center = M0.translation.copy() + np.array([-self.circle_radius, 0.0, 0.0])

        # Desired pose container, updated online.
        self.M_des = pin.SE3(self.R_des, M0.translation.copy())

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

        # Visualize desired circular path.
        theta_vis = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        circle_points = np.column_stack(
            [
                self.circle_center[0] + self.circle_radius * np.cos(theta_vis),
                self.circle_center[1] + self.circle_radius * np.sin(theta_vis),
                np.full_like(theta_vis, self.circle_center[2]),
            ]
        )
        vis_positions = np.vstack([self.circle_center, circle_points])
        self.addVisuGeom(
            geoms_pos=vis_positions,
            geoms_type=["sphere"] * len(vis_positions),
            geoms_size=np.array([[0.01, 0.0, 0.0]] + [[0.006, 0.0, 0.0]] * len(circle_points)),
            geoms_rgba=np.array([[0.1, 0.7, 0.2, 0.8]] + [[0.95, 0.55, 0.1, 0.65]] * len(circle_points)),
        )

    def _circle_trajectory(self, t):
        """Generate constant-speed circular trajectory in XY plane."""
        omega = 2.0 * np.pi / self.circle_period
        theta = omega * t

        pos_des = self.circle_center + np.array(
            [
                self.circle_radius * np.cos(theta),
                self.circle_radius * np.sin(theta),
                0.0,
            ]
        )
        vel_des = np.array(
            [
                -self.circle_radius * omega * np.sin(theta),
                self.circle_radius * omega * np.cos(theta),
                0.0,
            ]
        )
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
        pos_des, _ = self._circle_trajectory(t)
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
        fig_pos.suptitle("Circular Cartesian tracking in XY plane", fontsize=14, fontweight="bold")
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
        ax_xy.scatter(self.circle_center[0], self.circle_center[1], c="tab:green", s=80, label="circle center")
        ax_xy.scatter(des_pos[0, 0], des_pos[0, 1], c="tab:red", s=80, label="start point")
        ax_xy.set_xlabel("x (m)")
        ax_xy.set_ylabel("y (m)")
        ax_xy.set_title("End-effector XY circular trajectory")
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
