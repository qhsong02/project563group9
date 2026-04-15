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
        # Get initial joint configuration from MuJoCo keyframe
        # key_qpos[0] corresponds to the first keyframe (typically the default pose)
        self.initial_pos = self.model.key_qpos[0]
        self.data.qpos[:7] = self.initial_pos[:7]
        self.data.qvel[:7] = np.zeros(7)

        self.step = 0
        self.step_list = []
        self.dynamics_tau_list = []
        self.task_tau_list = []
        self.ee_pos_list = []

    def runBefore(self):
        # Pinocchio model
        self.pin_model = pin.RobotWrapper.BuildFromMJCF(self.arm_xml).model
        self.pin_data = self.pin_model.createData()

        self.last_v = np.zeros(7)

        # -------- end effector frame --------
        self.ee_frame_name = "ee_center_body"
        self.ee_frame_id = self.pin_model.getFrameId(self.ee_frame_name)

        if self.ee_frame_id >= len(self.pin_model.frames):
            raise ValueError(f"Frame {self.ee_frame_name} not found in Pinocchio model.")

        
        
        q0 = np.concatenate((self.initial_pos[:7], np.zeros(2)))
        pin.forwardKinematics(self.pin_model, self.pin_data, q0)
        pin.updateFramePlacements(self.pin_model, self.pin_data)
        # Desired end-effectot pose
        self.M_des = self.pin_data.oMf[self.ee_frame_id].copy()
        self.ee_ref_pos = self.M_des.translation.copy()

        # Task-space stiffness / damping
        # First 3 DOF: translational; last 3 DOF: rotational
        self.Kx = np.diag([80.0, 80.0, 80.0, 30, 30.0, 30.0])
        self.Dx = np.diag([40.0, 40.0, 40.0, 10.0, 10.0, 10.0])

##------Control Algorithm Start
##------Task Space Impedance Control
    def runFunc(self):
        # MuJoCo current joint state
        q7 = self.data.qpos[:7].copy()
        v7 = self.data.qvel[:7].copy()

        # Panda MJCF in Pinocchio is 9Dof（7 arm + 2 finger）
        q = np.concatenate((q7, np.zeros(2)))
        v = np.concatenate((v7, np.zeros(2)))

        # Joints Accelerations
        a7 = (v7 - self.last_v) / self.model.opt.timestep
        self.last_v = v7.copy()
        a = np.concatenate((a7, np.zeros(2)))

        # ----------------------------
        # 1) Dynamics compensation (tau_dyn)
        # ----------------------------
        tau_dyn = pin.rnea(self.pin_model, self.pin_data, q, v, a)
        tau_g = pin.computeGeneralizedGravity(self.pin_model, self.pin_data, q)
        # ----------------------------
        # 2) Current end-effector pose, Jacobian, and end-effector velocity
        # ----------------------------
        pin.forwardKinematics(self.pin_model, self.pin_data, q, v)
        pin.updateFramePlacements(self.pin_model, self.pin_data)

        # Current end-effector pose
        M_cur = self.pin_data.oMf[self.ee_frame_id] # Transformation matrix
        ee_pos_cur = M_cur.translation.copy()

        # pose error between current and desired end-effector poses
        # Map SE(3) error to se(3) (6D error vector) via logarithm map
        M_err = M_cur.actInv(self.M_des) 
        err_se3 = pin.log6(M_err).vector   # [translation_error, rotation_error]

        # get current end-effecot velocity（R6 twist）
        v_frame = pin.getFrameVelocity(
            self.pin_model,
            self.pin_data,
            self.ee_frame_id,
            pin.ReferenceFrame.LOCAL
        ).vector

        # Jacobian
        J = pin.computeFrameJacobian(
            self.pin_model,
            self.pin_data,
            q,
            self.ee_frame_id,
            pin.ReferenceFrame.LOCAL
        )

        # ----------------------------
        # 3) Cartesian_Space impedance
        #    F = Kx * err - Dx * v_ee
        #    od_dot, wd = 0
        # ----------------------------
        F_task = self.Kx @ err_se3 - self.Dx @ v_frame

        # # Map to joint torques
        tau_task = J.T @ F_task

        # ----------------------------
        # 4) Control Law
        # ----------------------------
        #tau = tau_dyn + tau_task
        tau = tau_g + tau_task   
        # only control first 7 joint
        self.data.ctrl[:7] = tau[:7]

        print(f"tau_dyn      : {np.round(tau_dyn[:7], 2)}")
        print(f"tau_task     : {np.round(tau_task[:7], 2)}")
        print(f"total_tau    : {np.round(tau[:7], 2)}")
        print(f"pose_err xyz : {np.round(err_se3[:3], 4)}")
        print(f"pose_err rot : {np.round(err_se3[3:], 4)}")

        self.step += 1
        self.step_list.append(self.step)
        self.dynamics_tau_list.append(tau_dyn[:7].copy())
        self.task_tau_list.append(tau_task[:7].copy())
        self.ee_pos_list.append(ee_pos_cur)

        if self.step == 6000:
            self.plotTorque()

    def plotTorque(self):
        steps = np.array(self.step_list)
        dynamics_tau = np.array(self.dynamics_tau_list)
        task_tau = np.array(self.task_tau_list)
        ee_pos = np.array(self.ee_pos_list)

        fig, axes = plt.subplots(7, 1, figsize=(10, 14), sharex=True)
        fig.suptitle('dynamics_tau & taskspace_impedance_tau', fontsize=14, fontweight='bold')
        joint_names = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'j7']

        for i in range(7):
            axes[i].plot(steps, dynamics_tau[:, i], label='dynamics_tau', color='blue', linewidth=1.5)
            axes[i].plot(steps, task_tau[:, i], label='task_tau', color='red', linewidth=1.5)
            axes[i].set_ylabel(f'{joint_names[i]} Tau (N·m)')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend(loc='upper right')

        axes[-1].set_xlabel('step')
        plt.tight_layout()

        fig_pos, axes_pos = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        fig_pos.suptitle('end-effector position vs initial position', fontsize=14, fontweight='bold')
        axis_names = ['x', 'y', 'z']

        for i in range(3):
            axes_pos[i].plot(steps, ee_pos[:, i], label=f'ee_{axis_names[i]}', color='tab:blue', linewidth=1.5)
            axes_pos[i].axhline(
                self.ee_ref_pos[i],
                label=f'initial_{axis_names[i]}',
                color='tab:orange',
                linestyle='--',
                linewidth=1.5
            )
            axes_pos[i].set_ylabel(f'{axis_names[i]} (m)')
            axes_pos[i].grid(True, alpha=0.3)
            axes_pos[i].legend(loc='upper right')

        axes_pos[-1].set_xlabel('step')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    SCENE_XML = "model/franka_emika_panda/scene_tau.xml"
    ARM_XML = "model/franka_emika_panda/panda_tau.xml"

    env = PandaEnv(SCENE_XML, ARM_XML)
    env.run_loop()
