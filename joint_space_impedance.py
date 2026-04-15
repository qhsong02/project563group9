import src.mujoco_viewer as mujoco_viewer
import time
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
import pinocchio as pin

class PandaEnv(mujoco_viewer.CustomViewer):
    def __init__(self, scene_xml, arm_xml):
        super().__init__(scene_xml, 3, azimuth=-45, elevation=-30)
        self.scene_xml = scene_xml
        self.arm_xml = arm_xml
        
        self.initial_pos = self.model.key_qpos[0]
        self.data.qpos[:7] = self.initial_pos[:7]
        self.data.qvel[:7] = np.zeros(7)

        self.step = 0
        self.max_steps = 6000
        self.time_list = []
        self.actual_q_list = []
        self.desired_q_list = []
        self.has_plotted = False

    def runBefore(self):
        self.pin_model = pin.RobotWrapper.BuildFromMJCF(self.arm_xml).model
        self.pin_data = self.pin_model.createData()
        self.last_v = np.zeros(7)

##------Control Algorithm Start
##------Joint Space Impedance Control
    def runFunc(self):
        dt = self.model.opt.timestep
        q7 = self.data.qpos[:7].copy()
        q_des7 = self.initial_pos[:7].copy()
        v7 = self.data.qvel[:7].copy()
        q = q7.copy()
        v = v7.copy()
        a = (v - self.last_v) / self.model.opt.timestep
        self.last_v = v.copy()
        # a = np.zeros(7)
        v = np.concatenate((v, np.zeros(2)))
        q = np.concatenate((q, np.zeros(2)))
        a = np.concatenate((a, np.zeros(2)))
        dynamics_tau = pin.rnea(self.pin_model, self.pin_data, q, v, a)

        IMPENDANCE_COMPENSATION = True  
        if IMPENDANCE_COMPENSATION:
            self.Kp = np.diag([100] * 7)
            self.Kd = np.diag([70] * 7)
        else:
            self.Kp = np.diag([0] * 7)
            self.Kd = np.diag([0] * 7)
        error = self.initial_pos - q
        # ----------------------------
        # Joint_Space impedance
        #    F = Kp * err - Kd * v_ee
        # ----------------------------
        impedence_tau = self.Kp @ error[:7] - self.Kd @ v[:7]
        impedence_tau = np.concatenate((impedence_tau, np.zeros(2))) 

        # ----------------------------
        # Control Law
        # ----------------------------
        tau = dynamics_tau + impedence_tau
        
        self.data.ctrl[:7] = tau[:7]
        print(f"Total Torque: {np.round(tau[:7], 2)}")
        print(f"impedence_tau: {np.round(impedence_tau[:7], 2)}")

        self.time_list.append(self.step * dt)
        self.actual_q_list.append(q7)
        self.desired_q_list.append(q_des7)
        self.step += 1

        if self.step >= self.max_steps and not self.has_plotted:
            self.has_plotted = True
            self.plotJointPosition()

    def plotJointPosition(self):
        times = np.array(self.time_list)
        actual_q = np.array(self.actual_q_list)
        desired_q = np.array(self.desired_q_list)

        fig, axes = plt.subplots(7, 1, figsize=(10, 14), sharex=True)
        fig.suptitle('Joint Position Tracking: Actual vs Desired', fontsize=14, fontweight='bold')
        for i in range(7):
            axes[i].plot(times, actual_q[:, i], label='actual_q', color='tab:blue', linewidth=1.5)
            axes[i].plot(times, desired_q[:, i], label='desired_q', color='tab:orange', linestyle='--', linewidth=1.5)
            axes[i].set_ylabel(f'joint{i + 1} (rad)')
            axes[i].grid(True, alpha=0.3) 
            axes[i].legend(loc='upper right')
        axes[-1].set_xlabel('time (s)')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    SCENE_XML = "model/franka_emika_panda/scene_tau.xml"
    ARM_XML = "model/franka_emika_panda/panda_tau.xml"
    env = PandaEnv(SCENE_XML, ARM_XML)
    env.run_loop()
