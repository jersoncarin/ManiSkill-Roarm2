import copy

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.registration import register_agent
from mani_skill.utils import common
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill import PACKAGE_ASSET_DIR

@register_agent()
class RoArm2(BaseAgent):
    uid = "roarm2"
    urdf_path =  f"{PACKAGE_ASSET_DIR}/robots/roarm2/roarm_description.urdf"

    urdf_config = dict(
        _materials=dict(
            gripper=dict(
                static_friction=2.0,
                dynamic_friction=2.0,
                restitution=0.0,
            )
        ),
        link=dict(
            gripper_link=dict(
                material="gripper",
                patch_radius=0.1,
                min_patch_radius=0.1,
            ),
        ),
    )

    keyframes = dict(
        rest=Keyframe(
            # [joint1, joint2, joint3, gripper]
            # last joint is the gripper: 0.0 = closed, 1.5 = open
            qpos=np.array([1.5708, 0.0, 1.5708, 1.5], dtype=np.float32),
            pose=sapien.Pose(q=euler2quat(0, 0, np.pi / 2)),
        )
    )

    arm_joint_names = [
        "base_link_to_link1",
        "link1_to_link2",
        "link2_to_link3",
    ]

    gripper_joint_names = [
        "link3_to_gripper_link",
    ]

    @property
    def _controller_configs(self):
        joint_names = self.arm_joint_names + self.gripper_joint_names

        pd_joint_pos = PDJointPosControllerConfig(
            joint_names,
            lower= [-3.1416, -1.5708, -1, 0.0],
            upper=[3.1416, 1.5708, 2.95, 1.5],
            stiffness=[1e3] * 4,
            damping=[1e2] * 4,
            force_limit=100,
            normalize_action=False,
        )

        # max delta permitted of 0.05 since the robot is not as accurate as more expensive arms
        # and moving too fast can cause the robot to shake too much and damage the hardware
        pd_joint_delta_pos = PDJointPosControllerConfig(
            joint_names,
            [-0.08, -0.08, -0.08, -0.3],
            [0.08, 0.08, 0.08, 0.3],
            stiffness=[1e3] * 4,
            damping=[1e2] * 4,
            force_limit=100,
            use_delta=True,
            use_target=False,
        )

        pd_joint_target_delta_pos = copy.deepcopy(pd_joint_delta_pos)
        pd_joint_target_delta_pos.use_target = True

        controller_configs = dict(
            pd_joint_delta_pos=pd_joint_delta_pos,
            pd_joint_pos=pd_joint_pos,
            pd_joint_target_delta_pos=pd_joint_target_delta_pos,
        )
        return deepcopy_dict(controller_configs)

    def _after_loading_articulation(self):
        super()._after_loading_articulation()

        self.ee_link = self.robot.links_map["hand_tcp"]
        self.gripper_link = self.robot.links_map["gripper_link"]

        self.arm_joints = [self.robot.active_joints_map[name] for name in self.arm_joint_names]
        self.gripper_joints = [self.robot.active_joints_map[name] for name in self.gripper_joint_names]

    @property
    def tcp_pose(self):
        return Pose.create(self.ee_link.pose)

    @property
    def tcp_pos(self):
        return self.ee_link.pose.p

    def is_static(self, threshold=0.2):
        # Exclude the last joint because it is the gripper
        qvel = self.robot.get_qvel()[:, :-1]
        return torch.max(torch.abs(qvel), dim=1)[0] <= threshold

    def is_grasping(self, obj: Actor, min_force=1.0, close_thresh=0.7):
        contact_forces = self.scene.get_pairwise_contact_forces(self.gripper_link, obj)
        force_norm = torch.linalg.norm(contact_forces, dim=1)

        gripper_q = self.robot.get_qpos()[:, -1]

        has_contact = force_norm > min_force
        is_closed_enough = gripper_q < close_thresh

        return has_contact & is_closed_enough

    @staticmethod
    def build_grasp_pose(approaching, closing, center):
        """
        Build a grasp pose using orthogonal approaching/closing directions.
        """
        assert np.abs(1 - np.linalg.norm(approaching)) < 1e-3
        assert np.abs(1 - np.linalg.norm(closing)) < 1e-3
        assert np.abs(approaching @ closing) <= 1e-3

        ortho = np.cross(closing, approaching)
        T = np.eye(4)
        T[:3, :3] = np.stack([ortho, closing, approaching], axis=1)
        T[:3, 3] = center
        return sapien.Pose(T)