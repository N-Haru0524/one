import os

import numpy as np
from urdf_parser_py.urdf import Cylinder

import one.utils.constant as ouc
import one.utils.math as oum
import one.scene.collision_shape as osc
import one.robots.base.mech_base as orbmb
import one.robots.base.urdf_loader as orul
import one.robots.end_effectors.inspire.rh56dfq.rh56dfq as oeirh
from one.manipulation.arm import Arm


_URDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'urdf')


def prepare_mechstruct(collision_type=ouc.CollisionType.MESH):
    """Load the Unitree G1 (29 dof, rev 1.0) URDF into a MechStruct.

    The shoulder pitch / roll links collide as the cylinders the URDF gives
    them. MuJoCo collides the convex hull of a mesh, and with hulls a hanging
    upper arm (roll 0) hits the torso as soon as the shoulder pitches, where
    the real parts are 3 mm apart."""
    urdf_path = os.path.join(_URDF_DIR, 'g1_29dof_rev_1_0.urdf')
    urdf = orul.load_robot_from_xacro(urdf_path, base_dir=_URDF_DIR)
    structure = orul.urdf_to_mechstruct(
        urdf, _URDF_DIR,
        collision_type=collision_type,
        res_dir=os.path.dirname(_URDF_DIR))
    for ul in urdf.links:
        col = ul.collision
        if col is None or not isinstance(col.geometry, Cylinder):
            continue
        lnk = structure.lnk_map[ul.name]
        lnk.collisions.clear()
        lnk.add_collision(osc.CylinderCollisionShape(
            radius=col.geometry.radius, half_length=col.geometry.length / 2,
            rotmat=oum.rotmat_from_euler(*col.origin.rpy, order='sxyz'),
            pos=np.array(col.origin.xyz, dtype=np.float32)))
    return structure


class G1(orbmb.MechBase):
    """Unitree G1 humanoid (29 dof, rev 1.0), bare: the arms end at the
    ``*_wrist_yaw_link`` flanges (tcps ``left_flange`` / ``right_flange``).
    Mount hands there, or use :class:`G1RH56DFQ`.

    The root link is the pelvis, x forward, y left, z up. ``pos`` defaults to
    the origin, so the feet are below z = 0; pass ``pos=(0, 0, G1.STAND_HEIGHT)``
    to stand the robot (all joints at 0) on the z = 0 plane.

    ``qs`` also holds the fixed joints. The 29 driven joints, in ``qs`` order,
    are in Unitree's motor order (``LowCmd_.motor_cmd[0:29]``): see
    ``motor_qs`` for reading them; ``fk`` accepts the 29 values directly.

    The ``*_arm`` chains keep the waist still, the ``*_arm_waist`` chains add
    its 3 joints. No balance is considered anywhere.
    """

    STAND_HEIGHT = 0.793  # pelvis height with straight legs (m)

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct()

    def __init__(self, rotmat=None, pos=None, home_qs=None, is_floating=True):
        super().__init__(rotmat=rotmat, pos=pos,
                         home_qs=home_qs, is_floating=is_floating)
        lm = self.structure.lnk_map
        self.add_chain('waist', lm['pelvis'], lm['torso_link'])
        for side in ('left', 'right'):
            flange = f'{side}_wrist_yaw_link'
            self.add_chain(f'{side}_arm', lm['torso_link'], lm[flange])
            self.add_chain(f'{side}_arm_waist', lm['pelvis'], lm[flange])
            self.add_chain(f'{side}_leg', lm['pelvis'],
                           lm[f'{side}_ankle_roll_link'])
            self.add_tcp(f'{side}_flange', self.lnk(flange))

    @property
    def motor_qs(self):
        """The 29 driven joint angles in Unitree's motor order (a copy)."""
        return self.qs[self._compiled.active_jnt_ids_mask]

    def lnk(self, name):
        lidx = self.structure.compiled.lidx_map[self.structure.lnk_map[name]]
        return self.runtime_lnks[lidx]

    def jnt(self, name):
        return self.structure.jnt_map[name]


class G1RH56DFQ(G1):
    """G1 with two Inspire RH56DFQ hands on the arm flanges. Reach with a hand
    tcp via cross-object ik, e.g.
        robot.ik(p, R, chain='left_arm', tcp=robot.left_hand.tcp('power_center'))
    ``left_arm`` / ``right_arm`` carry the planning verbs and move only the arm.
    """

    # wrist_yaw_link -> hand base, from Unitree's G1 + RH56DFQ URDF
    _HAND_POS = (0.0415, 0.0, 0.0)
    _HAND_RPY = {'left': (0.0, 0.0, oum.pi / 2),
                 'right': (oum.pi, 0.0, -oum.pi / 2)}

    def __init__(self, rotmat=None, pos=None, home_qs=None, is_floating=True):
        super().__init__(rotmat=rotmat, pos=pos,
                         home_qs=home_qs, is_floating=is_floating)
        self.left_hand = oeirh.RH56DFQLeft()
        self.right_hand = oeirh.RH56DFQRight()
        for side, hand in (('left', self.left_hand), ('right', self.right_hand)):
            mount_tf = oum.tf_from_pos_rotmat(
                pos=np.array(self._HAND_POS, dtype=np.float32),
                rotmat=oum.rotmat_from_euler(*self._HAND_RPY[side], order='sxyz'))
            self.mount(hand, self.lnk(f'{side}_wrist_yaw_link'), mount_tf,
                       update=True)
        self.left_arm = Arm(self, 'left_arm')
        self.right_arm = Arm(self, 'right_arm')

    def clone(self):
        new = super().clone()
        # MechBase.clone copies the mounted hands but not these handles
        for child in new._mountings:
            if isinstance(child, oeirh.RH56DFQLeft):
                new.left_hand = child
            elif isinstance(child, oeirh.RH56DFQRight):
                new.right_hand = child
        new.left_arm = Arm(new, 'left_arm')
        new.right_arm = Arm(new, 'right_arm')
        return new


if __name__ == '__main__':
    import one.viewer.world as ovw
    import one.scene.scene_object_primitive as ossop

    base = ovw.World(cam_pos=(2.2, 1.4, 1.4), cam_lookat_pos=(0.0, 0.0, 0.75))
    ossop.frame().attach_to(base.scene)
    ossop.plane().attach_to(base.scene)
    robot = G1RH56DFQ(pos=(0.0, 0.0, G1.STAND_HEIGHT))
    robot.attach_to(base.scene)
    base.run()
