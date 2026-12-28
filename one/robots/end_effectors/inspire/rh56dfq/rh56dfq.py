import os

import numpy as np

import one.utils.constant as ouc
import one.utils.math as oum
import one.robots.base.mech_base as orbmb
import one.robots.base.urdf_loader as orul
import one.robots.end_effectors.ee_mixins as oremx


_URDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'urdf')


def prepare_mechstruct(side, collision_type=ouc.CollisionType.CVXHULL):
    """Load one side ('left' / 'right') of the Inspire RH56DFQ hand into a
    MechStruct. The link meshes are dense (about 119k triangles per hand), so
    collision uses each link's convex hull by default: antipodal planning is
    impractically slow on the raw meshes, and MuJoCo collides hulls anyway."""
    urdf_path = os.path.join(_URDF_DIR, f'rh56dfq_{side}.urdf')
    urdf = orul.load_robot_from_xacro(urdf_path, base_dir=_URDF_DIR)
    return orul.urdf_to_mechstruct(
        urdf, _URDF_DIR,
        collision_type=collision_type,
        res_dir=os.path.dirname(_URDF_DIR))


class _RH56DFQ(oremx.DexHandMixin, orbmb.MechBase):
    """Inspire RH56DFQ dexterous hand (one side): 12 joints, 6 of them driven
    (thumb yaw, thumb pitch, one per finger); the others are URDF mimics.

    In the hand base frame the fingers extend along -y and the palm faces -x.
    The two sides are the manufacturer's separate models and are not exact
    mirror images, so the tcps are given per side.

    Tcps are ``pinch_center`` / ``tripod_center`` / ``power_center``. For pinch
    and tripod, tcp y runs from the thumb pad to the finger pad(s) at 70 %
    closure. In all three, tcp z is the approach direction, out of the palm.
    """

    _PREFIX = None      # 'L_' / 'R_' joint and link name prefix
    _CENTER_TFS = None  # {primitive: (pos, rotmat)} in the hand base frame

    _TUCK = 1.6  # curl of the fingers that take no part in the grasp

    # preshape: held fixed. The thumb is swung opposite the fingers and stays
    #           there, which keeps the pads facing each other from about 60 mm
    #           down to a few mm; closing the thumb too makes them meet at an
    #           angle, so flat-sided objects hit the finger edges.
    # closing:  scaled by the closure amount; at 1.0 the pads just touch
    # pads:     (thumb, [opposing fingers]) for the parallel-jaw view
    _GRASP_TABLE = {
        'pinch': {
            'preshape': {'thumb_proximal_yaw': 1.2, 'thumb_proximal_pitch': 0.2},
            'closing': {'index_proximal': 1.0},
            'pads': ('thumb', ['index']),
        },
        'tripod': {
            'preshape': {'thumb_proximal_yaw': 1.3, 'thumb_proximal_pitch': 0.2},
            'closing': {'index_proximal': 1.0, 'middle_proximal': 1.0},
            'pads': ('thumb', ['index', 'middle']),
        },
        'power': {
            'preshape': {},
            'closing': {'thumb_proximal_yaw': 1.2, 'thumb_proximal_pitch': 0.15,
                        'index_proximal': 1.3, 'middle_proximal': 1.3,
                        'ring_proximal': 1.3, 'pinky_proximal': 1.3},
            'pads': None,
        },
    }

    def __init__(self, rotmat=None, pos=None):
        super().__init__(rotmat=rotmat, pos=pos)
        for primitive, (c_pos, c_rotmat) in self._CENTER_TFS.items():
            self.add_tcp(f'{primitive}_center', self.runtime_root_lnk,
                         oum.tf_from_pos_rotmat(
                             pos=np.array(c_pos, dtype=np.float32),
                             rotmat=np.array(c_rotmat, dtype=np.float32)))

    def grasp_spec(self, primitive):
        p = self._PREFIX
        t = self._GRASP_TABLE[primitive]
        preshape = {f'{p}{j}_joint': v for j, v in t['preshape'].items()}
        closing = {f'{p}{j}_joint': v for j, v in t['closing'].items()}
        tuck = {f'{p}{f}_proximal_joint': self._TUCK
                for f in ('index', 'middle', 'ring', 'pinky')
                if f'{f}_proximal' not in t['closing']}
        pads = t['pads']
        thumb_pad = None if pads is None else f'{p}{pads[0]}_distal'
        opp_pads = None if pads is None else [
            f'{p}{f}_intermediate' for f in pads[1]]
        return oremx.DexGraspSpec(
            preshape=preshape, closing=closing, tuck=tuck,
            thumb_pad=thumb_pad, opp_pads=opp_pads)


class RH56DFQLeft(_RH56DFQ):
    _PREFIX = 'L_'
    _CENTER_TFS = {
        'pinch': ((-0.069, -0.1537, 0.0306),
                  ((0.0000, 0.4778, -0.8785),
                   (0.1629, -0.8668, -0.4714),
                   (-0.9866, -0.1431, -0.0778))),
        'tripod': ((-0.07, -0.1536, 0.0221),
                   ((0.0000, 0.4602, -0.8878),
                    (0.3523, -0.8309, -0.4307),
                    (-0.9359, -0.3128, -0.1621))),
        'power': ((-0.050, -0.129, 0.005),
                  ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0))),
    }

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct('left')


class RH56DFQRight(_RH56DFQ):
    _PREFIX = 'R_'
    _CENTER_TFS = {
        'pinch': ((-0.0691, -0.153, -0.0271),
                  ((0.0000, 0.5495, -0.8355),
                   (-0.0009, -0.8355, -0.5495),
                   (-1.0000, 0.0008, 0.0005))),
        'tripod': ((-0.0705, -0.1535, -0.0183),
                   ((0.0000, 0.4632, -0.8862),
                    (-0.1069, -0.8812, -0.4606),
                    (-0.9943, 0.0947, 0.0495))),
        'power': ((-0.050, -0.128, -0.003),
                  ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0))),
    }

    @classmethod
    def _build_structure(cls):
        return prepare_mechstruct('right')
