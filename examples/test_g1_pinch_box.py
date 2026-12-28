"""Unitree G1 with Inspire RH56DFQ hands: pick and place a small box with a
LEFT-hand pinch. Only the left arm moves (waist and legs stay still); balance is
not considered.

Grasps come from ``antipodal`` on ``hand.as_jaw('pinch')``; the arm plans with
``robot.left_arm.pick_and_place``.

Run:        py -3.12 examples/test_g1_pinch_box.py
Headless:   ONE_HEADLESS=1 py -3.12 examples/test_g1_pinch_box.py
Keys:       G = play/pause   F = step one frame   R = reset
"""
import os

import numpy as np

import one.utils.constant as ouc
import one.utils.math as oum
import one.viewer.world as ovw
import one.scene.scene_object_primitive as ossop
from one.grasp.antipodal import antipodal
from one.robots.humanoids.unitree.g1 import G1RH56DFQ

BOX = (0.03, 0.03, 0.10)
TABLE_TOP = 0.74
PICK = np.array([0.38, 0.20, TABLE_TOP + BOX[2] / 2 + 0.001], np.float32)
PLACE = np.array([0.28, 0.33, TABLE_TOP + BOX[2] / 2 + 0.001], np.float32)


def build_scene():
    robot = G1RH56DFQ(pos=(0.0, 0.0, G1RH56DFQ.STAND_HEIGHT))
    table = ossop.box(xyz_lengths=(0.4, 0.9, 0.04),
                      pos=(0.40, 0.0, TABLE_TOP - 0.02), rgb=(0.6, 0.45, 0.3),
                      collision_type=ouc.CollisionType.AABB)
    part = ossop.box(xyz_lengths=BOX, pos=PICK, rgb=(0.85, 0.7, 0.6),
                     collision_type=ouc.CollisionType.OBB, is_floating=True)
    return robot, table, part


def plan(robot, table, part):
    hand = robot.left_hand
    pick_pose = part.wd_tf
    place_pose = oum.tf_from_pos_rotmat(PLACE, part.rotmat)
    grasps = antipodal(hand.as_jaw('pinch'), part, density=0.012,
                       normal_tol_deg=25, roll_step_deg=30, max_grasps=200,
                       clearance=0.003)
    if not grasps:
        raise RuntimeError('antipodal found no pinch grasps on the box')
    # the arm reaches down to the table: try the grasps that approach from above
    # first (tcp z is the approach direction, the box stands upright)
    grasps.sort(key=lambda g: g.pose[2, 2])
    # the box is grasped, so it is not part of the collision world
    collider = robot.left_arm.build_collider(fixtures=[table])
    motion = robot.left_arm.pick_and_place(
        part, grasps, pick_pose, place_pose, collider=collider,
        lift_height=0.10)
    if motion is None:
        raise RuntimeError('no feasible pinch pick-and-place for the left arm')
    print(f'{len(grasps)} pinch grasps, {len(motion)} waypoints')
    return motion


def check(robot, motion):
    """Only the left arm moves, and it stays within its joint limits."""
    path = np.array(motion.robot_qpos_list)
    moved = np.flatnonzero(np.ptp(path, axis=0) > 1e-6)
    chain = robot.chain('left_arm').active_jnt_ids
    assert set(moved) <= set(chain), f'non-chain joints moved: {moved}'
    lo, hi = robot.chain_joint_limits('left_arm')
    assert np.all(path >= lo - 1e-3) and np.all(path <= hi + 1e-3)
    print('headless OK')


def show(robot, table, part, motion):
    import pyglet.window.key as key

    base = ovw.World(cam_pos=(1.6, 1.2, 1.5), cam_lookat_pos=(0.1, 0.0, 0.8))
    for e in (robot, table, part, ossop.plane()):
        e.attach_to(base.scene)
    state = {'i': 0, 'playing': False}

    def step():
        i = state['i']
        if i >= len(motion):
            state['playing'] = False
            return
        robot.fk(qs=motion.robot_qpos_list[i])
        if motion.ee_qpos_list[i] is not None:
            robot.left_hand.fk(qs=motion.ee_qpos_list[i])
        if motion.obj_pose_list[i] is not None:
            tf = motion.obj_pose_list[i]
            part.pos, part.rotmat = tf[:3, 3], tf[:3, :3]
        base.scene.dirty = True
        state['i'] = i + 1

    def tick(dt):
        pressed = base.input_manager.is_key_pressed_edge
        if pressed(key.R):
            state.update(i=0, playing=False)
            step()
        elif pressed(key.G):
            state['playing'] = not state['playing']
        elif pressed(key.F):
            state['playing'] = False
            step()
        elif state['playing']:
            step()

    step()
    base.schedule_interval(tick, interval=0.03)
    base.run()


def main():
    headless = os.environ.get('ONE_HEADLESS')
    # fixed seed: the time to find a plan varies a lot with the sampled grasps
    np.random.seed(0)
    robot, table, part = build_scene()
    motion = plan(robot, table, part)
    if headless:
        check(robot, motion)
    else:
        show(robot, table, part, motion)


if __name__ == '__main__':
    main()
