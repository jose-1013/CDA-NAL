import pybullet as p
import numpy as np
import time
from env_setup import EEF, FJ1, FJ2, ARM_JOINTS, REST_POSE

LOWER = [-2.9,-1.76,-2.9,-3.07,-2.9,-0.01,-2.9]
UPPER = [ 2.9, 1.76, 2.9,-0.07, 2.9, 3.75, 2.9]
RANGES= [ 5.8, 3.5,  5.8, 3.0,  5.8, 3.76, 5.8]

def ik(robot_id, target_pos, target_orn=None):
    if target_orn is None:
        target_orn = p.getQuaternionFromEuler([0, np.pi/2, 0])
    return p.calculateInverseKinematics(
        robot_id, EEF,
        target_pos, target_orn,
        lowerLimits=LOWER, upperLimits=UPPER,
        jointRanges=RANGES, restPoses=REST_POSE,
        maxNumIterations=200, residualThreshold=1e-5)

def move_to(robot_id, target_pos, target_orn=None, steps=150, dt=1/240):
    joints = ik(robot_id, target_pos, target_orn)
    for _ in range(steps):
        for j in ARM_JOINTS:
            p.setJointMotorControl2(robot_id,j,p.POSITION_CONTROL,
                targetPosition=joints[j],force=250,maxVelocity=1.5)
        p.stepSimulation()
        time.sleep(dt)

def gripper_set(robot_id, width, force=40, steps=60):
    w = max(0.0, min(0.04, width))
    p.setJointMotorControl2(robot_id,FJ1,p.POSITION_CONTROL,
        targetPosition=w,force=force,maxVelocity=0.1)
    p.setJointMotorControl2(robot_id,FJ2,p.POSITION_CONTROL,
        targetPosition=w,force=force,maxVelocity=0.1)
    for _ in range(steps):
        p.stepSimulation()
        time.sleep(1/240)

def gripper_open(robot_id):
    # constraint 걸려있으면 먼저 해제
    if robot_id in _held:
        cid, obj_id = _held.pop(robot_id)
        p.removeConstraint(cid)
        p.resetBaseVelocity(obj_id, [0,0,0], [0,0,0])
        p.changeDynamics(obj_id, -1, mass=0.05)
        print("  물체 해제 완료 (그리퍼 열기)")
    gripper_set(robot_id, 0.04, force=20)

def gripper_close(robot_id):
    gripper_set(robot_id, 0.002, force=60)

# 현재 잡고 있는 물체 constraint 저장
_held = {}  # robot_id -> constraint_id

def pick(robot_id, obj_id, lift_z=0.15):
    obj_pos,_ = p.getBasePositionAndOrientation(obj_id)
    obj_pos = list(obj_pos)
    above = [obj_pos[0], obj_pos[1], obj_pos[2]+lift_z]
    grasp = [obj_pos[0], obj_pos[1], obj_pos[2]+0.005]

    gripper_open(robot_id)
    move_to(robot_id, above)
    move_to(robot_id, grasp, steps=120)
    gripper_close(robot_id)

    # 물체를 EEF에 고정
    eef_state = p.getLinkState(robot_id, EEF)
    eef_pos = eef_state[0]
    eef_orn = eef_state[1]
    obj_pos2,obj_orn2 = p.getBasePositionAndOrientation(obj_id)

    # 월드 → EEF 로컬 좌표 변환
    inv_pos, inv_orn = p.invertTransform(eef_pos, eef_orn)
    local_pos,_ = p.multiplyTransforms(inv_pos, inv_orn, obj_pos2, obj_orn2)

    cid = p.createConstraint(
        robot_id, EEF,
        obj_id, -1,
        p.JOINT_FIXED,
        [0,0,0],
        local_pos,
        [0,0,0]
    )
    p.changeConstraint(cid, maxForce=200)
    _held[robot_id] = (cid, obj_id)
    print(f"  물체 고정 완료 (constraint {cid})")

    move_to(robot_id, above)

def place(robot_id, place_pos, lift_z=0.15):
    above = [place_pos[0], place_pos[1], place_pos[2]+lift_z]
    down  = [place_pos[0], place_pos[1], place_pos[2]+0.02]

    move_to(robot_id, above)
    move_to(robot_id, down, steps=120)

    # constraint 해제 후 그리퍼 열기
    if robot_id in _held:
        cid, obj_id = _held.pop(robot_id)
        p.removeConstraint(cid)
        # 물체 속도 초기화 (안 떨어지는 문제 방지)
        p.resetBaseVelocity(obj_id, [0,0,0], [0,0,0])
        # 물체 동역학 복원
        p.changeDynamics(obj_id, -1, mass=0.05)
        print(f"  물체 해제 완료")

    gripper_open(robot_id)
    # 그리퍼 열린 후 충분히 대기
    for _ in range(60):
        p.stepSimulation()
        import time; time.sleep(1/240)
    move_to(robot_id, above)
