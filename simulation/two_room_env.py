import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pybullet as p
import pybullet_data
import numpy as np
import time

from env_setup import build_rooms, build_robots
from gripper_control import move_to, gripper_open, gripper_close, pick, place

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0,0,-9.8)
p.setPhysicsEngineParameter(fixedTimeStep=1/240,numSolverIterations=150)
p.resetDebugVisualizerCamera(
    cameraDistance=8,cameraYaw=45,
    cameraPitch=-40,cameraTargetPosition=[0,0,0])

# 환경 생성
objs   = build_rooms()
robots = build_robots()

r1 = robots['panda1']  # 방1 Franka
r2 = robots['panda2']  # 방2 Franka
r3 = robots['husky']
wheels = robots['wheels']

# 안정화
for _ in range(200):
    p.stepSimulation()
    time.sleep(1/240)


# ============================================================
# 팔 끝 위치 직접 조작용 상태
# ============================================================
# 현재 EE 목표 위치 (방1/방2 각각)
ee_target = {
    r1: [-3.3, 1.65, 0.90],  # 방1 책상 위 블록 위치
    r2: [ 5.2, 1.65, 0.90],  # 방2 책상 위 블록 위치
}
STEP = 0.03  # 한 번에 이동 거리
gripper_open(r1)
gripper_open(r2)

# ============================================================
# 키 안내
# ============================================================
print("""
=== 두 방 협업 환경 ===
1/2/3    : 로봇 선택 (Franka1 / Franka2 / Husky)

[Franka 선택 시]
 i/k     : EE 앞/뒤 (Y축)
 j/l     : EE 좌/우 (X축)
 u/o     : EE 위/아래 (Z축)
 z       : 그리퍼 닫기
 x       : 그리퍼 열기
 f       : 현재 EE 위치 출력

[Husky 선택 시]
 i/k     : 전진/후진
 j/l     : 좌회전/우회전
 스페이스 : 정지

[미리 정의된 동작]
 p       : 방1 빨간 블록 집기
 m       : 방1 파란 블록 집기
 n       : 방1 책상에 놓기
 b       : 방2 빨간 블록 집기
======================
""")

selected = 0
names = ["Franka1(방1)", "Franka2(방2)", "Husky(복도)"]
HSPEED = 4.0

while True:
    p.stepSimulation()
    keys = p.getKeyboardEvents()

    # 로봇 선택
    for k,i in [(ord('1'),0),(ord('2'),1),(ord('3'),2)]:
        if k in keys and keys[k]&p.KEY_WAS_TRIGGERED:
            selected = i
            print(f"선택: {names[selected]}")

    # ---- Franka 제어 ----
    if selected in [0,1]:
        robot = r1 if selected==0 else r2
        tgt = ee_target[robot]
        moved = False

        if ord('i') in keys and keys[ord('i')]&p.KEY_IS_DOWN:
            tgt[1]+=STEP; moved=True
        if ord('k') in keys and keys[ord('k')]&p.KEY_IS_DOWN:
            tgt[1]-=STEP; moved=True
        if ord('j') in keys and keys[ord('j')]&p.KEY_IS_DOWN:
            tgt[0]-=STEP; moved=True
        if ord('l') in keys and keys[ord('l')]&p.KEY_IS_DOWN:
            tgt[0]+=STEP; moved=True
        if ord('u') in keys and keys[ord('u')]&p.KEY_IS_DOWN:
            tgt[2]+=STEP; moved=True
        if ord('o') in keys and keys[ord('o')]&p.KEY_IS_DOWN:
            tgt[2]-=STEP; moved=True

        if moved:
            # IK 계산 후 조인트 제어
            from gripper_control import ik, ARM_JOINTS
            joints = ik(robot, tgt)
            for j in ARM_JOINTS:
                p.setJointMotorControl2(robot,j,p.POSITION_CONTROL,
                    targetPosition=joints[j],force=250,maxVelocity=2.0)

        if ord('z') in keys and keys[ord('z')]&p.KEY_WAS_TRIGGERED:
            gripper_close(robot)
            print(f"{names[selected]} 그리퍼 닫기")

        if ord('x') in keys and keys[ord('x')]&p.KEY_WAS_TRIGGERED:
            gripper_open(robot)
            print(f"{names[selected]} 그리퍼 열기")

        if ord('f') in keys and keys[ord('f')]&p.KEY_WAS_TRIGGERED:
            ls = p.getLinkState(robot, 11)
            print(f"EE 위치: {[round(x,3) for x in ls[0]]}")

    # ---- Husky 제어 ----
    elif selected == 2:
        lv=rv=0
        if ord('i') in keys and keys[ord('i')]&p.KEY_IS_DOWN: lv=rv=HSPEED
        if ord('k') in keys and keys[ord('k')]&p.KEY_IS_DOWN: lv=rv=-HSPEED
        if ord('j') in keys and keys[ord('j')]&p.KEY_IS_DOWN: lv=-HSPEED/2;rv=HSPEED/2
        if ord('l') in keys and keys[ord('l')]&p.KEY_IS_DOWN: lv=HSPEED/2;rv=-HSPEED/2
        if 32 in keys and keys[32]&p.KEY_IS_DOWN: lv=rv=0

        for idx,wj in enumerate(wheels):
            v = lv if idx%2==0 else rv
            p.setJointMotorControl2(r3,wj,p.VELOCITY_CONTROL,
                targetVelocity=v,force=500)


    # ---- 미리 정의된 동작 ----
    # p: 방1 빨간 블록 집기
    if ord('p') in keys and keys[ord('p')]&p.KEY_WAS_TRIGGERED:
        print("\n[동작] 방1 빨간 블록 집기")
        pick(r1, objs['r1_red'])
        print("완료!")

    # m: 방1 파란 블록 집기
    if ord('m') in keys and keys[ord('m')]&p.KEY_WAS_TRIGGERED:
        print("\n[동작] 방1 파란 블록 집기")
        pick(r1, objs['r1_blue'])
        print("완료!")

    # n: 현재 들고있는 거 책상 위에 놓기 (방1)
    if ord('n') in keys and keys[ord('n')]&p.KEY_WAS_TRIGGERED:
        print("\n[동작] 방1 책상 위에 놓기")
        place(r1, [-3.5, 1.8, 0.85])
        print("완료!")

    # b: 방2 빨간 블록 집기
    if ord('b') in keys and keys[ord('b')]&p.KEY_WAS_TRIGGERED:
        print("\n[동작] 방2 빨간 블록 집기")
        pick(r2, objs['r2_red'])
        print("완료!")


    time.sleep(1/120)
# 이 코드는 위 while True 루프 안에 추가 필요
