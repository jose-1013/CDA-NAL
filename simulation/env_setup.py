import pybullet as p
import pybullet_data
import numpy as np

FLOOR=[0.85,0.80,0.70,1]; WALL=[0.95,0.95,0.92,1]
WOOD=[0.60,0.40,0.20,1];  DARK=[0.30,0.20,0.10,1]
WHITE=[0.97,0.97,0.97,1]; GRAY=[0.55,0.55,0.55,1]
BLUE=[0.30,0.50,0.85,1];  GREEN=[0.25,0.65,0.25,1]
RED=[0.80,0.20,0.20,1];   YEL=[0.95,0.85,0.10,1]
CREAM=[0.96,0.92,0.80,1]; SIL=[0.75,0.75,0.80,1]
BROWN=[0.45,0.28,0.10,1]

WT=0.1; WH=1.5; WC=WH/2
EEF=11; FJ1=9; FJ2=10
ARM_JOINTS=list(range(7))
REST_POSE=[0,-0.4,0,-2.0,0,1.6,0.8]

def box(half,pos,color=WALL,mass=0):
    col=p.createCollisionShape(p.GEOM_BOX,halfExtents=half)
    vis=p.createVisualShape(p.GEOM_BOX,halfExtents=half,rgbaColor=color)
    return p.createMultiBody(mass,col,vis,pos)

def cyl(r,h,pos,color=GRAY,mass=0):
    col=p.createCollisionShape(p.GEOM_CYLINDER,radius=r,height=h)
    vis=p.createVisualShape(p.GEOM_CYLINDER,radius=r,length=h,rgbaColor=color)
    return p.createMultiBody(mass,col,vis,pos)

def sph(r,pos,color=GRAY,mass=0):
    col=p.createCollisionShape(p.GEOM_SPHERE,radius=r)
    vis=p.createVisualShape(p.GEOM_SPHERE,radius=r,rgbaColor=color)
    return p.createMultiBody(mass,col,vis,pos)

def build_rooms():
    """방 2개 + 복도 환경 생성. 오브젝트 id dict 반환"""
    # 바닥
    box([2.5,3.0,0.05],[-2.5,0,-0.05],color=FLOOR)
    box([1.0,1.0,0.05],[1.0,0,-0.05],color=[0.80,0.78,0.72,1])
    box([2.5,3.0,0.05],[4.5,0,-0.05],color=FLOOR)

    # 외벽 방1
    box([2.5,WT,WC],[-2.5, 3,WC],color=WALL)
    box([2.5,WT,WC],[-2.5,-3,WC],color=WALL)
    box([WT,3.0,WC],[-5.0, 0,WC],color=WALL)
    # 방1↔복도 통로
    box([WT,1.0,WC],[0, 2,WC],color=WALL)
    box([WT,1.0,WC],[0,-2,WC],color=WALL)
    box([WT,1.0,(WH-1.1)/2],[0,0,1.1+(WH-1.1)/4],color=WALL)
    # 복도
    box([1.0,WT,WC],[1.0, 1,WC],color=WALL)
    box([1.0,WT,WC],[1.0,-1,WC],color=WALL)
    # 복도↔방2 통로
    box([WT,1.0,WC],[2, 2,WC],color=WALL)
    box([WT,1.0,WC],[2,-2,WC],color=WALL)
    box([WT,1.0,(WH-1.1)/2],[2,0,1.1+(WH-1.1)/4],color=WALL)
    # 외벽 방2
    box([2.5,WT,WC],[4.5, 3,WC],color=WALL)
    box([2.5,WT,WC],[4.5,-3,WC],color=WALL)
    box([WT,3.0,WC],[7.0, 0,WC],color=WALL)

    # 방1 가구
    box([0.8,0.5,0.04],[-3.5,1.8,0.76],color=WOOD)   # 책상 상판
    for px,py in [[-2.8,1.4],[-4.2,1.4],[-2.8,2.2],[-4.2,2.2]]:
        box([0.04,0.04,0.37],[px,py,0.37],color=DARK) # 다리
    box([0.2,0.2,0.2],[-3.5,1.0,0.2],color=GRAY)      # 의자
    box([0.2,0.04,0.3],[-3.5,1.22,0.4],color=GRAY)
    box([0.9,0.6,0.15],[-3.5,-1.8,0.15],color=WHITE)  # 침대
    box([0.9,0.05,0.3],[-3.5,-2.9,0.3],color=WOOD)
    box([0.85,0.55,0.06],[-3.5,-1.85,0.33],color=CREAM)
    box([0.2,0.15,0.06],[-3.5,-2.6,0.35],color=WHITE)
    box([0.3,0.4,0.6],[-4.7,0.5,0.6],color=WOOD)      # 서랍장
    for zh in [0.3,0.5,0.7]:
        box([0.25,0.03,0.08],[-4.42,0.5,zh],color=SIL)
    box([0.15,0.6,1.0],[-4.85,2.0,1.0],color=WOOD)    # 책장
    for i,c in enumerate([RED,BLUE,GREEN]):
        box([0.12,0.04,0.15],[-4.85,1.7+i*0.2,0.3],color=c)

    # 방2 가구
    box([0.8,0.5,0.04],[5.5,1.8,0.76],color=WOOD)
    for px,py in [[4.8,1.4],[6.2,1.4],[4.8,2.2],[6.2,2.2]]:
        box([0.04,0.04,0.37],[px,py,0.37],color=DARK)
    box([0.2,0.2,0.2],[5.5,1.0,0.2],color=GRAY)
    box([0.2,0.04,0.3],[5.5,1.22,0.4],color=GRAY)
    box([0.9,0.6,0.15],[5.5,-1.8,0.15],color=WHITE)
    box([0.9,0.05,0.3],[5.5,-2.9,0.3],color=WOOD)
    box([0.85,0.55,0.06],[5.5,-1.85,0.33],color=CREAM)
    box([0.3,0.4,0.6],[6.7,0.5,0.6],color=WOOD)
    for zh in [0.3,0.5,0.7]:
        box([0.25,0.03,0.08],[6.42,0.5,zh],color=SIL)
    box([0.15,0.6,1.0],[6.85,2.0,1.0],color=WOOD)
    for i,c in enumerate([RED,BLUE,GREEN]):
        box([0.12,0.04,0.15],[6.85,1.7+i*0.2,0.3],color=c)

    objs = {}

    # ============================================================
    # 방1 책상 위 오브젝트
    # 책상: X -4.2~-2.8, Y 1.4~2.2, 상판Z=0.76+0.04=0.80
    # ============================================================
    DZ1 = 0.82  # 책상 위 오브젝트 Z

    # 큐브 (눈에 잘 보이도록 0.035 크기)
    objs['r1_red']    = box([0.035,0.035,0.035],[-3.0,1.55,DZ1],color=RED,   mass=0.05)
    objs['r1_blue']   = box([0.035,0.035,0.035],[-3.3,1.55,DZ1],color=BLUE,  mass=0.05)
    objs['r1_yellow'] = box([0.035,0.035,0.035],[-3.6,1.55,DZ1],color=YEL,   mass=0.05)
    objs['r1_green']  = box([0.035,0.035,0.035],[-3.0,1.95,DZ1],color=GREEN, mass=0.05)
    objs['r1_white']  = box([0.035,0.035,0.035],[-3.3,1.95,DZ1],color=WHITE, mass=0.05)
    objs['r1_brown']  = box([0.035,0.035,0.035],[-3.6,1.95,DZ1],color=BROWN, mass=0.05)
    # 원기둥
    objs['r1_cyl_r']  = cyl(0.025,0.06,[-3.0,1.75,DZ1],color=RED,   mass=0.03)
    objs['r1_cyl_b']  = cyl(0.025,0.06,[-3.3,1.75,DZ1],color=BLUE,  mass=0.03)
    objs['r1_cyl_y']  = cyl(0.025,0.06,[-3.6,1.75,DZ1],color=YEL,   mass=0.03)
    # 구
    objs['r1_sph_r']  = sph(0.028,[-2.9,1.9,DZ1],color=RED,  mass=0.03)
    objs['r1_sph_b']  = sph(0.028,[-3.9,1.6,DZ1],color=BLUE, mass=0.03)

    # --- 방1 바구니 3개 (책상 오른쪽, Y 1.85~1.95) ---
    BZ1 = 0.80; BH1=0.08; BTH1=0.012; BW1=0.10; BD1=0.08
    for bx1, bc1, bn1 in [
        (-3.9, [0.85,0.1,0.1,1], 'r1_red'),
        (-3.4, [0.1,0.3,0.9,1],  'r1_blue'),
        (-2.9, [0.95,0.85,0.0,1],'r1_yellow'),
    ]:
        by1 = 1.9
        box([BW1,BD1,0.004],[bx1,by1,BZ1],color=bc1,mass=0)
        box([BW1,BTH1,BH1],[bx1,by1-BD1,BZ1+BH1],color=bc1,mass=0)
        box([BW1,BTH1,BH1],[bx1,by1+BD1,BZ1+BH1],color=bc1,mass=0)
        box([BTH1,BD1,BH1],[bx1-BW1,by1,BZ1+BH1],color=bc1,mass=0)
        box([BTH1,BD1,BH1],[bx1+BW1,by1,BZ1+BH1],color=bc1,mass=0)

    # ============================================================
    # 방2 책상
    # 왼쪽(Y 1.4~1.8): 블록들
    # 오른쪽(Y 1.8~2.2): 바구니 3개 (빨강/파랑/노랑)
    # ============================================================
    DZ2 = 0.82

    # --- 블록 (책상 X축 왼쪽, Y 1.45~1.6) ---
    objs['r2_red']    = box([0.035,0.035,0.035],[4.9,1.5,DZ2],color=RED,   mass=0.05)
    objs['r2_blue']   = box([0.035,0.035,0.035],[5.2,1.5,DZ2],color=BLUE,  mass=0.05)
    objs['r2_yellow'] = box([0.035,0.035,0.035],[5.5,1.5,DZ2],color=YEL,   mass=0.05)
    objs['r2_green']  = box([0.035,0.035,0.035],[4.9,1.6,DZ2],color=GREEN, mass=0.05)
    objs['r2_white']  = box([0.035,0.035,0.035],[5.2,1.6,DZ2],color=WHITE, mass=0.05)
    objs['r2_brown']  = box([0.035,0.035,0.035],[5.5,1.6,DZ2],color=BROWN, mass=0.05)
    objs['r2_cyl_r']  = cyl(0.025,0.06,[4.9,1.55,DZ2],color=RED,  mass=0.03)
    objs['r2_cyl_b']  = cyl(0.025,0.06,[5.2,1.55,DZ2],color=BLUE, mass=0.03)
    objs['r2_sph_r']  = sph(0.028,[5.5,1.55,DZ2],color=RED,  mass=0.03)

    # --- 바구니 3개 (책상 Y축 오른쪽, Y 1.85~1.95) ---
    # 바구니 = 바닥판 + 4면 벽
    BZ  = 0.80   # 바구니 바닥 Z (책상 위)
    BH  = 0.08   # 바구니 높이
    BTH = 0.012  # 벽 두께
    BW  = 0.14   # 바구니 반너비
    BD  = 0.10   # 바구니 반깊이

    for bx, bc, bname in [
        (4.95, [0.85,0.1,0.1,1], 'red'),
        (5.55, [0.1,0.3,0.9,1],  'blue'),
        (6.15, [0.95,0.85,0.0,1],'yellow'),
    ]:
        by = 1.88
        # 바닥
        box([BW,BD,0.004],[bx,by,BZ],color=bc,mass=0)
        # 앞벽
        box([BW,BTH,BH],[bx,by-BD,BZ+BH],color=bc,mass=0)
        # 뒷벽
        box([BW,BTH,BH],[bx,by+BD,BZ+BH],color=bc,mass=0)
        # 왼벽
        box([BTH,BD,BH],[bx-BW,by,BZ+BH],color=bc,mass=0)
        # 오른벽
        box([BTH,BD,BH],[bx+BW,by,BZ+BH],color=bc,mass=0)
        objs[f'basket_{bname}'] = bx  # 바구니 X위치 저장

    # 바구니 목표 위치 (블록 넣을 위치)
    objs['zone_pos'] = {
        'red':    [4.95, 1.88, BZ+0.09],
        'blue':   [5.55, 1.88, BZ+0.09],
        'yellow': [6.15, 1.88, BZ+0.09],
    }

    return objs

def load_panda(pos, yaw):
    r = p.loadURDF('franka_panda/panda.urdf',
                   basePosition=pos,
                   baseOrientation=p.getQuaternionFromEuler([0,0,yaw]),
                   useFixedBase=True)
    for j,v in enumerate(REST_POSE):
        p.resetJointState(r,j,v)
    for j in ARM_JOINTS:
        p.setJointMotorControl2(r,j,p.POSITION_CONTROL,
            targetPosition=REST_POSE[j],force=200,maxVelocity=1.5)
    p.resetJointState(r,FJ1,0.04)
    p.resetJointState(r,FJ2,0.04)
    p.setJointMotorControl2(r,FJ1,p.POSITION_CONTROL,targetPosition=0.04,force=30)
    p.setJointMotorControl2(r,FJ2,p.POSITION_CONTROL,targetPosition=0.04,force=30)
    return r

def load_husky(pos):
    r = p.loadURDF('husky/husky.urdf', basePosition=pos)
    for j in range(p.getNumJoints(r)):
        p.setJointMotorControl2(r,j,p.VELOCITY_CONTROL,targetVelocity=0,force=500)
    p.changeDynamics(r,-1,mass=50,lateralFriction=2.0,linearDamping=0.9)
    wheels = []
    for j in range(p.getNumJoints(r)):
        if p.getJointInfo(r,j)[2]==p.JOINT_REVOLUTE:
            wheels.append(j)
    return r, wheels

def build_robots():
    """로봇 3종 생성. dict 반환"""
    robots = {}
    robots['panda1'] = load_panda([-3.5,1.35,0.76], yaw=1.57)  # 방1
    robots['panda2'] = load_panda([5.5,1.35,0.76],  yaw=1.57)  # 방2
    r3, wheels = load_husky([1.0,0,0.1])
    robots['husky']  = r3
    robots['wheels'] = wheels
    return robots
