import pybullet as p
import pybullet_data
import time

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -20)
p.setPhysicsEngineParameter(fixedTimeStep=1/240, numSolverIterations=100)
p.resetDebugVisualizerCamera(
    cameraDistance=14, cameraYaw=45,
    cameraPitch=-50, cameraTargetPosition=[0, 0, 0])

WT=0.1; WH=1.5; WC=WH/2
WIN_BOT=0.5; WIN_TOP=1.2; WIN_H=WIN_TOP-WIN_BOT
BOT_H=WIN_BOT/2; TOP_H=(WH-WIN_TOP)/2; TOP_Z=WIN_TOP+TOP_H

FLOOR=[0.85,0.80,0.70,1]; WALL=[0.95,0.95,0.92,1]
WOOD=[0.60,0.40,0.20,1]; DARK=[0.30,0.20,0.10,1]
WHITE=[0.97,0.97,0.97,1]; GRAY=[0.55,0.55,0.55,1]
BLUE=[0.30,0.50,0.85,1]; GREEN=[0.25,0.65,0.25,1]
RED=[0.80,0.20,0.20,1]; YELLOW=[0.95,0.85,0.10,1]
CREAM=[0.96,0.92,0.80,1]; SILVER=[0.75,0.75,0.80,1]
BROWN=[0.45,0.28,0.10,1]; SOFA=[0.35,0.50,0.75,1]
WIN_C=[0.60,0.80,1.00,0.35]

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
def wx(x,yc,yh): box([WT,yh,WC],[x,yc,WC])
def wy(y,xc,xh): box([xh,WT,WC],[xc,y,WC])
def winx(x,yc,yh):
    box([WT,yh,BOT_H],[x,yc,BOT_H])
    box([WT,yh,TOP_H],[x,yc,TOP_Z])
    box([WT*0.3,yh,WIN_H/2],[x,yc,WIN_BOT+WIN_H/2],color=WIN_C)
def winy(y,xc,xh):
    box([xh,WT,BOT_H],[xc,y,BOT_H])
    box([xh,WT,TOP_H],[xc,y,TOP_Z])
    box([xh,WT*0.3,WIN_H/2],[xc,y,WIN_BOT+WIN_H/2],color=WIN_C)
def psgx(x,yc,yh): box([WT,yh,(WH-1.1)/2],[x,yc,1.1+(WH-1.1)/4])
def psgy(y,xc,xh): box([xh,WT,(WH-1.1)/2],[xc,y,1.1+(WH-1.1)/4])

# 바닥
box([4.0,3.0,0.05],[-2.0,3.0,-0.05],color=FLOOR)
box([1.0,1.0,0.05],[3.0,5.0,-0.05],color=[0.80,0.75,0.65,1])
box([1.0,1.0,0.05],[3.0,3.0,-0.05],color=[0.88,0.88,0.90,1])
box([1.0,1.0,0.05],[3.0,1.0,-0.05],color=[0.83,0.78,0.68,1])
box([2.0,2.0,0.05],[-4.0,-2.0,-0.05],color=[0.88,0.84,0.74,1])
box([3.0,2.0,0.05],[1.0,-2.0,-0.05],color=[0.83,0.78,0.68,1])

# 북벽
wy(6,-5.75,0.25); winy(6,-4.0,1.5); wy(6,-3.0,0.5)
winy(6,0.0,1.5); wy(6,1.75,0.25)
wy(6,2.3,0.3); psgy(6,3.0,0.45); wy(6,3.7,0.3)

# 서벽
wx(-6,3.0,3.0); wx(-6,-0.25,0.25)
winx(-6,-1.0,0.5); wx(-6,-2.75,1.25)

# 남벽
wy(-4,-4.0,2.0); wy(-4,-1.0,1.0)
winy(-4,1.25,1.25); wy(-4,3.25,0.75)

# 동벽
wx(4,5.0,1.0); wx(4,3.0,1.0)
wx(4,0.25,0.25); winx(4,1.0,0.5); wx(4,1.75,0.25)
wx(4,-2.0,2.0)

# 내벽 X=2 거실↔현관/화장실/방1
wx(2,5.55,0.45); psgx(2,4.55,0.45)
wx(2,3.55,0.45); psgx(2,2.55,0.45)
wx(2,1.55,0.45); psgx(2,0.55,0.45)
wx(2,0.05,0.05)

# 현관/화장실, 화장실/방1
wy(4,3.0,1.0); wy(2,3.0,1.0)

# 거실↔주방 Y=0
wy(0,-4.5,1.5); psgy(0,-2.5,0.5)

# 거실↔방2 Y=0
wy(0,-1.25,0.75); psgy(0,0.0,0.5); wy(0,1.25,0.75)

# 주방↔방2 X=-2 완전 솔리드
wx(-2,-2.0,2.0)

# 방1↔방2 X=2 Y=-4~0 완전 솔리드
wx(2,-2.0,2.0)

# 거실 가구
box([1.4,0.5,0.3],[-4.0,4.5,0.3],color=SOFA)
box([1.4,0.1,0.5],[-4.0,5.0,0.5],color=SOFA)
box([0.15,0.5,0.4],[-2.5,4.5,0.4],color=SOFA)
box([0.15,0.5,0.4],[-5.5,4.5,0.4],color=SOFA)
box([0.2,0.15,0.12],[-3.5,4.6,0.65],color=CREAM)
box([0.2,0.15,0.12],[-4.5,4.6,0.65],color=YELLOW)
box([0.4,0.4,0.25],[-1.5,4.5,0.25],color=SOFA)
box([0.4,0.1,0.4],[-1.5,4.9,0.40],color=SOFA)
box([0.8,0.5,0.04],[-4.0,3.5,0.42],color=WOOD)
for px,py in [[-3.3,3.1],[-4.7,3.1],[-3.3,3.9],[-4.7,3.9]]:
    box([0.04,0.04,0.2],[px,py,0.2],color=DARK)
cyl(0.04,0.09,[-3.8,3.5,0.52],color=WHITE)
cyl(0.04,0.09,[-4.2,3.5,0.52],color=CREAM)
box([1.2,0.3,0.3],[-4.0,1.5,0.3],color=DARK)
box([1.0,0.05,0.6],[-4.0,1.2,0.9],color=[0.08,0.08,0.08,1])
box([0.2,0.7,1.2],[-5.8,2.5,1.2],color=WOOD)
for i,c in enumerate([RED,BLUE,GREEN,YELLOW,CREAM]):
    box([0.15,0.04,0.18],[-5.8,2.1+i*0.17,0.4],color=c)
cyl(0.1,0.18,[-5.5,5.5,0.09],color=BROWN)
sph(0.14,[-5.5,5.5,0.32],color=GREEN)
cyl(0.08,0.14,[-0.5,2.0,0.07],color=BROWN)
sph(0.11,[-0.5,2.0,0.26],color=GREEN)
box([2.0,1.5,0.01],[-4.0,3.5,0.01],color=[0.7,0.5,0.4,1])
box([0.3,0.3,0.4],[-1.0,4.5,0.4],color=WOOD)

# 현관
box([0.3,0.6,0.6],[3.6,5.5,0.6],color=WOOD)
box([0.03,0.35,0.5],[3.95,5.0,0.9],color=SILVER)
cyl(0.06,0.4,[3.6,4.2,0.2],color=SILVER)

# 화장실
box([0.2,0.3,0.2],[3.5,3.5,0.2],color=WHITE)
box([0.2,0.25,0.04],[3.5,3.25,0.42],color=WHITE)
box([0.3,0.25,0.04],[2.5,3.5,0.82],color=WHITE)
cyl(0.025,0.4,[2.5,3.5,0.42],color=SILVER)
box([0.6,0.3,0.14],[3.3,2.5,0.14],color=WHITE)
box([0.35,0.2,0.01],[2.5,3.0,0.01],color=CREAM)
cyl(0.035,0.1,[3.0,2.2,0.1],color=BLUE)
cyl(0.035,0.1,[3.1,2.2,0.1],color=GREEN)

# 방1 (작은방)
box([0.45,0.5,0.15],[3.0,1.0,0.15],color=WHITE)
box([0.45,0.05,0.25],[3.0,1.5,0.25],color=WOOD)
box([0.4,0.45,0.05],[3.0,0.95,0.32],color=BLUE)
box([0.15,0.12,0.05],[3.0,1.4,0.34],color=WHITE)
box([0.2,0.2,0.28],[2.3,1.4,0.28],color=WOOD)
box([0.6,0.3,0.03],[3.5,0.4,0.73],color=WOOD)
for px,py in [[3.2,0.2],[3.8,0.2],[3.2,0.6],[3.8,0.6]]:
    box([0.03,0.03,0.35],[px,py,0.35],color=DARK)
box([0.18,0.18,0.17],[3.5,0.2,0.17],color=GRAY)
box([0.26,0.18,0.013],[3.5,0.4,0.76],color=SILVER)

# 방2 (큰방)
box([1.2,1.0,0.2],[1.0,-2.5,0.2],color=WHITE)
box([1.2,0.08,0.5],[1.0,-3.95,0.5],color=WOOD)
box([1.1,0.9,0.08],[1.0,-2.6,0.43],color=CREAM)
box([0.28,0.18,0.08],[0.6,-3.6,0.45],color=WHITE)
box([0.28,0.18,0.08],[1.4,-3.6,0.45],color=WHITE)
box([0.25,0.25,0.33],[-0.3,-3.5,0.33],color=WOOD)
box([0.25,0.25,0.33],[2.3,-3.5,0.33],color=WOOD)
cyl(0.025,0.15,[-0.3,-3.5,0.56],color=YELLOW)
sph(0.055,[-0.3,-3.5,0.72],color=YELLOW)
box([0.65,0.33,1.0],[3.3,-1.5,1.0],color=WOOD)
box([0.5,0.26,0.36],[-1.4,-1.0,0.36],color=CREAM)
box([0.48,0.02,0.42],[-1.4,-0.75,0.78],color=[0.8,0.9,1.0,0.6])
box([0.6,0.04,1.0],[-0.3,-3.95,1.0],color=CREAM)
box([0.6,0.04,1.0],[2.0,-3.95,1.0],color=CREAM)

# 주방
box([0.8,0.5,0.45],[-4.0,-2.0,0.45],color=WHITE)
box([0.82,0.52,0.03],[-4.0,-2.0,0.92],color=GRAY)
box([0.14,0.09,0.015],[-3.8,-2.0,0.95],color=WHITE)
cyl(0.035,0.085,[-4.1,-1.8,0.97],color=WHITE)
sph(0.035,[-3.8,-2.2,0.97],color=RED,mass=0.05)
box([1.8,0.33,0.44],[-4.2,-3.72,0.44],color=WHITE)
box([1.82,0.35,0.025],[-4.2,-3.72,0.90],color=GRAY)
box([0.18,0.14,0.22],[-3.5,-3.55,1.02],color=SILVER)
box([0.13,0.11,0.18],[-4.0,-3.55,1.0],color=SILVER)
cyl(0.07,0.19,[-4.6,-3.55,0.99],color=SILVER)
box([0.5,0.33,0.44],[-5.7,-1.5,0.44],color=WHITE)
box([0.22,0.26,0.04],[-5.7,-1.5,0.52],color=[0.5,0.7,0.9,0.7])
cyl(0.01,0.09,[-5.7,-1.3,0.56],color=SILVER)
box([0.35,0.38,1.0],[-5.65,-3.0,1.0],color=WHITE)
box([0.8,0.5,0.035],[-4.0,-0.65,0.77],color=WOOD)
for px,py in [[-3.3,-0.25],[-4.7,-0.25],[-3.3,-1.05],[-4.7,-1.05]]:
    box([0.04,0.04,0.37],[px,py,0.37],color=DARK)
box([0.18,0.18,0.19],[-3.0,-0.65,0.19],color=WOOD)
box([0.18,0.04,0.26],[-3.0,-0.47,0.42],color=WOOD)
box([0.18,0.18,0.19],[-5.0,-0.65,0.19],color=WOOD)
box([0.18,0.04,0.26],[-5.0,-0.47,0.42],color=WOOD)
box([0.12,0.08,0.012],[-4.0,-0.65,0.79],color=WHITE)
cyl(0.035,0.08,[-3.7,-0.55,0.83],color=WHITE)
sph(0.032,[-4.3,-0.65,0.82],color=RED,mass=0.05)
box([1.1,0.11,0.025],[-5.35,-0.6,1.3],color=WOOD)
box([1.1,0.11,0.025],[-5.35,-0.6,1.6],color=WOOD)
for i,c in enumerate([RED,GREEN,YELLOW]):
    cyl(0.036,0.1,[-4.9+i*0.15,-0.52,1.42],color=c)
cyl(0.1,0.22,[-5.4,-0.3,0.11],color=GRAY)

# 로봇 3종
# R1: Kuka 로봇팔 → 주방 아일랜드 옆
r1=p.loadURDF('kuka_iiwa/model.urdf',[-3.0,-2.0,0],useFixedBase=True)
for j in range(p.getNumJoints(r1)):
    p.setJointMotorControl2(r1,j,p.POSITION_CONTROL,targetPosition=0,force=500)

# R2: Husky 모바일 → 거실
r2=p.loadURDF('husky/husky.urdf',[-2.0,2.5,0.1])
for j in range(p.getNumJoints(r2)):
    p.setJointMotorControl2(r2,j,p.VELOCITY_CONTROL,targetVelocity=0,force=500)
# 벽 통과 방지: 질량/마찰 설정
p.changeDynamics(r2,-1,mass=50,lateralFriction=1.0,linearDamping=0.5)

# R3: Franka 로봇팔 → 방1 책상 위
r3=p.loadURDF('franka_panda/panda.urdf',[3.3,0.4,0.73],useFixedBase=True)
for j in range(p.getNumJoints(r3)):
    p.setJointMotorControl2(r3,j,p.POSITION_CONTROL,targetPosition=0,force=500)

# 키보드 제어
robots=[r1,r2,r3]
names=["R1 Kuka(주방)","R2 Husky(거실)","R3 Franka(방1)"]
selected=0
SPEED=0.05

print("\n=== 로봇 제어 ===")
print("123: 로봇 선택")
print("IJKL: 이동  UO: 회전")
print("현재:", names[selected])
print("================\n")

while True:
    p.stepSimulation()
    keys=p.getKeyboardEvents()

    for k,i in [(ord('1'),0),(ord('2'),1),(ord('3'),2)]:
        if k in keys and keys[k]&p.KEY_WAS_TRIGGERED:
            selected=i
            print("선택:",names[selected])

    robot=robots[selected]
    pos,orn=p.getBasePositionAndOrientation(robot)
    dx,dy=0,0
    if ord('i') in keys and keys[ord('i')]&p.KEY_IS_DOWN: dy=SPEED
    if ord('k') in keys and keys[ord('k')]&p.KEY_IS_DOWN: dy=-SPEED
    if ord('j') in keys and keys[ord('j')]&p.KEY_IS_DOWN: dx=-SPEED
    if ord('l') in keys and keys[ord('l')]&p.KEY_IS_DOWN: dx=SPEED
    if dx!=0 or dy!=0:
        p.resetBasePositionAndOrientation(
            robot,[pos[0]+dx,pos[1]+dy,pos[2]],orn)
    if ord('u') in keys and keys[ord('u')]&p.KEY_IS_DOWN:
        e=p.getEulerFromQuaternion(orn)
        p.resetBasePositionAndOrientation(
            robot,pos,p.getQuaternionFromEuler([e[0],e[1],e[2]+0.03]))
    if ord('o') in keys and keys[ord('o')]&p.KEY_IS_DOWN:
        e=p.getEulerFromQuaternion(orn)
        p.resetBasePositionAndOrientation(
            robot,pos,p.getQuaternionFromEuler([e[0],e[1],e[2]-0.03]))
    time.sleep(1/60)
