import pybullet as p
import pybullet_data
import time

p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
p.setPhysicsEngineParameter(fixedTimeStep=1/240, numSolverIterations=100)

# 카메라
p.resetDebugVisualizerCamera(
    cameraDistance=8,
    cameraYaw=45,
    cameraPitch=-35,
    cameraTargetPosition=[0, 0, 0]
)

def create_box(half_extents, position, orientation=[0,0,0,1], color=[0.8,0.8,0.8,1], mass=0):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    return p.createMultiBody(mass, col, vis, position, orientation)

# 바닥
create_box([5, 5, 0.05], [0, 0, -0.05], color=[0.9, 0.85, 0.7, 1])

# 벽
wall_color = [0.85, 0.85, 0.9, 1]
create_box([5, 0.1, 1.5], [0, -5, 1.5],  color=wall_color)  # 앞
create_box([5, 0.1, 1.5], [0,  5, 1.5],  color=wall_color)  # 뒤
create_box([0.1, 5, 1.5], [-5, 0, 1.5],  color=wall_color)  # 왼
create_box([0.1, 5, 1.5], [ 5, 0, 1.5],  color=wall_color)  # 오른

# 테이블
create_box([1.0, 0.6, 0.05], [0, 0, 0.75], color=[0.6, 0.4, 0.2, 1])  # 상판
create_box([0.05, 0.05, 0.35], [ 0.9,  0.5, 0.35], color=[0.5, 0.3, 0.1, 1])  # 다리
create_box([0.05, 0.05, 0.35], [-0.9,  0.5, 0.35], color=[0.5, 0.3, 0.1, 1])
create_box([0.05, 0.05, 0.35], [ 0.9, -0.5, 0.35], color=[0.5, 0.3, 0.1, 1])
create_box([0.05, 0.05, 0.35], [-0.9, -0.5, 0.35], color=[0.5, 0.3, 0.1, 1])

# 소파
create_box([1.2, 0.5, 0.3], [-3, 2, 0.3],  color=[0.3, 0.5, 0.8, 1])  # 앉는부분
create_box([1.2, 0.1, 0.5], [-3, 2.5, 0.5], color=[0.3, 0.5, 0.8, 1])  # 등받이

# 컵 (태스크 오브젝트)
col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.05, height=0.1)
vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.05, length=0.1, rgbaColor=[1, 0.5, 0, 1])
p.createMultiBody(0.1, col, vis, [0.3, 0, 0.85])

# 로봇 배치
# R1: Kuka 로봇팔 (테이블 옆)
r1 = p.loadURDF('kuka_iiwa/model.urdf', [2, 0, 0], useFixedBase=True)
for j in range(p.getNumJoints(r1)):
    p.setJointMotorControl2(r1, j, p.POSITION_CONTROL, targetPosition=0, force=500)

# R2: Husky (방 한쪽)
r2 = p.loadURDF('husky/husky.urdf', [-2, -2, 0.1])
for j in range(p.getNumJoints(r2)):
    p.setJointMotorControl2(r2, j, p.VELOCITY_CONTROL, targetVelocity=0, force=100)

# R3: Laikago (방 다른쪽)
r3 = p.loadURDF('laikago/laikago.urdf', [2, -3, 0.5])
for j in range(p.getNumJoints(r3)):
    p.setJointMotorControl2(r3, j, p.POSITION_CONTROL, targetPosition=0, force=100)

# R4: Franka (반대편)
r4 = p.loadURDF('franka_panda/panda.urdf', [-2, 0, 0], useFixedBase=True)
for j in range(p.getNumJoints(r4)):
    p.setJointMotorControl2(r4, j, p.POSITION_CONTROL, targetPosition=0, force=500)

print('집 환경 로드 완료!')
print('Ctrl+C로 종료')

while True:
    p.stepSimulation()
    time.sleep(1/240)
