import pybullet as p, pybullet_data, numpy as np

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
EEF, FJ = 11, (9, 10)
REST = [0, -0.4, 0, -2.0, 0, 1.6, 0.8]
DOWN = p.getQuaternionFromEuler([np.pi, 0, 0])   # 그리퍼가 아래를 향하는 자세
DESK_Z = 0.80

def body(shape, pos, mass, **kw):
    c = p.createCollisionShape(shape, **kw)
    return p.createMultiBody(mass, c, -1, pos)

def setup():
    p.resetSimulation()
    p.setGravity(0, 0, -9.8)
    p.setPhysicsEngineParameter(numSolverIterations=150)
    p.loadURDF('plane.urdf')
    body(p.GEOM_BOX, [0.45, 0, DESK_Z/2], 0, halfExtents=[0.5, 0.5, DESK_Z/2])  # 책상
    r = p.loadURDF('franka_panda/panda.urdf', [0, 0, DESK_Z], useFixedBase=True)
    for j, v in enumerate(REST): p.resetJointState(r, j, v)
    for f in FJ:
        p.resetJointState(r, f, 0.04)
        p.changeDynamics(r, f, lateralFriction=1.5)
    return r

def ik(r, pos):
    return p.calculateInverseKinematics(r, EEF, pos, DOWN,
                                        maxNumIterations=200, residualThreshold=1e-5)

# ---------- 1. 도달 범위 ----------
def reach(r, pos):
    for j, v in enumerate(REST): p.resetJointState(r, j, v)
    for _ in range(30):
        q = ik(r, pos)
        for j in range(7): p.resetJointState(r, j, q[j])
    ls = p.getLinkState(r, EEF, computeForwardKinematics=True)
    err = np.linalg.norm(np.array(ls[4]) - np.array(pos))
    zax = np.array(p.getMatrixFromQuaternion(ls[5])).reshape(3, 3)[:, 2]
    lim_ok = all(p.getJointInfo(r, j)[8] - 1e-3 <= p.getJointState(r, j)[0]
                 <= p.getJointInfo(r, j)[9] + 1e-3 for j in range(7))
    return err, zax[2], lim_ok

h = p.loadURDF('husky/husky.urdf', [5, 5, 0.2])
for _ in range(240): p.stepSimulation()
top = max(p.getAABB(h, l)[1][2] for l in range(-1, p.getNumJoints(h)))
ext = p.getAABB(h, -1)
print(f"[Husky] 윗면 높이={top:.3f}  몸체 크기 x={ext[1][0]-ext[0][0]:.2f} y={ext[1][1]-ext[0][1]:.2f}")

r = setup()
print("\n[도달 범위] O=닿음(오차<1cm, 아래 방향, 관절 한계 내)")
print("트레이높이  방향 | " + " ".join(f"{d:.2f}" for d in np.arange(0.40, 0.71, 0.05)))
for hz in (round(top + 0.03, 2), 0.60, 0.80):
    for name, ux, uy in (("뒤", -1, 0), ("옆", 0, 1)):
        row = []
        for d in np.arange(0.40, 0.71, 0.05):
            e, z, ok = reach(r, [ux*d, uy*d, hz + 0.02])
            row.append(" O  " if (e < 0.01 and z < -0.95 and ok) else " .  ")
        print(f"  {hz:.2f}     {name}  | " + " ".join(row))

# ---------- 2. 마찰 파지 ----------
def go(r, pos, grip, force, steps=300):
    q = ik(r, pos)
    for _ in range(steps):
        for j in range(7):
            p.setJointMotorControl2(r, j, p.POSITION_CONTROL, q[j], force=200, maxVelocity=1.0)
        for f in FJ:
            p.setJointMotorControl2(r, f, p.POSITION_CONTROL, grip, force=force)
        p.stepSimulation()

def grasp_test(shape, force):
    r = setup()
    z0 = DESK_Z + 0.02
    if shape == "cube":
        o = body(p.GEOM_BOX, [0.5, 0, z0], 0.05, halfExtents=[0.02]*3)
    elif shape == "cyl":
        o = body(p.GEOM_CYLINDER, [0.5, 0, DESK_Z + 0.025], 0.05, radius=0.02, height=0.05)
    else:
        o = body(p.GEOM_SPHERE, [0.5, 0, z0], 0.05, radius=0.02)
    p.changeDynamics(o, -1, lateralFriction=1.0, rollingFriction=0.002, spinningFriction=0.002)
    for _ in range(120): p.stepSimulation()
    c = list(p.getBasePositionAndOrientation(o)[0])
    go(r, [c[0], c[1], c[2] + 0.15], 0.04, 20)
    go(r, c, 0.04, 20)
    go(r, c, 0.0, force, steps=240)                       # 닫기
    fmax = max([cp[9] for cp in p.getContactPoints(r, o)] or [0])
    go(r, [c[0], c[1], c[2] + 0.15], 0.0, force)
    go(r, [c[0] - 0.2, c[1] + 0.2, c[2] + 0.15], 0.0, force)   # 든 채로 이동
    lift = p.getBasePositionAndOrientation(o)[0][2] - c[2]
    return lift, fmax

print("\n[마찰 파지] 들어올린 높이(m) / 닫을 때 최대 접촉력(N)  — 0.15 근처면 성공")
for shape in ("cube", "cyl", "sphere"):
    print(f"  {shape:6s} | " + "  ".join(
        "힘{:>2}: {:+.3f}/{:5.1f}".format(f, *grasp_test(shape, f)) for f in (5, 20, 60)))
