import pybullet as p, pybullet_data, numpy as np
p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
EEF, FJ, Z = 11, (9, 10), 0.80
REST = [0, -0.4, 0, -2.0, 0, 1.6, 0.8]
DOWN = p.getQuaternionFromEuler([np.pi, 0, 0])

def go(r, pos, grip, force, steps=300):
    q = p.calculateInverseKinematics(r, EEF, pos, DOWN, maxNumIterations=200)
    for _ in range(steps):
        for j in range(7):
            p.setJointMotorControl2(r, j, p.POSITION_CONTROL, q[j], force=200, maxVelocity=1.0)
        for f in FJ:
            p.setJointMotorControl2(r, f, p.POSITION_CONTROL, grip, force=force)
        p.stepSimulation()

def test(mass, mu, force):
    p.resetSimulation(); p.setGravity(0, 0, -9.8)
    p.setPhysicsEngineParameter(numSolverIterations=150)
    p.loadURDF('plane.urdf')
    c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, Z/2])
    p.createMultiBody(0, c, -1, [0.45, 0, Z/2])
    r = p.loadURDF('franka_panda/panda.urdf', [0, 0, Z], useFixedBase=True)
    for j, v in enumerate(REST): p.resetJointState(r, j, v)
    for f in FJ:
        p.resetJointState(r, f, 0.04); p.changeDynamics(r, f, lateralFriction=1.0)
    c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.02]*3)
    o = p.createMultiBody(mass, c, -1, [0.5, 0, Z + 0.02])
    p.changeDynamics(o, -1, lateralFriction=mu)
    for _ in range(120): p.stepSimulation()
    c = list(p.getBasePositionAndOrientation(o)[0])
    up = [c[0], c[1], c[2] + 0.15]
    go(r, up, 0.04, 20); go(r, c, 0.04, 20); go(r, c, 0.0, force, 240)
    fmax = max([cp[9] for cp in p.getContactPoints(r, o)] or [0])
    go(r, up, 0.0, force); go(r, [c[0]-0.2, c[1]+0.2, up[2]], 0.0, force)
    return p.getBasePositionAndOrientation(o)[0][2] - c[2], fmax

print("들어올린 높이 / 최대 접촉력   (0.15 근처=성공, 0 근처=놓침)")
for mass in (0.05, 0.4):
    for mu in (1.0, 0.3):
        print(f"무게{mass:.2f} 마찰{mu:.1f} | " + "  ".join(
            "힘{:>2}: {:+.3f}/{:5.1f}".format(f, *test(mass, mu, f)) for f in (8, 25, 60)))
