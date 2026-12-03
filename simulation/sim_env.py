import sys, random
import numpy as np
import pybullet as p, pybullet_data

EEF, FJ = 11, (9, 10)
REST = [0, -0.4, 0, -2.0, 0, 1.6, 0.8]
DESK_Z = 0.80
RGB = {'red': [0.85, 0.1, 0.1, 1], 'blue': [0.1, 0.3, 0.9, 1], 'yellow': [0.95, 0.85, 0.0, 1]}
ARM_TYPES = {'precise': dict(fmin=2, fmax=8, tint=[0.6, 0.8, 1.0, 1]),
             'strong':  dict(fmin=25, fmax=60, tint=[1.0, 0.65, 0.3, 1])}
DESKS = {'room1': (-2.5, 2.0), 'room2': (4.5, 2.0)}
ARM_DX, ARM_DY, DOCK = 0.45, -0.35, 0.65          # 팔 위치(책상 중심 기준), 도킹 거리
# 물체 자리: (책상 중심 기준 x, y, 구역)  P=정밀 팔만, M=공용, S=강한 팔만
SPOTS = [(-0.60, -0.02, 'P'), (-0.42, -0.02, 'P'), (-0.09, -0.02, 'M'),
         (0.09, -0.02, 'M'), (0.42, -0.02, 'S'), (0.60, -0.02, 'S')]
BASKET_X, BASKET_Y = (-0.45, 0.0, 0.45), 0.22
SLOT3, SLOT1 = (-0.17, 0.0, 0.17), (0.0,)


def box(half, pos, color, mass=0):
    c = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    v = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
    return p.createMultiBody(mass, c, v, pos)


def compound(parts, mass, pos, yaw=0.0):
    """parts: [(half, offset, color)] 를 하나의 몸체로"""
    n = len(parts)
    c = p.createCollisionShapeArray([p.GEOM_BOX] * n, halfExtents=[a for a, _, _ in parts],
                                    collisionFramePositions=[b for _, b, _ in parts])
    v = p.createVisualShapeArray([p.GEOM_BOX] * n, halfExtents=[a for a, _, _ in parts],
                                 rgbaColors=[k for _, _, k in parts],
                                 visualFramePositions=[b for _, b, _ in parts])
    return p.createMultiBody(mass, c, v, pos, p.getQuaternionFromEuler([0, 0, yaw]))


class SimEnv:
    def __init__(self, gui=False):
        p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.resetDebugVisualizerCamera(9, 0, -55, [1.0, 1.0, 0.5])
        self.gui = gui
        p.setGravity(0, 0, -9.8)
        p.setPhysicsEngineParameter(numSolverIterations=150)
        p.loadURDF('plane.urdf')
        self._rooms()
        self.arms, self.carriers = {}, {}
        for room, (cx, cy) in DESKS.items():
            self._desk(cx, cy)
            n = room[-1]
            self._arm(f'precise{n}', 'precise', room, cx - ARM_DX, cy + ARM_DY, -1)
            self._arm(f'strong{n}', 'strong', room, cx + ARM_DX, cy + ARM_DY, +1)
        self._carrier('big', SLOT3, 0.255, 0.45, [0.9, 0.75, 0.1, 1], [1.0, -0.4])
        self._carrier('small', SLOT1, 0.10, 0.22, [0.8, 0.2, 0.2, 1], [1.0, 0.4])
        self.objects, self.baskets, self._tmp, self._txt = {}, {}, [], []

    # ---------- 고정 구조물 ----------
    def _rooms(self):
        W, F = [0.95, 0.95, 0.92, 1], [0.85, 0.80, 0.70, 1]
        t, h = 0.1, 0.75
        for half, pos in [([2.5, 3, .02], [-2.5, 0, -.02]), ([1, 1, .02], [1, 0, -.02]),
                          ([2.5, 3, .02], [4.5, 0, -.02])]:
            box(half, pos, F)
        for half, pos in [([2.5, t, h], [-2.5, 3, h]), ([2.5, t, h], [-2.5, -3, h]),
                          ([t, 3, h], [-5, 0, h]), ([t, 1, h], [0, 2, h]), ([t, 1, h], [0, -2, h]),
                          ([1, t, h], [1, 1, h]), ([1, t, h], [1, -1, h]),
                          ([t, 1, h], [2, 2, h]), ([t, 1, h], [2, -2, h]),
                          ([2.5, t, h], [4.5, 3, h]), ([2.5, t, h], [4.5, -3, h]),
                          ([t, 3, h], [7, 0, h])]:
            box(half, pos, W)
        for cx in (-2.5, 4.5):                                   # 침대
            box([0.9, 0.6, 0.15], [cx, -2.2, 0.15], [0.97, 0.97, 0.97, 1])
            box([0.85, 0.55, 0.05], [cx, -2.2, 0.35], [0.96, 0.92, 0.80, 1])

    def _desk(self, cx, cy):
        box([0.75, 0.5, 0.02], [cx, cy, DESK_Z - 0.02], [0.60, 0.40, 0.20, 1])
        for sx in (-0.68, 0.68):
            for sy in (-0.43, 0.43):
                box([0.03, 0.03, 0.38], [cx + sx, cy + sy, 0.38], [0.30, 0.20, 0.10, 1])

    def _arm(self, name, kind, room, x, y, side):
        yaw = np.pi / 2
        r = p.loadURDF('franka_panda/panda.urdf', [x, y, DESK_Z],
                       p.getQuaternionFromEuler([0, 0, yaw]), useFixedBase=True)
        for l in range(-1, 8):
            p.changeVisualShape(r, l, rgbaColor=ARM_TYPES[kind]['tint'])
        for f in FJ:
            p.changeDynamics(r, f, lateralFriction=1.0)
        down = p.multiplyTransforms([0, 0, 0], p.getQuaternionFromEuler([0, 0, yaw]),
                                    [0, 0, 0], p.getQuaternionFromEuler([np.pi, 0, 0]))[1]
        self.arms[name] = dict(id=r, kind=kind, room=room, xy=(x, y), side=side, down=down,
                               dock=(x + side * DOCK, y + 0.17), **ARM_TYPES[kind])
        self._rest(self.arms[name])

    def _rest(self, a):
        for j, v in enumerate(REST):
            p.resetJointState(a['id'], j, v)
            p.setJointMotorControl2(a['id'], j, p.POSITION_CONTROL, v, force=200)
        for f in FJ:
            p.resetJointState(a['id'], f, 0.04)
            p.setJointMotorControl2(a['id'], f, p.POSITION_CONTROL, 0.04, force=20)

    def _carrier(self, name, slots, tray_len, base_len, color, home):
        g, rim = [0.3, 0.3, 0.3, 1], 0.006
        parts = [([base_len, 0.30 if name == 'big' else 0.18, 0.12], [0, 0, 0.12], color),
                 ([0.05, 0.05, 0.27], [0, 0, 0.51], g),
                 ([tray_len, 0.10, 0.01], [0, 0, DESK_Z - 0.01], g),
                 ([tray_len, 0.005, rim], [0, 0.10, DESK_Z + rim], g),
                 ([tray_len, 0.005, rim], [0, -0.10, DESK_Z + rim], g),
                 ([0.005, 0.10, rim], [tray_len, 0, DESK_Z + rim], g),
                 ([0.005, 0.10, rim], [-tray_len, 0, DESK_Z + rim], g)]
        if name == 'big':
            parts += [([0.004, 0.10, rim], [sx, 0, DESK_Z + rim], g) for sx in (-0.085, 0.085)]
        cid = compound(parts, 30, [home[0], home[1], 0.0])
        p.changeDynamics(cid, -1, lateralFriction=1.0)
        self.carriers[name] = dict(id=cid, slots=slots, home=home)

    # ---------- 에피소드 ----------
    def reset(self, seed=None, n_objects=8):
        rng = random.Random(seed)
        for b in [o['id'] for o in self.objects.values()] + self._tmp:
            p.removeBody(b)
        for t in self._txt:
            p.removeUserDebugItem(t)
        self.objects, self.baskets, self._tmp, self._txt = {}, {}, [], []
        for a in self.arms.values():
            self._rest(a)
        for c in self.carriers.values():
            p.resetBasePositionAndOrientation(c['id'], [c['home'][0], c['home'][1], 0], [0, 0, 0, 1])
            p.resetBaseVelocity(c['id'], [0, 0, 0], [0, 0, 0])
        # 바구니: 색깔마다 room1 / room2 / 양쪽
        slot = {room: rng.sample(range(3), 3) for room in DESKS}
        for i, color in enumerate(RGB):
            where = rng.choice([['room1'], ['room2'], ['room1', 'room2']])
            for room in where:
                cx, cy = DESKS[room]
                pos = [cx + BASKET_X[slot[room][i]], cy + BASKET_Y, DESK_Z]
                k, w, d, hh = RGB[color], 0.13, 0.10, 0.02
                self._tmp.append(compound(
                    [([w, d, 0.003], [0, 0, 0.003], k), ([w, 0.005, hh], [0, d, hh], k),
                     ([w, 0.005, hh], [0, -d, hh], k), ([0.005, d, hh], [w, 0, hh], k),
                     ([0.005, d, hh], [-w, 0, hh], k)], 0, pos))
                self.baskets[(color, room)] = pos[:2]
        # 물체
        specs = []
        for i in range(n_objects):
            heavy = rng.random() < 0.4
            specs.append(dict(color=rng.choice(list(RGB)), shape=rng.choice(['cube', 'cyl']),
                              heavy=heavy, slippery=rng.random() < 0.4,
                              fragile=(not heavy) and rng.random() < 0.3))
        def allowed(s):
            if s['heavy']: return 'MS'     # 강한 팔이 닿아야 함
            if s['fragile']: return 'PM'                     # 정밀 팔이 닿아야 함
            return 'PMS'
        free = [(room, s) for room in DESKS for s in SPOTS]
        rng.shuffle(free)
        for i, s in enumerate(sorted(specs, key=lambda s: len(allowed(s)))):
            pick = next((f for f in free if f[1][2] in allowed(s)), None)
            if pick is None:
                continue
            free.remove(pick)
            room, (dx, dy, zone) = pick
            cx, cy = DESKS[room]
            pos = [cx + dx, cy + dy, DESK_Z + 0.022]
            mass = 0.4 if s['heavy'] else 0.05
            if s['shape'] == 'cube':
                c = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.02] * 3)
                v = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.02] * 3, rgbaColor=RGB[s['color']])
            elif s['shape'] == 'cyl':
                c = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.02, height=0.04)
                v = p.createVisualShape(p.GEOM_CYLINDER, radius=0.02, length=0.04, rgbaColor=RGB[s['color']])
            else:
                c = p.createCollisionShape(p.GEOM_SPHERE, radius=0.02)
                v = p.createVisualShape(p.GEOM_SPHERE, radius=0.02, rgbaColor=RGB[s['color']])
            oid = p.createMultiBody(mass, c, v, pos)
            p.changeDynamics(oid, -1, lateralFriction=0.3 if s['slippery'] else 1.0,
                             rollingFriction=0.002, spinningFriction=0.002)
            name = f'obj{i}'
            self.objects[name] = dict(id=oid, room=room, zone=zone, **s)
            tag = ''.join(t for t, k in (('H', 'heavy'), ('S', 'slippery'), ('F', 'fragile')) if s[k])
            if self.gui and tag:
                self._txt.append(p.addUserDebugText(tag, [0, 0, 0.06], [0, 0, 0], 1.2,
                                                    parentObjectUniqueId=oid))
        for _ in range(240):
            p.stepSimulation()

    def solvable(self):
        """모든 물체에 대해, 다룰 수 있는 팔이 닿는 바구니가 있는지"""
        for o in self.objects.values():
            ok = False
            for (color, room), (bx, by) in self.baskets.items():
                if color != o['color']:
                    continue
                rel = bx - DESKS[room][0]
                side = 'precise' if rel < -0.2 else 'strong' if rel > 0.2 else 'both'
                need = 'strong' if o['heavy'] else 'precise' if o['fragile'] else 'both'
                ok = ok or need == 'both' or side in ('both', need)
            if not ok:
                return False
        return True

    def dock_pose(self, arm_name):
        """운반 로봇이 이 팔 옆에 설 위치와 방향"""
        return self.arms[arm_name]['dock'], np.pi / 2

    def slot_pos(self, arm_name, carrier, i):
        (x, y), _ = self.dock_pose(arm_name)
        return [x, y + self.carriers[carrier]['slots'][i], DESK_Z + 0.03]

    def reach(self, arm_name, pos):
        a = self.arms[arm_name]
        r = a['id']
        for _ in range(30):
            q = p.calculateInverseKinematics(r, EEF, pos, a['down'], maxNumIterations=200)
            for j in range(7):
                p.resetJointState(r, j, q[j])
        ls = p.getLinkState(r, EEF, computeForwardKinematics=True)
        err = np.linalg.norm(np.array(ls[4]) - np.array(pos))
        zax = np.array(p.getMatrixFromQuaternion(ls[5])).reshape(3, 3)[:, 2]
        lim = all(p.getJointInfo(r, j)[8] - 1e-3 <= p.getJointState(r, j)[0]
                  <= p.getJointInfo(r, j)[9] + 1e-3 for j in range(7))
        self._rest(a)
        return bool(err < 0.01 and zax[2] < -0.95 and lim)


if __name__ == '__main__':
    gui = '--gui' in sys.argv
    env = SimEnv(gui)
    env.reset(seed=0)
    print('[물체]')
    for n, o in env.objects.items():
        z = p.getBasePositionAndOrientation(o['id'])[0][2]
        flags = ' '.join(k for k in ('heavy', 'slippery', 'fragile') if o[k]) or '-'
        print(f"  {n} {o['room']} 구역{o['zone']} {o['color']:6s} {o['shape']:6s} {flags:16s} z={z:.3f}")
    print('[바구니]', {f'{c}/{r}': [round(v, 2) for v in xy] for (c, r), xy in env.baskets.items()})
    m = lambda b: 'O' if b else '.'
    print('[도달] 팔 | 물체 자리 6곳 | 바구니 자리 3곳 | 큰 트레이 3칸 | 작은 트레이')
    for name, a in env.arms.items():
        cx, cy = DESKS[a['room']]
        sp = ' '.join(m(env.reach(name, [cx + dx, cy + dy, DESK_Z + 0.02])) for dx, dy, _ in SPOTS)
        bk = ' '.join(m(env.reach(name, [cx + bx, cy + BASKET_Y, DESK_Z + 0.12])) for bx in BASKET_X)
        t3 = ' '.join(m(env.reach(name, env.slot_pos(name, 'big', i))) for i in range(3))
        t1 = m(env.reach(name, env.slot_pos(name, 'small', 0)))
        print(f'  {name:9s} | {sp} | {bk} | {t3} | {t1}')
    if gui:
        import time
        while True:
            p.stepSimulation(); time.sleep(1 / 240)
