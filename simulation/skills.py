import sys, time, math
import numpy as np
import pybullet as p
from sim_env import SimEnv, EEF, FJ, DESK_Z, DESKS, SPOTS, REST

FRAGILE_LIMIT = 15.0
ATTACH = True       # 쥔 뒤 손에 고정할지
SPEEDS = {'slow': (0.3, 0.6), 'fast': (2.0, 8.0)}      # (최고 속도, 가감속)
LANE = {'big': -0.4, 'small': 0.45}
YAW90 = p.getQuaternionFromEuler([0, 0, math.pi / 2])


class Skills:
    def __init__(self, env):
        self.env, self.t = env, 0

    def reset(self, seed=None):
        for a in self.env.arms.values():
            self._release(a)
        for i in range(50):
            self.env.reset(seed if i == 0 or seed is None else seed * 1000 + i)
            if self.env.solvable():
                break
        self.t = 0
        for a in self.env.arms.values():
            a['holding'] = None
        for c in self.env.carriers.values():
            c['at'], c['load'] = None, [None] * len(c['slots'])
            c['mass'] = p.getDynamicsInfo(c['id'], -1)[0]
            p.resetBasePositionAndOrientation(c['id'], [c['home'][0], c['home'][1], 0.005], YAW90)

    # ---------- 공통 ----------
    def step(self, moving=None):
        for n, c in self.env.carriers.items():
            p.applyExternalForce(c['id'], -1, [0, 0, c['mass'] * 9.8], [0, 0, 0], p.LINK_FRAME)
            if n != moving:
                p.resetBaseVelocity(c['id'], [0, 0, 0], [0, 0, 0])
        p.stepSimulation()
        self.t += 1
        for a in self.env.arms.values():
            if a['holding']:
                o = self.env.objects[a['holding']]
                s = {FJ[0]: 0.0, FJ[1]: 0.0}
                for cp in p.getContactPoints(a['id'], o['id']):
                    if cp[3] in s:
                        s[cp[3]] += cp[9]
                f = max(s.values())
                o['max_force'] = max(o.get('max_force', 0.0), f)
                o['over'] = o.get('over', 0) + 1 if f > FRAGILE_LIMIT else 0
                if o['fragile'] and o['over'] >= 10 and not o.get('broken'):
                    o['broken'] = True
                    p.changeVisualShape(o['id'], -1, rgbaColor=[0.3, 0.3, 0.3, 1])
        if self.env.gui:
            time.sleep(1 / 480)

    def _fb(self, skill, t0, ok, fail=None, **kw):
        fb = dict(skill=skill, ok=bool(ok), fail=fail, steps=self.t - t0, **kw)
        if getattr(self, 'verbose', True): print('  ->', fb)
        return fb

    def _pos(self, body):
        return list(p.getBasePositionAndOrientation(body)[0])

    def _ee(self, a):
        return np.array(p.getLinkState(a['id'], EEF)[4])

    def _line(self, a, pos):
        """팔 끝을 직선으로 1cm씩 이동"""
        r, start, pos = a['id'], self._ee(a), np.array(pos, float)
        n = max(1, int(np.linalg.norm(pos - start) / 0.01))
        for i in range(1, n + 1):
            w = start + (pos - start) * i / n
            q = p.calculateInverseKinematics(r, EEF, w.tolist(), a['down'], maxNumIterations=50)
            for j in range(7):
                p.setJointMotorControl2(r, j, p.POSITION_CONTROL, q[j], force=200, maxVelocity=2.0)
            for _ in range(8):
                self.step()
        for _ in range(60):
            self.step()
            if np.linalg.norm(self._ee(a) - pos) < 0.004:
                break

    def _go(self, a, pos, max_steps=600):
        pos, cur = np.array(pos, float), self._ee(a)
        if np.linalg.norm((pos - cur)[:2]) > 0.35:          # 멀리 갈 때는 정면 지점을 거침
            safe = DESK_Z + 0.22
            self._line(a, [cur[0], cur[1], safe])
            self._line(a, [a['xy'][0], a['xy'][1] + 0.40, safe])
            self._line(a, [pos[0], pos[1], safe])
        self._line(a, pos)

    def _home(self, a):
        """기본 자세로 물러나기 (다른 팔의 길을 비움)"""
        for j, v in enumerate(REST):
            p.setJointMotorControl2(a['id'], j, p.POSITION_CONTROL, v, force=200, maxVelocity=1.5)
        for _ in range(200):
            self.step()

    def _attach(self, a, o):
        ls = p.getLinkState(a['id'], EEF)
        op, oo = p.getBasePositionAndOrientation(o['id'])
        ip, io = p.invertTransform(ls[0], ls[1])
        lp, lo = p.multiplyTransforms(ip, io, op, oo)
        a['cid'] = p.createConstraint(a['id'], EEF, o['id'], -1, p.JOINT_FIXED,
                                      [0, 0, 0], lp, [0, 0, 0], lo)
        p.changeConstraint(a['cid'], maxForce=100)

    def _release(self, a):
        if a.get('cid') is not None:
            p.removeConstraint(a['cid'])
        a['cid'] = None

    def _grip(self, a, width, force, steps):
        for f in FJ:
            p.setJointMotorControl2(a['id'], f, p.POSITION_CONTROL, width, force=force, maxVelocity=0.05)
        for _ in range(steps):
            self.step()

    def _near(self, a, pos):
        return math.hypot(pos[0] - a['xy'][0], pos[1] - a['xy'][1]) <= 0.80

    # ---------- 팔 ----------
    def pick(self, arm, obj, force):
        a, o, t0 = self.env.arms[arm], self.env.objects[obj], self.t
        if a['holding']:
            return self._fb('pick', t0, False, 'busy')
        c = self._pos(o['id'])
        if not self._near(a, c) or c[2] < DESK_Z:
            return self._fb('pick', t0, False, 'unreachable')
        force = float(np.clip(force, a['fmin'], a['fmax']))
        up = [c[0], c[1], c[2] + 0.15]
        self._grip(a, 0.04, 20, 40)
        self._go(a, up)
        c = self._pos(o['id'])            # 도착 후 위치 다시 읽기
        up = [c[0], c[1], c[2] + 0.15]
        self._go(a, up)
        self._go(a, [c[0], c[1], c[2] + 0.008])
        o['max_force'], o['over'] = 0.0, 0
        a['holding'] = obj
        self._grip(a, 0.0, force, 220)
        self._line(a, [c[0], c[1], c[2] + 0.05])          # 마찰만으로 들어보기
        if ATTACH and self._pos(o['id'])[2] - c[2] > 0.025:
            self._attach(a, o)
        self._go(a, up)
        lifted = self._pos(o['id'])[2] - c[2]
        ok = lifted > 0.08
        if ok:
            for car in self.env.carriers.values():
                car['load'] = [None if x == obj else x for x in car['load']]
        if not ok:
            self._release(a)
            a['holding'] = None
            self._home(a)
            self._grip(a, 0.04, 20, 60)
        fail = 'force_limit' if o.get('broken') else (None if ok else 'handoff_error')
        return self._fb('pick', t0, ok and not o.get('broken'), fail, force=force,
                        max_force=round(o['max_force'], 1), lifted=round(lifted, 3))

    def _place(self, a, pos):
        name = a['holding']
        up = [pos[0], pos[1], pos[2] + 0.15]
        self._go(a, up)
        self._go(a, pos)
        self._release(a)
        self._grip(a, 0.04, 20, 120)
        a['holding'] = None
        self._go(a, up)
        self._home(a)
        return name, self._pos(self.env.objects[name]['id'])

    def place_tray(self, arm, carrier):
        a, c, t0 = self.env.arms[arm], self.env.carriers[carrier], self.t
        if not a['holding']:
            return self._fb('place_tray', t0, False, 'empty_hand')
        if c['at'] != arm:
            return self._fb('place_tray', t0, False, 'no_carrier')
        b = self._pos(c['id'])
        held = a['holding']
        others = [self._pos(x['id']) for n2, x in self.env.objects.items() if n2 != held]
        free = [j for j, sl in enumerate(c['slots']) if not any(
            abs(q2[1] - (b[1] + sl)) < 0.085 and abs(q2[0] - b[0]) < 0.11 and q2[2] > DESK_Z for q2 in others)]
        if not free:
            return self._fb('place_tray', t0, False, 'tray_full')
        i = free[0]
        tgt = [b[0], b[1] + c['slots'][i], b[2] + DESK_Z + 0.026]
        name, q = self._place(a, tgt)
        ok = abs(q[0] - tgt[0]) < 0.10 and abs(q[1] - tgt[1]) < 0.085 and q[2] > DESK_Z
        if ok:
            c['load'][i] = name
        return self._fb('place_tray', t0, ok, None if ok else 'handoff_error', obj=name, slot=i)

    def place_basket(self, arm, color=None):
        a, t0 = self.env.arms[arm], self.t
        if not a['holding']:
            return self._fb('place_basket', t0, False, 'empty_hand')
        o = self.env.objects[a['holding']]
        color = color or o['color']
        if (color, a['room']) not in self.env.baskets:
            return self._fb('place_basket', t0, False, 'no_basket')
        bx, by = self.env.baskets[(color, a['room'])]
        if not self._near(a, [bx, by]):
            return self._fb('place_basket', t0, False, 'unreachable')
        cells = sorted([(bx + dx, by + dy) for dx in (-0.08, 0.0, 0.08) for dy in (-0.045, 0.045)],
                       key=lambda c: math.hypot(c[0] - a['xy'][0], c[1] - a['xy'][1]))
        held = a['holding']
        others = [self._pos(x['id']) for n2, x in self.env.objects.items() if n2 != held]
        free = [c for c in cells if all(math.hypot(q2[0] - c[0], q2[1] - c[1]) > 0.035 for q2 in others)]
        tx, ty = (free or cells)[0]
        name, q = self._place(a, [tx, ty, DESK_Z + 0.075])
        ok = abs(q[0] - bx) < 0.13 and abs(q[1] - by) < 0.10 and DESK_Z < q[2] < DESK_Z + 0.12
        if ok:
            o['in_basket'] = color
        return self._fb('place_basket', t0, ok, None if ok else 'handoff_error',
                        obj=name, right_color=(color == o['color']))

    def place_desk(self, arm):
        """책상 가운데(공용 구역) 빈 자리에 내려놓기 — 팔끼리 넘겨줄 때"""
        a, t0 = self.env.arms[arm], self.t
        if not a['holding']:
            return self._fb('place_desk', t0, False, 'empty_hand')
        cx, cy = DESKS[a['room']]
        for dx, dy, zone in [(0.0, -0.15, 'M')] + SPOTS:
            tgt = [cx + dx, cy + dy, DESK_Z + 0.026]
            free = all(math.hypot(self._pos(o['id'])[0] - tgt[0], self._pos(o['id'])[1] - tgt[1]) > 0.06
                       for n, o in self.env.objects.items() if n != a['holding'])
            if zone == 'M' and free:
                name, q = self._place(a, tgt)
                ok = math.hypot(q[0] - tgt[0], q[1] - tgt[1]) < 0.06 and q[2] > DESK_Z
                return self._fb('place_desk', t0, ok, None if ok else 'handoff_error', obj=name)
        return self._fb('place_desk', t0, False, 'no_space')

    # ---------- 운반 로봇 ----------
    def drive(self, carrier, dest, speed='slow'):
        """dest: 팔 이름(그 팔 옆으로) 또는 'home'"""
        c, t0 = self.env.carriers[carrier], self.t
        tx, ty = c['home'] if dest == 'home' else self.env.arms[dest]['dock']
        vmax, acc = SPEEDS[speed]
        cur = self._pos(c['id'])
        wps = [(cur[0], LANE[carrier]), (tx, LANE[carrier])] if abs(cur[0] - tx) > 0.05 else []
        wps.append((tx, ty))
        c['at'] = None
        before = {n: np.array(self._pos(self.env.objects[n]['id'])) - np.array(cur)
                  for n in c['load'] if n}
        dt = 1 / 240
        for wx, wy in wps:
            v = 0.0
            for _ in range(20000):
                b = self._pos(c['id'])
                d = np.array([wx - b[0], wy - b[1]])
                dist = float(np.linalg.norm(d))
                if dist < 0.005:
                    break
                v = min(v + acc * dt, vmax, math.sqrt(2 * acc * dist) + 0.02)
                vel = d / dist * v
                p.resetBaseVelocity(c['id'], [vel[0], vel[1], 0], [0, 0, 0])
                self.step(moving=carrier)
        for _ in range(120):
            self.step()
        if dest != 'home':
            c['at'] = dest
        b = np.array(self._pos(c['id']))
        moved, lost = {}, []
        for i, n in enumerate(c['load']):
            if not n:
                continue
            q = np.array(self._pos(self.env.objects[n]['id']))
            moved[n] = round(float(np.linalg.norm((q - b - before[n])[:2])), 3)
            if q[2] < DESK_Z - 0.03:
                lost.append(n)
                c['load'][i] = None
        return self._fb('drive', t0, not lost, 'handoff_error' if lost else None,
                        dest=dest, speed=speed, moved=moved, lost=lost)

    def status(self):
        for n, o in self.env.objects.items():
            q = self._pos(o['id'])
            flags = ''.join(t for t, k in (('H', 'heavy'), ('S', 'slippery'), ('F', 'fragile')) if o[k])
            st = 'broken' if o.get('broken') else ('basket:' + o['in_basket'] if o.get('in_basket') else '')
            print(f"  {n} {o['color']:6s} {o['shape']:6s} {flags:3s} ({q[0]:+.2f},{q[1]:+.2f},{q[2]:.2f}) {st}")
        for n, c in self.env.carriers.items():
            print(f"  {n}: at={c['at']} load={c['load']}")


def manual(sk):
    arms, env = list(sk.env.arms), sk.env
    print("""
[조작] 1~4 팔 선택(precise1 strong1 precise2 strong2) / 5 큰 운반 / 6 작은 운반
 팔:   n 다음 물체   f 힘 바꾸기   p 집기   t 트레이에 놓기   b 바구니에 넣기   m 책상 가운데에 놓기
 운반: z x c v = precise1 strong1 precise2 strong2 옆으로   h 제자리   s 속도 바꾸기
 i 상태 출력""")
    sel, tgt, level, speed, mark = arms[0], 0, 1, 'slow', None
    names = list(env.objects)
    while True:
        sk.step()
        for k, v in p.getKeyboardEvents().items():
            if not v & p.KEY_WAS_TRIGGERED:
                continue
            ch = chr(k) if 32 <= k < 127 else ''
            if ch in '1234':
                sel = arms[int(ch) - 1]
            elif ch in '56':
                sel = 'big' if ch == '5' else 'small'
            elif ch == 'i':
                sk.status()
            elif sel in env.arms:
                a = env.arms[sel]
                force = [a['fmin'], (a['fmin'] + a['fmax']) / 2, a['fmax']][level]
                docked = next((n for n, c in env.carriers.items() if c['at'] == sel), None)
                if ch == 'n':
                    tgt = (tgt + 1) % len(names)
                    if mark is not None:
                        p.removeUserDebugItem(mark)
                    mark = p.addUserDebugText('TARGET', [0, 0, 0.10], [1, 0, 0], 1.5,
                                              parentObjectUniqueId=env.objects[names[tgt]]['id'])
                elif ch == 'f':
                    level = (level + 1) % 3
                elif ch == 'p':
                    sk.pick(sel, names[tgt], force)
                elif ch == 't':
                    sk.place_tray(sel, docked) if docked else print('  이 팔 옆에 운반 로봇이 없음')
                elif ch == 'b':
                    sk.place_basket(sel)
                elif ch == 'm':
                    sk.place_desk(sel)
            else:
                if ch in 'zxcv':
                    sk.drive(sel, arms['zxcv'.index(ch)], speed)
                elif ch == 'h':
                    sk.drive(sel, 'home', speed)
                elif ch == 's':
                    speed = 'fast' if speed == 'slow' else 'slow'
            if ch:
                extra = f"물체={names[tgt]} 힘단계={level}" if sel in env.arms else f"속도={speed}"
                print(f"[선택] {sel}  {extra}")


if __name__ == '__main__':
    sk = Skills(SimEnv('--gui' in sys.argv))
    sk.reset(seed=0)
    if '--gui' in sys.argv:
        manual(sk)
    O = sk.env.objects
    def find(room, zones, **want):
        for n, o in O.items():
            if o['room'] == room and o['zone'] in zones and all(o[a] == b for a, b in want.items()) \
               and not o.get('used'):
                o['used'] = True
                return n
    def deliver(name, src, speed):
        f = (sk.env.arms[src]['fmin'] + sk.env.arms[src]['fmax']) / 2
        sk.drive('big', src, 'slow')
        if sk.pick(src, name, f)['ok'] and sk.place_tray(src, 'big')['ok']:
            if sk.drive('big', 'strong2', speed)['ok'] and sk.pick('strong2', name, 40)['ok']:
                if not sk.place_basket('strong2')['ok']:
                    sk.place_desk('strong2')

    print('== 1. 방1 -> 방2, 천천히 ==')
    n = find('room1', 'MS', fragile=False)
    print('  대상:', n, O[n]['shape'], 'heavy' if O[n]['heavy'] else '', 'slippery' if O[n]['slippery'] else '')
    deliver(n, 'strong1', 'slow')

    print('== 2. 방1 -> 방2, 빠르게 (밀리거나 떨어지는지) ==')
    n = find('room1', 'MS', fragile=False) or find('room1', 'P')
    if n:
        print('  대상:', n, O[n]['shape'], 'heavy' if O[n]['heavy'] else '', 'slippery' if O[n]['slippery'] else '')
        deliver(n, 'strong1' if O[n]['zone'] in 'MS' else 'precise1', 'fast')

    print('== 3. 강한 팔이 약한 물체를 집으면 부서지는지 ==')
    for room in ('room1', 'room2'):
        n = find(room, 'M', fragile=True)
        if n:
            sk.pick('strong' + room[-1], n, 25); break
    else:
        print('  이 배치에는 가운데 구역에 약한 물체가 없음')

    print('== 4. 정밀 팔이 약한 물체를 집으면 안전한지 ==')
    for room in ('room1', 'room2'):
        n = find(room, 'PM', fragile=True)
        if n:
            sk.pick('precise' + room[-1], n, 8); break
    sk.status()
    print('총 스텝:', sk.t)
