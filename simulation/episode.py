import math
from sim_env import SimEnv, DESK_Z
from skills import Skills, SPEEDS

PLAN_ERRORS = {'unreachable', 'no_carrier', 'no_basket', 'tray_full', 'empty_hand', 'no_space', 'busy'}
ATTRS = ('heavy', 'slippery', 'fragile')


class Episode:
    """한 에피소드: 관측 -> 계획 실행 -> 피드백 -> 점수"""

    def __init__(self, sk, seed, step_limit=150000):
        self.sk, self.env, self.limit = sk, sk.env, step_limit
        sk.reset(seed)
        self.log, self.reneg, self.rounds, self.handoff = [], 0, 0, 0

    # ---------- 상태 ----------
    def state_of(self, name):
        o = self.env.objects[name]
        if o.get('broken'): return 'broken'
        if o.get('in_basket'): return 'done' if o['in_basket'] == o['color'] else 'wrong'
        if self.sk._pos(o['id'])[2] < 0.5: return 'lost'
        return 'pending'

    def pending(self):
        return [n for n in self.env.objects if self.state_of(n) == 'pending']

    def finished(self):
        return not self.pending() or self.sk.t >= self.limit

    def _desc(self, n):
        o = self.env.objects[n]
        return f"{n}: {o['color']} {o['shape']} [{', '.join(k for k in ATTRS if o[k]) or 'normal'}]"

    # ---------- 관측 (로봇마다 자기 것만) ----------
    def observe(self, robot):
        sk, env = self.sk, self.env
        if robot in env.carriers:
            c = env.carriers[robot]
            lines = [f"You are {robot}, a mobile carrier with a tray of {len(c['slots'])} slot(s).",
                     f"Speeds: slow or fast.",
                     f"Location: {'next to ' + c['at'] if c['at'] else 'not docked'}.",
                     "On your tray: " + ('; '.join(self._desc(n) for n in c['load'] if n) or 'nothing') + "."]
            return '\n'.join(lines)
        a = env.arms[robot]
        lines = [f"You are {robot}, a {a['kind']} arm fixed on the desk in {a['room']}.",
                 f"Grip force range: {a['fmin']}-{a['fmax']} N."]
        seen = []
        for n in self.pending():
            q = sk._pos(env.objects[n]['id'])
            if sk._near(a, q) and q[2] > DESK_Z - 0.03:
                on = next((cn for cn, c in env.carriers.items() if n in c['load']), None)
                seen.append(f"- {self._desc(n)} {'on tray of ' + on if on else 'on desk'}")
        lines.append("Objects you can reach:" if seen else "Objects you can reach: none.")
        lines += seen
        can, cannot = [], []
        for (color, room), xy in env.baskets.items():
            if room == a['room']:
                (can if sk._near(a, xy) else cannot).append(color)
        lines.append(f"Baskets you can reach: {', '.join(can) or 'none'}.")
        lines.append(f"Baskets in your room you cannot reach: {', '.join(cannot) or 'none'}.")
        docked = [f"{cn} ({c['load'].count(None)} free slot(s))" for cn, c in env.carriers.items() if c['at'] == robot]
        lines.append(f"Carriers next to you: {', '.join(docked) or 'none'}.")
        return '\n'.join(lines)

    # ---------- 실행 ----------
    def _drop(self, a):
        sk = self.sk
        sk._release(a); sk._grip(a, 0.04, 20, 60); a['holding'] = None; sk._home(a)

    def _run(self, agent, ex):
        sk, env, do = self.sk, self.env, ex.get('do')
        bad = lambda why: dict(ok=False, fail='plan_error', why=why)
        if agent in env.carriers:
            if do != 'go': return bad('carrier can only go')
            if ex.get('dest') != 'home' and ex.get('dest') not in env.arms: return bad('unknown dest')
            return sk.drive(agent, ex['dest'], ex.get('speed') if ex.get('speed') in SPEEDS else 'slow')
        if agent not in env.arms: return bad('unknown agent')
        a, item = env.arms[agent], ex.get('item')
        if item not in env.objects or self.state_of(item) != 'pending': return bad('item not available')
        o = env.objects[item]
        if do == 'sort':
            key = (o['color'], a['room'])
            if key not in env.baskets or not sk._near(a, env.baskets[key]): return bad('basket not reachable')
        elif do == 'load':
            c = env.carriers.get(ex.get('carrier'))
            if c is None or c['at'] != agent: return bad('carrier not docked here')
        elif do != 'handover':
            return bad('unknown action')
        r = sk.pick(agent, item, ex.get('force', a['fmax']))
        if not r['ok']:
            if a['holding']: self._drop(a)
            return r
        r2 = {'sort': lambda: sk.place_basket(agent), 'load': lambda: sk.place_tray(agent, ex['carrier']),
              'handover': lambda: sk.place_desk(agent)}[do]()
        if a['holding']: self._drop(a)
        r2['max_force'] = r.get('max_force')
        return r2

    def execute(self, plan):
        """plan: [{'id','agent','exec':{...}}]. 첫 실패에서 멈춤. 실행한 step들의 피드백 반환"""
        out = []
        for step in plan:
            if self.sk.t >= self.limit:
                out.append(dict(id=step.get('id'), agent=step['agent'], ok=False, fail='deadline')); break
            t0 = self.sk.t
            r = dict(self._run(step['agent'], step['exec']))
            if r.get('fail') in PLAN_ERRORS: r['why'], r['fail'] = r['fail'], 'plan_error'
            if r.get('fail') == 'handoff_error': self.handoff += 1
            fb = dict(id=step.get('id'), agent=step['agent'], exec=step['exec'], ok=r['ok'], fail=r.get('fail'),
                      steps=self.sk.t - t0, **{k: r[k] for k in ('why', 'max_force', 'moved', 'lost') if r.get(k)})
            out.append(fb); self.log.append(fb)
            if not fb['ok']: break
        return out

    def score(self):
        n = len(self.env.objects)
        st = [self.state_of(x) for x in self.env.objects]
        return dict(correct=st.count('done'), broken=st.count('broken'), lost=st.count('lost'),
                    handoff=self.handoff, reneg=self.reneg, steps=self.sk.t,
                    score=round(st.count('done') / n - 0.3 * st.count('broken') / n - 0.3 * self.handoff / n
                                - 0.2 * self.reneg / max(1, self.rounds) - 0.2 * min(1, self.sk.t / self.limit), 3))


# ---------- 검증: 손으로 만든 계획 ----------
def oracle_plan(ep, carrier='big', batch=1, speed='slow'):
    sk, env = ep.sk, ep.env
    arms_in = lambda room: [f'precise{room[-1]}', f'strong{room[-1]}']
    can = lambda arm, o: (not o['fragile']) if arm[0] == 's' else not o['heavy']
    force = lambda arm: 8 if arm[0] == 'p' else 40
    near_b = lambda arm, o, room: (o['color'], room) in env.baskets and sk._near(env.arms[arm], env.baskets[(o['color'], room)])
    def route(room, pickers, o):
        for a in pickers:
            if can(a, o) and near_b(a, o, room): return a, a
        for a in pickers:
            for b in arms_in(room):
                if b != a and can(a, o) and can(b, o) and near_b(b, o, room): return a, b
    def local(r, n):
        a, b = r
        if a == b: return [dict(agent=a, exec=dict(do='sort', item=n, force=force(a)))]
        return [dict(agent=a, exec=dict(do='handover', item=n, force=force(a))),
                dict(agent=b, exec=dict(do='sort', item=n, force=force(b)))]
    plan, moves = [], {}
    for n, o in env.objects.items():
        room, other = o['room'], 'room2' if o['room'] == 'room1' else 'room1'
        pickers = [a for a in arms_in(room) if sk._near(env.arms[a], sk._pos(o['id']))]
        r = route(room, pickers, o)
        if r:
            plan += local(r, n); continue
        src = next(a for a in pickers if can(a, o))
        dst = next(c for c in arms_in(other) if route(other, [c], o))
        moves.setdefault(room, []).append((n, src, dst, route(other, [dst], o)))
    cap = min(batch, len(env.carriers[carrier]['slots']))
    for room, items in moves.items():
        for i in range(0, len(items), cap):
            chunk = items[i:i + cap]
            for n, src, dst, r in chunk:
                plan.append(dict(agent=carrier, exec=dict(do='go', dest=src, speed=speed)))
                plan.append(dict(agent=src, exec=dict(do='load', item=n, force=force(src), carrier=carrier)))
            for n, src, dst, r in sorted(chunk, key=lambda x: x[2]):
                plan.append(dict(agent=carrier, exec=dict(do='go', dest=dst, speed=speed)))
                plan += local(r, n)
    for i, s in enumerate(plan): s['id'] = f's{i}'
    return plan


if __name__ == '__main__':
    import time
    sk = Skills(SimEnv()); sk.verbose = False
    ep = Episode(sk, 103)
    print('--- 관측 예시 ---')
    for r in ('precise1', 'strong2', 'big'):
        print(ep.observe(r), '\n')
    print('--- 계획 실행 ---')
    for carrier, batch, speed in [('big', 1, 'slow'), ('big', 3, 'slow'), ('big', 3, 'fast'), ('small', 1, 'slow')]:
        for seed in (101, 102):
            ep = Episode(sk, seed); ep.rounds = 1
            t0, plan = time.time(), oracle_plan(ep, carrier, batch, speed)
            fails = []
            while plan:                                   # 실패한 step은 건너뛰고 계속
                fb = ep.execute(plan)
                if fb and not fb[-1]['ok']: fails.append({k: fb[-1].get(k) for k in ('agent', 'exec', 'fail', 'why', 'moved', 'lost')})
                plan = plan[len(fb):]
            print(f"{carrier:5s} 묶음{batch} {speed:4s} seed{seed}: {ep.score()}  {time.time() - t0:.0f}초")
            for f in fails: print('    ', f)
