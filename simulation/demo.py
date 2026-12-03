import time
from sim_env import SimEnv
from skills import Skills

import sys, shutil, pybullet as p
sk = Skills(SimEnv(gui=True)); sk.verbose = True
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 103
log = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, f'demo_seed{SEED}.mp4') if shutil.which('ffmpeg') else None
print('녹화:', 'demo_seed%d.mp4' % SEED if log is not None else 'ffmpeg 없음, 녹화 안 함')
E = sk.env
arms_in = lambda room: [f'precise{room[-1]}', f'strong{room[-1]}']
can = lambda arm, o: (not o['fragile']) if arm[0] == 's' else not o['heavy']
force = lambda arm: 8 if arm[0] == 'p' else 40
def near_obj(arm, o): return sk._near(E.arms[arm], sk._pos(o['id']))
def near_basket(arm, o, room):
    return (o['color'], room) in E.baskets and sk._near(E.arms[arm], E.baskets[(o['color'], room)])
def desc(n):
    o = E.objects[n]
    return f"{n} {o['shape']} {'/'.join(k for k in ('heavy', 'slippery', 'fragile') if o[k]) or '-'}"

fails, cur = [], [None]
def call(fn, *args):
    r = fn(*args)
    if not r['ok']:
        q = sk._pos(E.objects[cur[0]]['id'])
        fails.append(f"    {desc(cur[0])} | {fn.__name__}{args} -> {r['fail']} "
                     f"max_force={r.get('max_force')} lifted={r.get('lifted')} "
                     f"지금 위치=({q[0]:+.2f},{q[1]:+.2f},{q[2]:.2f})")
    return r['ok']

def route(room, pickers, o):
    for a in pickers:
        if can(a, o) and near_basket(a, o, room):
            return a, a
    for a in pickers:
        for b in arms_in(room):
            if b != a and can(a, o) and can(b, o) and near_basket(b, o, room):
                return a, b

def finish(r, n):
    a, b = r
    if not call(sk.pick, a, n, force(a)): return
    if a != b:
        if not call(sk.place_desk, a): return
        if not call(sk.pick, b, n, force(b)): return
    call(sk.place_basket, b)

total = 0
for seed in [SEED]:
    sk.reset(seed=seed)
    fails.clear()
    t0, infeasible = time.time(), []
    for n, o in E.objects.items():
        cur[0] = n
        print('>>', desc(n), '/', o['color'], '/', o['room'])
        room, other = o['room'], 'room2' if o['room'] == 'room1' else 'room1'
        pickers = [a for a in arms_in(room) if near_obj(a, o)]
        r = route(room, pickers, o)
        if r:
            finish(r, n); continue
        src = next((a for a in pickers if can(a, o)), None)
        dst = next((c for c in arms_in(other) if route(other, [c], o)), None)
        if not src or not dst:
            infeasible.append(desc(n)); continue
        if call(sk.drive, 'big', src, 'slow') and call(sk.pick, src, n, force(src)) \
           and call(sk.place_tray, src, 'big') and call(sk.drive, 'big', dst, 'slow'):
            finish(route(other, [dst], o), n)
    done = sum(o.get('in_basket') == o['color'] for o in E.objects.values())
    total += done
    print(f"seed {seed}: 성공 {done}/8  풀 수 없음 {infeasible}  {sk.t}스텝  {time.time() - t0:.0f}초")
    print('\n'.join(fails))
if log is not None:
    p.stopStateLogging(log)
print('끝. 창은 열어둠 (Ctrl+C로 종료)')
while True:
    sk.step()
