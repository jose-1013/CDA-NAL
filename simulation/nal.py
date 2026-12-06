"""CDA-NAL: 경험 메모리 + 에피소드 실행기
조건
  base : 경험 없음 (기본 CDA)
  fb   : 이번 판에서 실패한 것만 다음 라운드에 알려줌
  rand : fb + 메모리에서 후보 8개 중 무작위 3개
  rule : fb + 메모리에서 후보 8개 중 유사도 상위 3개
사용: python nal.py --cond rule --seeds 200-299 --out runs/rule
"""
import argparse, json, os, random, re, time, traceback
import llm, cda

K_CAND, K_PICK, CAP, MAX_ROUNDS, RECENT = 8, 3, 50, 8, 6


def kind(r):
    return 'carrier' if r in cda.CARRIERS else r[:-1]


def label(r):
    return f"{r} carrier" if r in cda.CARRIERS else f"{kind(r)} arm"


def desc(ep, n):
    return ep._desc(n).split(': ', 1)[-1]


def phys(ep, n):
    """색을 뺀 물리적 특징 (모양, 무게/미끄러움/깨짐). 색은 판마다 바구니 배치가 달라 일반화되지 않는다"""
    return desc(ep, n).split(' ', 1)[-1]


def fbucket(f):
    return f"force~{5 * round(f / 5)}N" if isinstance(f, (int, float)) else f"force={f}"


def tokens(text):
    return set(re.findall(r'[a-z]+', text.lower()))


# ------------------------------------------------------------ 실행 결과 -> 경험
def records(ep, plan, fb, F):
    """한 라운드의 실행 결과를 경험 항목으로 바꾼다 (사람이 쓰는 내용 없음, 전부 시뮬레이션 결과)"""
    done = {f['id']: f for f in fb}
    tray = {c: set(F[c]['items']) for c in cda.CARRIERS}
    out, chains, total, stop = [], {}, {}, None
    for s in plan:
        total[s['item']] = total.get(s['item'], 0) + 1
    for i, s in enumerate(plan):
        f = done.get(s['id'])
        if f is None: break
        r, ex = s['agent'], s['exec']
        if r in cda.CARRIERS:
            cargo = '; '.join(sorted(phys(ep, n) for n in tray[r])) or 'empty'
            sit, step = f"{label(r)} | go {ex.get('speed')} | carrying: {cargo}", f"{label(r)} go {ex.get('speed')}"
            spec = f"{label(r)} | go {ex.get('speed')} | carrying: {'; '.join(desc(ep, n) for n in sorted(tray[r])) or 'empty'}"
        else:
            sit, step = f"{label(r)} | {ex['do']} | {phys(ep, ex['item'])} | {fbucket(ex.get('force'))}", f"{label(r)} {ex['do']}"
            spec = f"{label(r)} | {ex['do']} | {desc(ep, ex['item'])} | force={ex.get('force')}"
        mf = f.get('max_force')
        if f['ok']:
            res = short = 'OK' 
            if r in cda.ARMS:
                for c in tray: tray[c].discard(ex['item'])
                if ex['do'] == 'load' and ex.get('carrier') in tray: tray[ex['carrier']].add(ex['item'])
        else:
            short = f"FAIL {f.get('fail')}" + (f": {f['why']}" if f.get('why') else '') + (' (cargo fell off)' if f.get('lost') else '')
            res = short + (f" (contact {mf:.0f}N)" if mf else '') + (" lost " + '; '.join(desc(ep, n) for n in f['lost']) if f.get('lost') else '')
            stop = (i, step, res)
        out.append(dict(type='action', kinds=[kind(r)], sit=sit, res=short, ok=f['ok'], full=f"{spec} => {res}"))
        chains.setdefault(s['item'], []).append((r, step, f['ok'], res))
    for item, ch in chains.items():                      # 조합 경험: 한 물체를 두 로봇 이상이 다룬 경우
        if len({c[0] for c in ch}) < 2: continue
        bad = next((c for c in ch if not c[2]), None)
        if not bad and len(ch) < total[item]: continue    # 끝까지 실행되지 않아 결과를 모름
        out.append(dict(type='composition', kinds=sorted({kind(c[0]) for c in ch}),
                        sit=f"{phys(ep, item)}: " + ' -> '.join(c[1] for c in ch),
                        res=f"FAIL at {bad[1]}" if bad else 'OK', ok=not bad))
    if fb:                                               # 계획 경험: 라운드 전체
        n_go = sum(1 for s in plan if s['exec'].get('do') == 'go')
        n_ho = sum(1 for s in plan if s['exec'].get('do') == 'handover')
        out.append(dict(type='plan', kinds=['precise', 'strong', 'carrier'],
                        sit=f"round plan: {len(total)} objects, {len(plan)} steps, {n_go} carrier trips, {n_ho} handovers",
                        res=f"FAIL at step {stop[0] + 1}: {stop[1]}" if stop else 'all OK', ok=not stop))
    return out


# ------------------------------------------------------------ 메모리
class Memory:
    def __init__(self, path=None):
        self.path, self.items, self.t = path, [], 0
        if path and os.path.exists(path):
            d = json.load(open(path)); self.items, self.t = d['items'], d['t']

    def add(self, e):
        self.t += 1
        for m in self.items:
            if m['type'] == e['type'] and m['sit'] == e['sit']:
                m['res'][e['res']] = m['res'].get(e['res'], 0) + 1; m['t'] = self.t
                return
        self.items.append(dict(type=e['type'], kinds=e['kinds'], sit=e['sit'], res={e['res']: 1}, t=self.t))
        same = [m for m in self.items if m['type'] == e['type']]
        if len(same) > CAP:
            self.items.remove(min(same, key=lambda m: m['t']))

    def save(self):
        if self.path: json.dump(dict(items=self.items, t=self.t), open(self.path, 'w'), ensure_ascii=False)

    @staticmethod
    def text(m):
        if m['type'] == 'lesson': return f"[lesson] {m['sit']}"
        return f"[{m['type']}] {m['sit']} => " + ', '.join(f"{k} x{v}" for k, v in m['res'].items())

    def lessons(self):
        """행동 경험을 물리 특징별로 모아 '누가 하면 몇 번 중 몇 번 성공'으로 만든다 (숫자는 전부 메모리에서 계산)"""
        pick, drive, out = {}, {}, []
        for m in self.items:
            if m['type'] != 'action': continue
            p = m['sit'].split(' | ')
            if len(p) < 3: continue
            ok = sum(v for k, v in m['res'].items() if k.startswith('OK'))
            bad = {k[5:]: v for k, v in m['res'].items() if k.startswith('FAIL') and 'plan_error' not in k}
            if 'carrier' in p[0]:
                for tags in {c[c.index('['):] for c in p[2].split('; ') if '[' in c}:
                    d = drive.setdefault(tags, {}).setdefault(p[1].split()[-1], [0, 0, 0])
                    d[0] += ok; d[1] += sum(bad.values()); d[2] = max(d[2], m['t'])
            elif '[' in p[2]:
                d = pick.setdefault(p[2][p[2].index('['):], {}).setdefault(p[0], [0, {}, 0])
                d[0] += ok; d[2] = max(d[2], m['t'])
                for k, v in bad.items(): d[1][k] = d[1].get(k, 0) + v
        for tags, by in pick.items():
            parts, a, b, t = [], 0, 0, 0
            for who in ('precise arm', 'strong arm'):
                ok, bad, tt = by.get(who, (0, {}, 0)); n = ok + sum(bad.values())
                if not n: continue
                parts.append(f"a {who} succeeded {ok} of {n} times" + (f" (failures: {max(bad, key=bad.get)})" if bad else ''))
                a, b, t = a + ok, b + n - ok, max(t, tt)
            if parts:
                out.append(dict(type='lesson', kinds=['precise', 'strong'], res={'OK': a, 'FAIL': b}, t=t,
                                sit=f"Picking up a {tags} object: " + '; '.join(parts)))
        for tags, by in drive.items():
            parts = [f"driving {sp} it kept the cargo {by[sp][0]} of {by[sp][0] + by[sp][1]} times" for sp in ('slow', 'fast') if sp in by and by[sp][0] + by[sp][1]]
            if parts:
                out.append(dict(type='lesson', kinds=['carrier'], res={'OK': sum(v[0] for v in by.values()), 'FAIL': sum(v[1] for v in by.values())},
                                t=max(v[2] for v in by.values()), sit=f"A carrier with a {tags} object on its tray: " + '; '.join(parts)))
        return out

    def candidates(self, r, words):
        """규칙 검색: 이 로봇에 해당하는 교훈 중 지금 상황과 단어가 많이 겹치는 순 (동점이면 최근 것)"""
        pool = [m for m in self.lessons() if kind(r) in m['kinds']]
        pool.sort(key=lambda m: (len(tokens(m['sit']) & words), m['t']), reverse=True)
        return pool[:K_CAND]


# ------------------------------------------------------------ 에피소드
def situation_words(ep, r, F):
    names = F[r]['items'] if r in cda.ARMS else ep.pending()
    return tokens(' '.join(desc(ep, n) for n in names)) | tokens(label(r))


def run_episode(sk, seed, cond, mem, Episode, select=None):
    ep, t0, rng = Episode(sk, seed), time.time(), random.Random(seed)
    s0, recent, rounds = dict(llm.STATS), [], []
    for rnd in range(MAX_ROUNDS):
        if ep.finished(): break
        ep.rounds += 1
        F0 = {r: cda.facts(ep, r) for r in cda.ROBOTS}
        exps, picked = {}, {}
        for r in cda.ROBOTS:
            parts = []
            if cond != 'base' and recent:
                parts.append("Steps that failed earlier in this episode:\n" + '\n'.join('- ' + x for x in recent[-RECENT:]))
            if cond in ('rand', 'rule', 'mappo') and mem is not None:
                cands = mem.candidates(r, situation_words(ep, r, F0))
                if select:              idx = select(ep, r, cands)
                elif cond == 'rand':    idx = sorted(rng.sample(range(len(cands)), min(K_PICK, len(cands))))
                else:                   idx = list(range(min(K_PICK, len(cands))))
                picked[r] = dict(cands=[Memory.text(m) for m in cands], chosen=idx)
                if idx:
                    parts.append("From the memory of earlier episodes:\n" + '\n'.join('- ' + Memory.text(cands[i]) for i in idx))
            if parts: exps[r] = '\n\n'.join(parts)
        shown = []
        for p in picked.values():
            shown += [p['cands'][i] for i in p['chosen'] if p['cands'][i] not in shown]
        if shown: exps['_graph'] = "From the memory of earlier episodes:\n" + '\n'.join('- ' + x for x in shown[:8])
        before = ep.score()
        res = cda.negotiate(ep, exps)
        fb = ep.execute(res['plan']) if res['plan'] else []
        failed = bool(fb) and not fb[-1]['ok']
        if failed: ep.reneg += 1
        recs = records(ep, res['plan'], fb, res['facts'])
        for e in recs:
            if e['type'] == 'action' and not e['ok']:
                line = e['full']
                if line in recent: recent.remove(line)
                recent.append(line)
            if mem is not None: mem.add(e)
        after = ep.score()
        rounds.append(dict(seed=seed, round=rnd + 1, proposed=len(res['nodes']), edges=len(res['edges']),
                           planned=len(res['plan']), executed=len(fb), failed=failed,
                           fail=(fb[-1].get('fail'), fb[-1].get('why')) if failed else None,
                           correct=(before['correct'], after['correct']), broken=(before['broken'], after['broken']),
                           plan=[(s['id'], s['exec']) for s in res['plan']], picked=picked))
    out = dict(ep.score(), seed=seed, cond=cond, rounds=ep.rounds, sec=round(time.time() - t0),
               llm_calls=llm.STATS['calls'] - s0['calls'], out_tok=llm.STATS['out_tok'] - s0['out_tok'],
               mem=len(mem.items) if mem is not None else 0)
    fails = {}
    for r in rounds:
        if r['fail']:
            k = r['fail'][1] or r['fail'][0]; fails[k] = fails.get(k, 0) + 1
    out['fails'] = fails
    return out, rounds


def parse_seeds(text):
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


if __name__ == '__main__':
    from sim_env import SimEnv
    from skills import Skills
    from episode import Episode
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', required=True, choices=['base', 'fb', 'rand', 'rule'])
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mem-init')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ep_path, rd_path = os.path.join(a.out, 'episodes.jsonl'), os.path.join(a.out, 'rounds.jsonl')
    seen = {json.loads(l)['seed'] for l in open(ep_path)} if os.path.exists(ep_path) else set()   # 이어서 실행
    mem = Memory(os.path.join(a.out, 'memory.json')) if a.cond in ('rand', 'rule') else None
    if mem is not None and not mem.items and a.mem_init:
        d = json.load(open(a.mem_init)); mem.items, mem.t = d['items'], d['t']
    sk = Skills(SimEnv()); sk.verbose = False
    for seed in parse_seeds(a.seeds):
        if seed in seen: continue
        try:
            out, rounds = run_episode(sk, seed, a.cond, mem, Episode)
        except Exception:
            out, rounds = dict(seed=seed, cond=a.cond, error=traceback.format_exc()[-800:]), []
            sk = Skills(SimEnv()); sk.verbose = False
        with open(ep_path, 'a') as f: f.write(json.dumps(out, ensure_ascii=False) + '\n')
        with open(rd_path, 'a') as f:
            for r in rounds: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        if mem is not None: mem.save()
        print(json.dumps(out, ensure_ascii=False), flush=True)
