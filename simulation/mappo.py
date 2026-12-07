"""CDA-NAL의 MAPPO: 메모리 후보 8개 중 어떤 3개를 각 로봇의 프롬프트에 넣을지 학습한다.
- 에이전트 6대(로봇)가 정책을 공유, 비평가(critic)는 팀 전체 상태를 본다 (CTDE)
- 한 판에 라운드마다 결정 -> 보상은 라운드 전후의 점수 변화 (합치면 그 판의 최종 점수)

학습: python mappo.py --mode train --worker 0 --seeds 1000-1999 --out runs3/mappo --mem-init runs3/rule/memory.json
평가: python mappo.py --mode eval --select mappo --seeds 5000-5029 --out runs3/eval_mappo --mem M.json --policy runs3/mappo/policy.pt
      (--select rule | rand 도 같은 방식, 메모리는 판마다 M.json에서 다시 읽어 고정)
"""
import argparse, copy, fcntl, glob, json, math, os, random, re, time, traceback
import torch, torch.nn as nn
import llm, cda, nal

K = nal.K_PICK
D_C, D_S, D_G = 15, 15, 13
GAMMA, LAM, CLIP, EPOCHS, LR, ENT, BATCH_EP = 1.0, 0.95, 0.2, 6, 1e-3, 0.01, 8
FAILS = ('handoff_error', 'force_limit')
TAGS = ('heavy', 'slippery', 'fragile')


# ------------------------------------------------------------ 특징
def fail_vec(f):
    return [float(f == FAILS[0]), float(f == FAILS[1]), float(f is not None and f not in FAILS)]


def tagset(text):
    return text[text.index('['):text.index(']') + 1] if '[' in text and ']' in text else ''


def cand_feats(m, mem, words, i, mine):
    """교훈 하나의 특징. mine: 이 로봇이 지금 다룰 수 있는 물체들의 특징 문자열 목록 (예: '[heavy, slippery]')"""
    ok, bad = m['res'].get('OK', 0), m['res'].get('FAIL', 0)
    rates = [int(x) / max(1, int(y)) for x, y in re.findall(r'(\d+) of (\d+) times', m['sit'])] or [1.0]
    tg = tagset(m['sit'])
    return ([bad / max(1, ok + bad), math.log1p(ok + bad) / 4, max(rates) - min(rates), min(rates)]
            + [float('handoff_error' in m['sit']), float('force_limit' in m['sit']), float('carrier' in m['sit'])]
            + [float(t in tg) for t in TAGS + ('normal',)]
            + [sum(x == tg for x in mine) / 4, len(nal.tokens(m['sit']) & words) / 10, i / nal.K_CAND, (mem.t - m['t']) / max(1, mem.t)])


def tag_counts(ep, names, div):
    ds = [nal.desc(ep, n) for n in names]
    return [sum(t in d for d in ds) / div for t in TAGS]


def state_feats(ep, r, rnd, F0, ctx, mem):
    k = nal.kind(r)
    return ([float(k == x) for x in ('precise', 'strong', 'carrier')]
            + [rnd / nal.MAX_ROUNDS, len(ep.pending()) / 8, len(F0[r]['items']) / 8]
            + tag_counts(ep, F0[r]['items'], 4)
            + [float(ctx['fail'] is not None)] + fail_vec(ctx['fail']) + [float(ctx['agent'] == r), len(mem.items) / 150])


def global_feats(ep, rnd, sc, ctx, mem):
    return ([rnd / nal.MAX_ROUNDS, len(ep.pending()) / 8, sc['correct'] / 8, sc['broken'] / 8, ep.reneg / 8]
            + [float(ctx['fail'] is not None)] + fail_vec(ctx['fail']) + tag_counts(ep, ep.pending(), 8) + [len(mem.items) / 150])


# ------------------------------------------------------------ 정책
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(D_C + D_S, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.critic = nn.Sequential(nn.Linear(D_G, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def scores(self, c, s):
        c, s = torch.as_tensor(c, dtype=torch.float32), torch.as_tensor(s, dtype=torch.float32)
        return self.actor(torch.cat([c, s.expand(len(c), -1)], 1)).squeeze(-1)


def pl(scores, order=None, greedy=False):
    """후보를 하나씩 비복원으로 K개 뽑는다. 반환: 순서, 로그확률, 엔트로피"""
    n, mask, lp, out = len(scores), torch.zeros(len(scores), dtype=torch.bool), 0.0, []
    for j in range(min(K, n)):
        logp = torch.log_softmax(scores.masked_fill(mask, -1e9), 0)
        i = order[j] if order is not None else int(logp.argmax()) if greedy else int(torch.multinomial(logp.exp(), 1))
        lp, out = lp + logp[i], out + [i]
        mask = mask.clone(); mask[i] = True
    return out, lp, torch.distributions.Categorical(logits=scores).entropy()


def save(net, opt, ver, path):
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), ver=ver), path + '.tmp'); os.replace(path + '.tmp', path)


def load(path):
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=LR); ver = 0
    if path and os.path.exists(path):
        d = torch.load(path); net.load_state_dict(d['net']); opt.load_state_dict(d['opt']); ver = d['ver']
    return net, opt, ver


def update(out):
    """모인 판이 BATCH_EP개 이상이면 PPO 갱신 1회. 반환: 갱신 정보 또는 None"""
    files = sorted(glob.glob(os.path.join(out, 'traj', '*.json')))
    if len(files) < BATCH_EP: return None
    net, opt, ver = load(os.path.join(out, 'policy.pt'))
    G, RET, decs = [], [], []
    for f in files:
        ep = json.load(open(f))
        if not ep: continue
        g = torch.tensor([t['g'] for t in ep], dtype=torch.float32)
        with torch.no_grad(): v = net.critic(g).squeeze(-1).tolist()
        last, nxt = 0.0, 0.0
        for t in reversed(range(len(ep))):
            last = ep[t]['r'] + GAMMA * nxt - v[t] + GAMMA * LAM * last; nxt = v[t]
            RET.append(last + v[t]); G.append(ep[t]['g'])
            decs += [(d, last) for d in ep[t]['dec']]
    info = dict(ver=ver + 1, episodes=len(files), rounds=len(G), decisions=len(decs))
    if G:
        G, RET = torch.tensor(G, dtype=torch.float32), torch.tensor(RET, dtype=torch.float32)
        adv = torch.tensor([a for _, a in decs], dtype=torch.float32)
        if len(decs) > 1: adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        old = torch.tensor([d['lp'] for d, _ in decs], dtype=torch.float32)
        for _ in range(EPOCHS):
            loss = 0.5 * ((net.critic(G).squeeze(-1) - RET) ** 2).mean()
            if decs:
                res = [pl(net.scores(d['c'], d['s']), d['a']) for d, _ in decs]
                lp, ent = torch.stack([r[1] for r in res]), torch.stack([r[2] for r in res])
                ratio = (lp - old).exp()
                loss = loss - torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).mean() - ENT * ent.mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        info.update(loss=round(float(loss), 4), mean_return=round(float(RET.mean()), 3))
    save(net, opt, ver + 1, os.path.join(out, 'policy.pt'))
    os.makedirs(os.path.join(out, 'used'), exist_ok=True)
    for f in files: os.replace(f, os.path.join(out, 'used', os.path.basename(f)))
    return info


# ------------------------------------------------------------ 한 판
def episode(sk, seed, mem, select, Episode, net=None, greedy=False):
    ep, t0, rng = Episode(sk, seed), time.time(), random.Random(seed)
    s0, recent, rounds, traj, ctx = dict(llm.STATS), [], [], [], dict(fail=None, agent=None)
    for rnd in range(nal.MAX_ROUNDS):
        if ep.finished(): break
        ep.rounds += 1
        F0 = {r: cda.facts(ep, r) for r in cda.ROBOTS}
        before = ep.score()
        g, exps, picked, decs = global_feats(ep, rnd, before, ctx, mem), {}, {}, []
        for r in cda.ROBOTS:
            parts = []
            if recent:
                parts.append("Steps that failed earlier in this episode:\n" + '\n'.join('- ' + x for x in recent[-nal.RECENT:]))
            words = nal.situation_words(ep, r, F0)
            cands = mem.candidates(r, words)
            if select == 'rand':   idx = sorted(rng.sample(range(len(cands)), min(K, len(cands))))
            elif select == 'rule' or len(cands) <= K: idx = list(range(min(K, len(cands))))
            else:
                mine = [tagset(nal.desc(ep, n)) for n in (F0[r]['items'] if r in cda.ARMS else ep.pending())]
                c, s = [cand_feats(m, mem, words, i, mine) for i, m in enumerate(cands)], state_feats(ep, r, rnd, F0, ctx, mem)
                with torch.no_grad(): idx, lp, _ = pl(net.scores(c, s), greedy=greedy)
                decs.append(dict(c=c, s=s, a=idx, lp=float(lp)))
            picked[r] = dict(cands=[nal.Memory.text(m) for m in cands], chosen=idx)
            if idx:
                parts.append("From the memory of earlier episodes:\n" + '\n'.join('- ' + nal.Memory.text(cands[i]) for i in idx))
            if parts: exps[r] = '\n\n'.join(parts)
        shown = []
        for p in picked.values():
            shown += [p['cands'][i] for i in p['chosen'] if p['cands'][i] not in shown]
        if shown: exps['_graph'] = "From the memory of earlier episodes:\n" + '\n'.join('- ' + x for x in shown[:8])
        res = cda.negotiate(ep, exps)
        fb = ep.execute(res['plan']) if res['plan'] else []
        failed = bool(fb) and not fb[-1]['ok']
        if failed: ep.reneg += 1
        ctx = dict(fail=fb[-1].get('fail') if failed else None,
                   agent=next((s['agent'] for s in res['plan'] if s['id'] == fb[-1]['id']), None) if failed else None)
        for e in nal.records(ep, res['plan'], fb, res['facts']):
            if e['type'] == 'action' and not e['ok']:
                if e['full'] in recent: recent.remove(e['full'])
                recent.append(e['full'])
            mem.add(e)
        after = ep.score()
        traj.append(dict(g=g, r=after['score'] - before['score'], dec=decs))
        rounds.append(dict(seed=seed, round=rnd + 1, proposed=len(res['nodes']), edges=len(res['edges']), planned=len(res['plan']),
                           executed=len(fb), failed=failed, fail=(fb[-1].get('fail'), fb[-1].get('why')) if failed else None,
                           correct=(before['correct'], after['correct']), reward=round(after['score'] - before['score'], 4),
                           plan=[(s['id'], s['exec']) for s in res['plan']], picked=picked))
    out = dict(ep.score(), seed=seed, cond=select, rounds=ep.rounds, sec=round(time.time() - t0),
               llm_calls=llm.STATS['calls'] - s0['calls'], mem=len(mem.items), decisions=sum(len(t['dec']) for t in traj))
    fails = {}
    for r in rounds:
        if r['fail']:
            k = r['fail'][1] or r['fail'][0]; fails[k] = fails.get(k, 0) + 1
    out['fails'] = fails
    return out, rounds, traj


def append(path, rows):
    with open(path, 'a') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    from sim_env import SimEnv
    from skills import Skills
    from episode import Episode
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['train', 'eval'])
    ap.add_argument('--select', default='mappo', choices=['mappo', 'rule', 'rand'])
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--worker', default='0')
    ap.add_argument('--mem-init'); ap.add_argument('--mem'); ap.add_argument('--policy')
    a = ap.parse_args()
    torch.set_num_threads(2)
    train = a.mode == 'train'
    wdir = os.path.join(a.out, f'w{a.worker}') if train else a.out
    os.makedirs(wdir, exist_ok=True); os.makedirs(os.path.join(a.out, 'traj'), exist_ok=True)
    ep_path, rd_path = os.path.join(wdir, 'episodes.jsonl'), os.path.join(wdir, 'rounds.jsonl')
    seen = {json.loads(l)['seed'] for l in open(ep_path)} if os.path.exists(ep_path) else set()
    policy = os.path.join(a.out, 'policy.pt') if train else a.policy
    if train:
        mem = nal.Memory(os.path.join(wdir, 'memory.json'))
        if not mem.items and a.mem_init and os.path.exists(a.mem_init):
            d = json.load(open(a.mem_init)); mem.items, mem.t = d['items'], d['t']
    lock = open(os.path.join(a.out, 'lock'), 'w')
    sk = Skills(SimEnv()); sk.verbose = False
    for seed in nal.parse_seeds(a.seeds):
        if seed in seen: continue
        fcntl.flock(lock, fcntl.LOCK_EX); net, _, ver = load(policy if a.select == 'mappo' else None); fcntl.flock(lock, fcntl.LOCK_UN)
        if not train: mem = nal.Memory(); d = json.load(open(a.mem)); mem.items, mem.t = copy.deepcopy(d['items']), d['t']
        try:
            out, rounds, traj = episode(sk, seed, mem, a.select, Episode, net, greedy=not train)
            out.update(ver=ver, worker=a.worker)
        except Exception:
            out, rounds, traj = dict(seed=seed, error=traceback.format_exc()[-800:]), [], None
            sk = Skills(SimEnv()); sk.verbose = False
        append(ep_path, [out]); append(rd_path, rounds)
        print(json.dumps(out, ensure_ascii=False), flush=True)
        if train:
            mem.save()
            if traj is not None:
                p = os.path.join(a.out, 'traj', f'{a.worker}_{seed}.json')
                json.dump(traj, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                info = update(a.out)
                if info:
                    append(os.path.join(a.out, 'updates.jsonl'), [info]); print('UPDATE', json.dumps(info), flush=True)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
