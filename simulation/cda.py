"""CDA 4단계 (뼈대 문서 기준, 이 환경용)
Stage 1 Offer -> Stage 2 Local Plan -> Stage 3 Edge Proposal -> Stage 4 Graph Alignment -> Joint Plan
"""
import json, re, time
import llm

ARMS = ['precise1', 'strong1', 'precise2', 'strong2']
CARRIERS = ['big', 'small']
ROBOTS = ARMS + CARRIERS
ROUND_ITEMS = 3            # 한 라운드에 실행할 물체 수 상한

TASK = "Put every object into the basket of its own color. Finish as quickly as possible without breaking or dropping objects."
ROSTER = """Team (public): precise1 and strong1 are arms on the desk in room1; precise2 and strong2 are arms on the desk in room2;
big (3-slot tray) and small (1-slot tray) are mobile carriers that move between the rooms.
There is no central planner. Each robot only sees its own surroundings."""
ARM_RULES = """What an arm can do with an object it can reach:
- sort: pick it and put it into a basket it can reach (same room only)
- load: pick it and put it on the tray of a carrier docked next to it
- handover: pick it and put it on the shared spot of the desk so the other arm in the same room can take it
An arm chooses a grip force inside its own range for every pick. An arm cannot move to another place."""
CARRIER_RULES = """What a carrier can do:
- go: drive next to any arm (precise1, strong1, precise2, strong2) at speed slow or fast, carrying what is on its tray
A carrier cannot pick or place objects; arms load and unload its tray."""


def other_arm(r):
    return {'precise1': 'strong1', 'strong1': 'precise1', 'precise2': 'strong2', 'strong2': 'precise2'}.get(r)


def facts(ep, r):
    """관측에서 규칙으로 뽑는 사실: 닿는 물체, 닿는 바구니"""
    env, sk = ep.env, ep.sk
    if r in env.carriers:
        return dict(items=[n for n in env.carriers[r]['load'] if n], baskets=[])
    a = env.arms[r]
    items = []
    for n in ep.pending():
        q = sk._pos(env.objects[n]['id'])
        if sk._near(a, q) and q[2] > 0.77:
            items.append(n)
    baskets = [c for (c, room), xy in env.baskets.items() if room == a['room'] and sk._near(a, xy)]
    return dict(items=items, baskets=baskets)


# ============================================================ Stage 1: Offer
OFFER_SCHEMA = """Reply with one JSON object with exactly these keys:
"capability": one sentence about what you are,
"can_do": list of short strings, the actions you can perform,
"cannot_do": list of short strings, each with the reason,
"need_from_others": list of short strings, what you need another robot to do (function, not a robot name),
"intends": list of short strings, the sub-goals you want to achieve this round"""
OFFER_KEYS = ('capability', 'can_do', 'cannot_do', 'need_from_others', 'intends')


def exp_text(exp):
    return f"\n\nRelevant past experience:\n{exp}" if exp else ''


def stage1(ep, experiences=None):
    experiences = experiences or {}
    obs = {r: ep.observe(r) for r in ROBOTS}
    F = {r: facts(ep, r) for r in ROBOTS}
    jobs = []
    for r in ROBOTS:
        rules = CARRIER_RULES if r in CARRIERS else ARM_RULES
        jobs.append((f"Task for the whole team: {TASK}\n\n{ROSTER}\n\n{rules}\n\n{OFFER_SCHEMA}",
                     obs[r] + exp_text(experiences.get(r)) + "\n\nDeclare your offer for this round."))
    offers, errs = {}, {}
    for r, o in zip(ROBOTS, llm.chat_many(jobs)):
        o = o if isinstance(o, dict) else {}
        errs[r] = [f'missing {k}' for k in OFFER_KEYS if k not in o]
        o['has_items'] = [ep._desc(n) for n in F[r]['items']]      # 사실은 규칙으로 채움
        o['baskets'] = F[r]['baskets']
        offers[r] = o
    return offers, errs, obs, F


def offers_text(offers, me):
    lines = []
    for r in ROBOTS:
        if r == me: continue
        o = offers[r]
        lines.append(f"- {r}: has [{'; '.join(o.get('has_items', [])) or 'nothing'}]; reaches baskets "
                     f"[{', '.join(o.get('baskets', [])) or 'none'}]; cannot {o.get('cannot_do', [])}; "
                     f"needs {o.get('need_from_others', [])}; intends {o.get('intends', [])}")
    return '\n'.join(lines)


# ============================================================ Stage 2: Local Plan
PLAN_ARM = """Write your own plan for this round as a list of steps. Step types:
- LOCAL: you sort an object into a basket you can reach.
  exec: {"do":"sort","item":ID,"force":N}
- PASS: you give an object to another robot ("target").
  target = a carrier (big or small): exec {"do":"load","item":ID,"force":N}. The carrier comes next to you first.
  target = the other arm in your room: exec {"do":"handover","item":ID,"force":N}
- RECEIVE: you wait for an object from "target" (a carrier or the other arm in your room). exec: null.
  After a RECEIVE, add a LOCAL or PASS step for that object.
You cannot give an object directly to an arm in the other room; a carrier must transport it.
Only use objects listed in your observation or objects you RECEIVE. N must be inside your grip force range.
Reply with JSON: {"steps":[{"type":"LOCAL|PASS|RECEIVE","action":"short text","item":"objN","target":"robot name or null","serves":"which of your intends","exec":{...} or null}]}
If you have nothing useful to do, reply {"steps":[]}."""
PLAN_CARRIER = """Write your own plan for this round as a list of steps. Step types:
- RECEIVE: you drive next to an arm ("target") so that it can load an object onto your tray.
  exec: {"do":"go","speed":"slow" or "fast"}
- PASS: you drive next to an arm ("target") so that it can take an object from your tray.
  exec: {"do":"go","speed":"slow" or "fast"}
Use the offers of the other robots: an object needs transport when the arm that has it cannot reach a basket of
its color, and an arm in the other room reaches a basket of that color. Do not exceed your tray capacity.
Reply with JSON: {"steps":[{"type":"RECEIVE|PASS","action":"short text","item":"objN","target":"arm name","serves":"which of your intends","exec":{...}}]}
If you have nothing useful to do, reply {"steps":[]}."""


def check_plan(r, raw, F, known):
    """형식 검사만 (의미 판단 없음). 통과한 step과 오류 목록 반환"""
    lst = raw.get('steps') if isinstance(raw, dict) else None
    if not isinstance(lst, list):
        return [], ['reply has no "steps" list']
    steps, errs, have = [], [], set(F[r]['items'])
    flat = []
    for s in lst:                                         # 한 step에 물체를 여러 개 쓰면 물체별 step으로 나눔
        ids = re.findall(r'obj\d+', str(s.get('item'))) if isinstance(s, dict) and not isinstance(s.get('item'), str) or \
            (isinstance(s, dict) and s.get('item') not in known) else []
        flat += [dict(s, item=x) for x in ids] if len(ids) > 1 else [s]
    lst = flat
    for i, s in enumerate(lst):
        if not isinstance(s, dict):
            errs.append(f'step {i}: not an object'); continue
        t, item, tgt = s.get('type'), s.get('item'), s.get('target')
        ex = s.get('exec') if isinstance(s.get('exec'), dict) else {}
        e, out = None, None
        if item not in known:
            e = f'unknown item {item}'
        elif r in CARRIERS:
            if t not in ('RECEIVE', 'PASS'): e = f'type {t} is not allowed for a carrier'
            elif tgt not in ARMS: e = f'target must be an arm, got {tgt}'
            else: out = dict(do='go', dest=tgt, speed=ex.get('speed') if ex.get('speed') in ('slow', 'fast') else 'slow')
        elif t == 'RECEIVE':
            if tgt not in CARRIERS and tgt != other_arm(r): e = f'you cannot receive from {tgt}'
            else: have.add(item)
        elif t in ('LOCAL', 'PASS'):
            force = ex.get('force')
            if item not in have: e = f'{item} is not within your reach and you did not RECEIVE it'
            elif not isinstance(force, (int, float)): e = 'exec.force must be a number'
            elif t == 'LOCAL' and known[item] not in F[r]['baskets']: e = f'you do not reach a {known[item]} basket, so you cannot sort {item} yourself'
            elif t == 'LOCAL': out = dict(do='sort', item=item, force=force)
            elif tgt in CARRIERS: out = dict(do='load', item=item, force=force, carrier=tgt)
            elif tgt == other_arm(r): out = dict(do='handover', item=item, force=force)
            else: e = f'you cannot pass directly to {tgt}; use a carrier or the other arm in your room'
        else:
            e = f'unknown type {t}'
        if e:
            errs.append(f'step {i}: {e}'); continue
        steps.append(dict(agent=r, type=t, item=item, target=None if t == 'LOCAL' else tgt,
                          action=str(s.get('action', ''))[:80], serves=str(s.get('serves', ''))[:60],
                          exec=out, origin='local', status='active'))
    return steps, errs


def stage2(ep, offers, obs, F, experiences=None, prov=None):
    experiences, known = experiences or {}, {n: o['color'] for n, o in ep.env.objects.items()}
    def job(r, extra=''):
        o = offers[r]
        return (f"Task for the whole team: {TASK}\n\n{ROSTER}\n\n{CARRIER_RULES if r in CARRIERS else ARM_RULES}\n\n"
                f"{PLAN_CARRIER if r in CARRIERS else PLAN_ARM}",
                f"{obs[r]}\n\nYour offer: cannot {o.get('cannot_do', [])}; needs {o.get('need_from_others', [])}; "
                f"intends {o.get('intends', [])}\n\nOffers of the other robots:\n{offers_text(offers, r)}"
                f"{exp_text(experiences.get(r))}{extra}\n\nWrite your plan.")
    raw = dict(zip(ROBOTS, llm.chat_many([job(r) for r in ROBOTS])))
    plans = {r: check_plan(r, raw[r], F, known) for r in ROBOTS}
    redo = [r for r in ROBOTS if plans[r][1]]
    if redo:                                              # 형식 오류는 1회만 스스로 수정
        fixed = llm.chat_many([job(r, "\n\nYour previous plan had format errors:\n- " + "\n- ".join(plans[r][1]) +
                                   "\nRewrite the whole plan without these errors.") for r in redo])
        for r, x in zip(redo, fixed):
            plans[r] = check_plan(r, x, F, known)
    nodes = []
    for r in ROBOTS:
        for s in plans[r][0]:
            add_node(nodes, s)
        if prov is not None and plans[r][1]:
            prov.append(dict(stage=2, agent=r, excluded=plans[r][1]))
    return nodes


def add_node(nodes, s):
    s['id'] = f"{s['agent']}_s{sum(1 for n in nodes if n['agent'] == s['agent'])}"
    s['order'] = len(nodes)
    nodes.append(s)
    return s


# ============================================================ Stage 3: Edge Proposal
def match(nodes, edges):
    """PASS와 RECEIVE가 서로를 지목하고 물체가 같으면 양쪽 동의(mutual)로 엣지 생성"""
    used = {e['src'] for e in edges} | {e['dst'] for e in edges}
    for p in nodes:
        if p['type'] != 'PASS' or p['status'] != 'active' or p['id'] in used: continue
        for q in nodes:
            if (q['type'] == 'RECEIVE' and q['status'] == 'active' and q['id'] not in used and q['agent'] == p['target']
                    and q['target'] == p['agent'] and q['item'] == p['item']):
                edges.append(dict(id=f'e{len(edges)}', src=p['id'], dst=q['id'], label='mutual', status='active'))
                used |= {p['id'], q['id']}
                break
    return used


RESPOND_ARM = """Other robots made proposals that involve you. Answer every proposal.
- A robot wants to PASS an object to you: YES means you take it. Give "force" (your grip force) and "then":
  "sort" (you put it into a basket you reach) or "handover" (you give it to the other arm in your room).
- A robot wants to RECEIVE an object from you: YES means you give it. Give "force".
A carrier does not need to be next to you now: after you say YES it drives next to you before the transfer.
Say NO if you cannot do it or it does not help the task, with a short reason.
Reply with JSON: {"answers":[{"id":"...","answer":"YES|NO","reason":"short","force":N,"then":"sort|handover"}]}"""
RESPOND_CARRIER = """Other robots made proposals that involve you. Answer every proposal.
- An arm wants to PASS an object to you: YES means you drive next to it to be loaded. Give "speed" and "pass_to":
  the arm you will bring the object to (an arm that reaches a basket of the object's color, see the offers).
- An arm wants to RECEIVE an object from you: YES means you drive next to it. Give "speed".
Say NO if you cannot do it (for example your tray would be over capacity), with a short reason.
Reply with JSON: {"answers":[{"id":"...","answer":"YES|NO","reason":"short","speed":"slow|fast","pass_to":"arm name or null"}]}"""


def stage3(ep, nodes, offers, obs, F, experiences=None, prov=None):
    experiences, edges = experiences or {}, []
    byid = lambda i: next(n for n in nodes if n['id'] == i)
    for _ in range(2):                                    # 응답으로 새 제안이 생기면 한 번 더
        used = match(nodes, edges)
        todo = [n for n in nodes if n['type'] in ('PASS', 'RECEIVE') and n['status'] == 'active'
                and n['id'] not in used and not n.get('asked') and n['target'] in ROBOTS]
        if not todo: break
        who = sorted({n['target'] for n in todo}, key=ROBOTS.index)
        jobs = []
        for r in who:
            lines = []
            for n in [x for x in todo if x['target'] == r]:
                verb = 'wants to PASS' if n['type'] == 'PASS' else 'wants to RECEIVE'
                lines.append(f"- {n['id']}: {n['agent']} {verb} {ep._desc(n['item'])} "
                             f"{'to' if n['type'] == 'PASS' else 'from'} you")
            jobs.append((f"Task for the whole team: {TASK}\n\n{ROSTER}\n\n{CARRIER_RULES if r in CARRIERS else ARM_RULES}\n\n"
                         f"{RESPOND_CARRIER if r in CARRIERS else RESPOND_ARM}",
                         f"{obs[r]}\n\nOffers of the other robots:\n{offers_text(offers, r)}"
                         f"{exp_text(experiences.get(r))}\n\nProposals:\n" + '\n'.join(lines)))
        for n in todo: n['asked'] = True
        for r, ans in zip(who, llm.chat_many(jobs)):
            lst = ans.get('answers') if isinstance(ans, dict) else None
            for a in lst if isinstance(lst, list) else []:
                if not isinstance(a, dict): continue
                n = next((x for x in todo if x['id'] == a.get('id') and x['target'] == r), None)
                if n is None: continue
                yes = str(a.get('answer', '')).upper().startswith('Y')
                if prov is not None:
                    prov.append(dict(stage=3, agent=r, proposal=n['id'], answer='YES' if yes else 'NO', reason=str(a.get('reason', ''))[:100]))
                if not yes:
                    n['no'] = str(a.get('reason', ''))[:100]; continue
                item, other = n['item'], n['agent']
                base = dict(agent=r, item=item, target=other, serves=f"accepted {n['id']}", origin='accept', status='active')
                speed = a.get('speed') if a.get('speed') in ('slow', 'fast') else 'slow'
                force = a.get('force') if isinstance(a.get('force'), (int, float)) else None
                if r in ARMS and force is None:
                    n['no'] = 'answer had no grip force'; continue
                if n['type'] == 'PASS' and r in ARMS and not (a.get('then') == 'handover' and other != other_arm(r)) \
                        and ep.env.objects[item]['color'] not in F[r]['baskets']:
                    n['no'] = f'{r} does not reach a basket of that color'
                    if prov is not None: prov.append(dict(stage=3.1, agent=r, proposal=n['id'], rejected='receiver cannot reach the basket'))
                    continue
                if n['type'] == 'PASS':                   # 내가 받는 쪽
                    if r in CARRIERS:
                        add_node(nodes, dict(base, type='RECEIVE', action=f'go to {other} to be loaded with {item}',
                                             exec=dict(do='go', dest=other, speed=speed)))
                        dest = a.get('pass_to')
                        if dest in ARMS and dest != other:
                            add_node(nodes, dict(base, type='PASS', target=dest, action=f'bring {item} to {dest}',
                                                 exec=dict(do='go', dest=dest, speed=speed)))
                    else:
                        add_node(nodes, dict(base, type='RECEIVE', action=f'receive {item} from {other}', exec=None))
                        if a.get('then') == 'handover' and other != other_arm(r):
                            add_node(nodes, dict(base, type='PASS', target=other_arm(r), action=f'hand {item} over',
                                                 exec=dict(do='handover', item=item, force=force)))
                        else:
                            add_node(nodes, dict(base, type='LOCAL', target=None, action=f'sort {item}',
                                                 exec=dict(do='sort', item=item, force=force)))
                else:                                     # 내가 주는 쪽
                    if r in CARRIERS:
                        ex = dict(do='go', dest=other, speed=speed)
                    elif other in CARRIERS:
                        ex = dict(do='load', item=item, force=force, carrier=other)
                    elif other == other_arm(r):
                        ex = dict(do='handover', item=item, force=force)
                    else:
                        n['no'] = 'arms in different rooms cannot pass directly'; continue
                    add_node(nodes, dict(base, type='PASS', action=f'give {item} to {other}', exec=ex))
    match(nodes, edges)
    return edges


# ============================================================ Stage 4: Graph Alignment
GRAPH = """You align plans that the robots already proposed. You are NOT an assigner: never create new steps and never
give work to a robot that did not propose or accept it. You may only edit the graph with these operations:
- DROP: remove a step that is duplicate, unnecessary, or infeasible given the offers
  (examples: two robots plan to handle the same object; a step contradicts the robot's own offer).
- ORDER: add "before -> after" between steps of two DIFFERENT robots when one must happen first.
If something is unclear, do not edit it.
Then judge, for every robot goal ("intends"), whether the remaining steps cover it.
Reply with JSON: {"edits":[{"op":"DROP","node":"id","rationale":"short"},{"op":"ORDER","before":"id","after":"id","rationale":"short"}],
"coverage":[{"agent":"name","goal":"text","status":"covered|partial|uncovered","evidence":["step ids"]}]}"""


GRAPH_NOTE = """How to read the steps:
- LOCAL: the robot sorts the object into a basket itself.
- PASS: the robot gives the object to "target". RECEIVE: the robot takes the object from "target".
- For a carrier, RECEIVE and PASS both mean driving next to the target arm. A carrier never sorts; it only transports.
  The carrier arrives BEFORE the arm loads or unloads its tray.
- A transfer edge means both robots already agreed on that transfer. Steps on a transfer edge cannot be dropped."""


def active(nodes):
    return [n for n in nodes if n['status'] == 'active']


def closure(nodes, edges, F, prov):
    """미해결이거나 DROP된 step에 의존하는 step을 연쇄 정리"""
    byid = {n['id']: n for n in nodes}
    def drop(n, why):
        n['status'] = 'dropped'; prov.append(dict(stage=4.4, node=n['id'], reason=why))
    changed = True
    while changed:
        changed = False
        for e in edges:
            if e['status'] == 'active' and (byid[e['src']]['status'] != 'active' or byid[e['dst']]['status'] != 'active'):
                e['status'] = 'dropped'; changed = True
        linked = {e['src'] for e in edges if e['status'] == 'active'} | {e['dst'] for e in edges if e['status'] == 'active'}
        for n in active(nodes):
            mine = [m for m in active(nodes) if m['agent'] == n['agent']]
            before = [m for m in mine if m['order'] < n['order']]
            after = [m for m in mine if m['order'] > n['order']]
            got = n['item'] in F[n['agent']]['items'] or any(m['type'] == 'RECEIVE' and m['item'] == n['item'] for m in before)
            if n['type'] in ('LOCAL', 'PASS') and any(m['item'] == n['item'] and m['type'] in ('LOCAL', 'PASS') for m in before):
                drop(n, 'duplicate of own step'); changed = True
            elif n['type'] in ('PASS', 'RECEIVE') and n['id'] not in linked:
                drop(n, 'no agreed partner'); changed = True
            elif n['type'] in ('LOCAL', 'PASS') and not got:
                drop(n, 'object never arrives'); changed = True
            elif n['type'] == 'RECEIVE' and n['agent'] in ARMS and not any(m['item'] == n['item'] and m['type'] != 'RECEIVE' for m in after):
                drop(n, 'received object is never used'); changed = True


def schedule(nodes, edges, extra, prov):
    """선후관계로 위상 정렬. 반환: 실행 순서대로의 step 목록"""
    act = active(nodes)
    byid = {n['id']: n for n in act}
    pre = {n['id']: set() for n in act}
    def nxt(n, same_item=False):
        later = [m for m in act if m['agent'] == n['agent'] and m['order'] > n['order']
                 and (not same_item or (m['item'] == n['item'] and m['type'] != 'RECEIVE'))]
        return min(later, key=lambda m: m['order']) if later else None
    for r in ROBOTS:                                      # 로봇 내부 순서
        seq = sorted([n for n in act if n['agent'] == r], key=lambda n: n['order'])
        for a, b in zip(seq, seq[1:]): pre[b['id']].add(a['id'])
    for e in edges:                                       # 전달 엣지
        if e['status'] != 'active': continue
        p, q = byid[e['src']], byid[e['dst']]
        if q['agent'] in CARRIERS:                        # 팔 -> 운반: 운반이 먼저 도착, 실은 뒤에 출발
            pre[p['id']].add(q['id'])
            if nxt(q): pre[nxt(q)['id']].add(p['id'])
        elif p['agent'] in CARRIERS:                      # 운반 -> 팔: 도착 후 받음, 내린 뒤에 출발
            pre[q['id']].add(p['id'])
            use = nxt(q, same_item=True)
            if use and nxt(p): pre[nxt(p)['id']].add(use['id'])
        else:                                             # 팔 -> 팔
            pre[q['id']].add(p['id'])
    def ahead(x, y):                                      # x가 이미 y보다 앞서야 하면 True
        seen, todo = set(), [y]
        while todo:
            for p in pre[todo.pop()]:
                if p == x: return True
                if p not in seen: seen.add(p); todo.append(p)
        return False
    for b, a in extra:                                    # ORDER 편집
        if b in pre and a in pre and not ahead(a, b): pre[a].add(b)
    out, left = [], dict(pre)
    while left:
        ready = [i for i, ps in left.items() if not (ps & set(left))]
        if not ready:
            for i in left: byid[i]['status'] = 'dropped'; prov.append(dict(stage=4.5, node=i, reason='cycle'))
            break
        i = min(ready, key=lambda i: byid[i]['order'])
        out.append(byid[i]); del left[i]
    return out


def stage4(ep, nodes, edges, offers, F, prov, exp=None):
    lines = [f"{n['id']} | {n['agent']} | {n['type']} | {ep._desc(n['item'])} | target={n['target']} | exec={n['exec']}"
             + (f" | answered NO: {n['no']}" if n.get('no') else '') for n in active(nodes)]
    elines = [f"{e['id']}: {e['src']} -> {e['dst']} (agreed by both)" for e in edges]
    olines = [f"- {r}: has [{'; '.join(offers[r].get('has_items', []))}]; reaches baskets {offers[r].get('baskets', [])}; "
              f"cannot {offers[r].get('cannot_do', [])}; intends {offers[r].get('intends', [])}" for r in ROBOTS]
    ans = llm.chat(f"Task for the whole team: {TASK}\n\n{ROSTER}\n\n{ARM_RULES}\n\n{CARRIER_RULES}\n\n{GRAPH_NOTE}\n\n{GRAPH}",
                   "Offers:\n" + '\n'.join(olines) + "\n\nSteps:\n" + ('\n'.join(lines) or '(none)') +
                   "\n\nTransfer edges:\n" + ('\n'.join(elines) or '(none)') + exp_text(exp)) if active(nodes) else {}
    byid = {n['id']: n for n in nodes}
    extra = []
    agreed = {x for e in edges if e['status'] == 'active' for x in (e['src'], e['dst'])}
    for ed in ans.get('edits', []) if isinstance(ans.get('edits'), list) else []:   # 구조 검사 후 적용
        if not isinstance(ed, dict): continue
        op, why = ed.get('op'), str(ed.get('rationale', ''))[:100]
        if op == 'DROP' and byid.get(ed.get('node'), {}).get('status') == 'active' and ed.get('node') not in agreed:
            byid[ed['node']]['status'] = 'dropped'
            prov.append(dict(stage=4.2, edit='DROP', node=ed['node'], rationale=why, applied=True))
        elif op == 'ORDER' and ed.get('before') in byid and ed.get('after') in byid \
                and byid[ed['before']]['agent'] != byid[ed['after']]['agent']:
            extra.append((ed['before'], ed['after']))
            prov.append(dict(stage=4.2, edit='ORDER', before=ed['before'], after=ed['after'], rationale=why, applied=True))
        else:
            prov.append(dict(stage=4.3, rejected=ed, reason='structurally inadmissible'))
    closure(nodes, edges, F, prov)
    order = schedule(nodes, edges, extra, prov)
    if any(n['status'] != 'active' for n in order):       # 사이클로 정리된 경우 다시
        closure(nodes, edges, F, prov)
        order = schedule(nodes, edges, [], prov)
    keep = []                                             # 라운드 상한: 앞에서부터 물체 ROUND_ITEMS개
    for n in order:
        if n['item'] not in keep and len(keep) < ROUND_ITEMS: keep.append(n['item'])
    plan = [dict(id=n['id'], agent=n['agent'], type=n['type'], item=n['item'], exec=n['exec'])
            for n in order if n['item'] in keep and n['exec']]
    return plan, ans.get('coverage', []) if isinstance(ans, dict) else []


def negotiate(ep, experiences=None):
    """한 라운드의 협상. 반환: dict(plan, offers, nodes, edges, coverage, prov)"""
    prov = []
    offers, errs, obs, F = stage1(ep, experiences)
    nodes = stage2(ep, offers, obs, F, experiences, prov)
    edges = stage3(ep, nodes, offers, obs, F, experiences, prov)
    plan, coverage = stage4(ep, nodes, edges, offers, F, prov, (experiences or {}).get('_graph'))
    return dict(plan=plan, offers=offers, nodes=nodes, edges=edges, coverage=coverage, prov=prov, facts=F)


if __name__ == '__main__':
    import sys
    from sim_env import SimEnv
    from skills import Skills
    from episode import Episode
    sk = Skills(SimEnv()); sk.verbose = False
    for seed in [int(x) for x in sys.argv[1:]] or [103]:
        ep, t0 = Episode(sk, seed), time.time()
        print(f"===== seed {seed} =====")
        for rnd in range(8):
            if ep.finished(): break
            ep.rounds += 1
            res = negotiate(ep)
            print(f"\n--- 라운드 {rnd + 1}: 남은 물체 {len(ep.pending())} | 제안된 step {len(res['nodes'])} | "
                  f"엣지 {len(res['edges'])} | 실행할 step {len(res['plan'])}")
            for s in res['plan']:
                print(f"   {s['id']:14s} {s['type']:8s} {s['exec']}")
            dropped = [(p.get('node'), p.get('reason') or p.get('rationale')) for p in res['prov'] if p.get('node')]
            if dropped: print('   정리된 step:', dropped)
            if not res['plan']:
                print('   실행할 계획 없음'); continue
            fb = ep.execute(res['plan'])
            for f in fb:
                if not f['ok']: print('   실패:', {k: f.get(k) for k in ('id', 'fail', 'why', 'max_force', 'lost')})
            if fb and not fb[-1]['ok']: ep.reneg += 1
        print(f"\n결과 {ep.score()} | {time.time() - t0:.0f}초 | LLM {llm.STATS}")
