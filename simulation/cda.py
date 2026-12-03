import re, time
from llm import chat_many, STATS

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

OFFER_SCHEMA = """Reply with one JSON object with exactly these keys:
"capability": one sentence about what you are,
"can_do": list of short strings, the actions you can perform,
"cannot_do": list of short strings, each with the reason,
"has_items": list of object ids you can reach right now (only ids that appear in your observation),
"baskets": list of basket colors you can reach (empty list for a carrier),
"need_from_others": list of short strings, what you need another robot to do (function, not a robot name),
"intends": list of short strings, the sub-goals you want to achieve this round"""

def offer_prompt(robot, obs, experiences=''):
    rules = CARRIER_RULES if robot in ('big', 'small') else ARM_RULES
    system = f"Task for the whole team: {TASK}\n\n{ROSTER}\n\n{rules}\n\n{OFFER_SCHEMA}"
    user = obs + (f"\n\nRelevant past experience:\n{experiences}" if experiences else '') + \
        "\n\nDeclare your offer for this round."
    return system, user

OFFER_KEYS = ('capability', 'can_do', 'cannot_do', 'has_items', 'baskets', 'need_from_others', 'intends')

def check_offer(offer, obs):
    """형식만 검사 (뼈대 문서의 룰): 키, 타입, 관측에 없는 물체 id"""
    errs = []
    if '_error' in offer: return ['llm error: ' + offer['_error']]
    for k in OFFER_KEYS:
        if k not in offer: errs.append(f'missing {k}')
        elif k != 'capability' and not isinstance(offer[k], list): errs.append(f'{k} is not a list')
    seen = set(re.findall(r'obj\d+', obs))
    for it in offer.get('has_items', []) if isinstance(offer.get('has_items'), list) else []:
        if it not in seen: errs.append(f'unknown item {it}')
    return errs

def stage1(ep, robots, experiences=None):
    obs = {r: ep.observe(r) for r in robots}
    jobs = [offer_prompt(r, obs[r], (experiences or {}).get(r, '')) for r in robots]
    offers = dict(zip(robots, chat_many(jobs)))
    return offers, {r: check_offer(offers[r], obs[r]) for r in robots}, obs


if __name__ == '__main__':
    import json
    from sim_env import SimEnv
    from skills import Skills
    from episode import Episode
    sk = Skills(SimEnv()); sk.verbose = False
    robots = ['precise1', 'strong1', 'precise2', 'strong2', 'big', 'small']
    bad, total, t0 = 0, 0, time.time()
    for seed in (101, 102, 103):
        ep = Episode(sk, seed)
        offers, errs, obs = stage1(ep, robots)
        for r in robots:
            total += 1; bad += bool(errs[r])
            if errs[r]: print(f'seed{seed} {r} 형식 오류:', errs[r])
        if seed == 101:
            for r in ('strong2', 'big'):
                print(f'\n=== {r} 관측 ===\n{obs[r]}\n=== {r} Offer ===\n{json.dumps(offers[r], indent=1, ensure_ascii=False)}')
    print(f'\n형식 통과 {total - bad}/{total} | {time.time() - t0:.0f}초 | {STATS}')
