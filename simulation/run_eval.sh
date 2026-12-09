#!/bin/bash
cd ~/cda-nal/simulation
sleep $(( $(date -d "22:00" +%s) - $(date +%s) ))
pkill -f "^python mappo.py --mode train"; sleep 10
mkdir -p runs5/eval
cp runs5/mappo/w0/memory.json runs5/eval/mem.json; cp runs5/mappo/policy.pt runs5/eval/policy.pt
M="--mem runs5/eval/mem.json --policy runs5/eval/policy.pt"
A=5000-5034; B=5035-5069
ev() { python mappo.py --mode eval --select $1 --seeds $2 --out runs5/eval/$1 $M; }
nl() { python nal.py --cond $1 --seeds $2 --out runs5/eval/$1; }
( ev mappo $A; ev rand $A; nl base $A; ev rule $B; nl fb $B ) > eval0.log 2>&1 &
( export OLLAMA_URL=http://localhost:11435/api/chat; ev rule $A; nl fb $A; ev mappo $B; ev rand $B; nl base $B ) > eval1.log 2>&1 &
wait
