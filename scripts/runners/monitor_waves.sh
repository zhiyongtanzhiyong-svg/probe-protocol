#!/bin/bash
# Blocking monitor: exits when a state change happens (new K-section, DONE, error) or on timeout.
# Emits a compact status line on every poll; final block emits "STATE_CHANGE" or "TIMEOUT".
cd "$(dirname "$0")/../.." || exit 9
A=logs/p02_chainA_20261213.log
B=logs/p02_chainB_20261213.log
TO=${1:-3300}
snap() { # per-log: "<last section> <mtime> <alive?>"
  local f=$1
  local sec; sec=$(tr '\r' '\n' < "$f" 2>/dev/null | grep -E "^=====" | tail -1)
  echo "$sec | $(stat -c %y "$f" 2>/dev/null | cut -d. -f1) | $(tail -c 400 "$f" | tr '\r' '\n' | tail -1 | cut -c1-60)"
}
# NB: [A]/[B] are regex char classes — match the target cmdline but NOT this script's own
# text (which contains the brackets), avoiding the self-kill/self-match footgun.
pa=$(pgrep -f "run_p02_chain[A]_gpu" | head -1)
pb=$(pgrep -f "run_p02_chain[B]_gpu" | head -1)
startA=$(stat -c %Y "$A" 2>/dev/null); startB=$(stat -c %Y "$B" 2>/dev/null)
end=$(( $(date +%s) + TO ))
while :; do
  now=$(date +%s)
  [ $now -ge $end ] && break
  # state-change checks
  if grep -q "CHAIN_A_DONE\|CHAIN_B_DONE" "$A" "$B" 2>/dev/null; then echo "STATE_CHANGE: DONE marker"; break; fi
  if grep -qE "Traceback|ERROR: " "$A" "$B" 2>/dev/null; then echo "STATE_CHANGE: ERROR in log"; break; fi
  if ! pgrep -f "run_p02_chain[A]_gpu" >/dev/null; then echo "STATE_CHANGE: chainA process GONE (no DONE marker)"; break; fi
  if ! pgrep -f "run_p02_chain[B]_gpu" >/dev/null; then echo "STATE_CHANGE: chainB process GONE (no DONE marker)"; break; fi
  # new arm section started?
  if [ "$(tr '\r' '\n' < "$A" | grep -cE "^=====")" != "${cntA:-x}" ] || [ "$(tr '\r' '\n' < "$B" | grep -cE "^=====")" != "${cntB:-x}" ]; then
    cntA=$(tr '\r' '\n' < "$A" | grep -cE "^====="); cntB=$(tr '\r' '\n' < "$B" | grep -cE "^=====")
  fi
  # log stalled > 40 min while process alive?
  mta=$(stat -c %Y "$A"); mtb=$(stat -c %Y "$B")
  if [ $(( now - mta )) -gt 2400 ] || [ $(( now - mtb )) -gt 2400 ]; then echo "STATE_CHANGE: log stalled >40min"; break; fi
  # new JSON landed?
  newj=$(ls -t data/*_kshot_k*.json 2>/dev/null | grep -v canary | head -1)
  [ "${newj%%.*}" != "${lastj:-x}" ] && lastj=$(basename ${newj%%.*})
  echo "[poll $(date +%H:%M:%S)] A: $(snap $A)  B: $(snap $B)  new_json=${lastj:-none}"
  sleep 300
done
echo "===MONITOR_END==="
