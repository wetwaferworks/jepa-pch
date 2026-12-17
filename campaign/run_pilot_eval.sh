#!/bin/bash
# G2D pilot stage 2: evaluations + D8 control battery + bootstrap.
# Runs after run_pilot_train.sh completes. Resume-safe: an eval
# counts as done only when eval_val.json exists in its out dir.
set -u
cd ~/workspace/jepa-pch-g2d
BIN=./jepa_pch
CFG=configs/pilot_g2.conf
G2B1=~/workspace/jepa-pch/results/pilot
exec >> results/campaign-pilot-eval.log 2>&1
run() { echo "=== $(date +%H:%M:%S) $*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
B() { echo results/pilot/branches/$1-s$2${3:-}; }
A() { echo results/pilot/arms/$1-s$2-$3; }
C() { echo results/pilot/controls/$1; }

evdual() { # arm kind seed fusiondir bl br outdir control
  [ -f "$7/eval_val.json" ] || run $BIN evaluate-g2d --config $CFG \
      --arm $1 --kind $2 --seed $3 --control $8 \
      --bl "$5" --br "$6" --fusion "$4" --split val --out "$7"
}
evsingle() { # arm seed bldir outdir
  [ -f "$4/eval_val.json" ] || run $BIN evaluate-g2d --config $CFG \
      --arm $1 --kind none --seed $2 --control correct \
      --bl "$3" --split val --out "$4"
}

for s in 101 202 303; do
  evsingle D0 $s "$G2B1/B1-s$s" "results/pilot/arms/D0-s$s-eval"
  evsingle D1 $s "$(B S-F $s)" "results/pilot/arms/D1-s$s-eval"
  evsingle D2 $s "$(B C-F $s)" "results/pilot/arms/D2-s$s-eval"
  evdual D3 attn $s "$(A D3 $s attn)" "$(B S-L $s)" "$(B S-R $s)" "$(A D3 $s attn)" correct
  evdual D4 attn $s "$(A D4 $s attn)" "$(B C-0 $s)" "$(B C-1 $s)" "$(A D4 $s attn)" correct
  evdual D5 attn $s "$(A D5 $s attn)" "$(B S-L $s)" "$(B C-1 $s)" "$(A D5 $s attn)" correct
  evdual D6 attn $s "$(A D6 $s attn)" "$(B S-L $s)" "$(B S-R $s)" "$(A D6 $s attn)" correct
  evdual D7 attn $s "$(A D7 $s attn)" "$(B C-0 $s)" "$(B C-1 $s)" "$(A D7 $s attn)" correct
  evdual D8 attn $s "$(A D8 $s attn)" "$(B S-L $s)" "$(B C-1 $s)" "$(A D8 $s attn)" correct
  evdual D9 attn $s "$(A D9 $s attn)" "$(B C-0 $s)" "$(B S-R $s)" "$(A D9 $s attn)" correct
  evdual D10 attn $s "$(A D10 $s attn)" "$(B U-0 $s)" "$(B U-1 $s)" "$(A D10 $s attn)" correct
  evdual D6 concat $s "$(A D6 $s concat)" "$(B S-L $s)" "$(B S-R $s)" "$(A D6 $s concat)" correct
  evdual D7 concat $s "$(A D7 $s concat)" "$(B C-0 $s)" "$(B C-1 $s)" "$(A D7 $s concat)" correct
  evdual D8 concat $s "$(A D8 $s concat)" "$(B S-L $s)" "$(B C-1 $s)" "$(A D8 $s concat)" correct
  evdual D8 attn $s "$(A D8 $s attn)-do" "$(B S-L $s)" "$(B C-1 $s)" "$(A D8 $s attn)-do" correct
  evdual D8 attn $s "$(A D8 $s attn)-rand" "$(B S-L $s -rand)" "$(B C-1 $s -rand)" "$(A D8 $s attn)-rand" correct
  evdual D8 attn $s "$(A D8 $s attn)-ord" "$(B S-L $s)" "$(B C-1L $s)" "$(A D8 $s attn)-ord" correct
  for c in shuffle wrongscene drop-l drop-r zero-l zero-r swap replace-l replace-r; do
    evdual D8 attn $s "$(A D8 $s attn)" "$(B S-L $s)" "$(B C-1 $s)" \
        "$(C D8-s$s-$c)" $c
  done
  for c in drop-l drop-r zero-l zero-r swap replace-l replace-r; do
    evdual D8 attn $s "$(A D8 $s attn)-do" "$(B S-L $s)" "$(B C-1 $s)" \
        "$(C D8-s$s-do-$c)" $c
  done
done

[ -f results/pilot/bootstrap-d8-vs-d6d7.json ] || run $BIN g2d-bootstrap \
  --d6 "$(A D6 101 attn),$(A D6 202 attn),$(A D6 303 attn)" \
  --d7 "$(A D7 101 attn),$(A D7 202 attn),$(A D7 303 attn)" \
  --d8 "$(A D8 101 attn),$(A D8 202 attn),$(A D8 303 attn)" \
  --out results/pilot/bootstrap-d8-vs-d6d7.json
echo "PILOT EVAL STAGE DONE $(date +%H:%M:%S)"
