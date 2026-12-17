#!/bin/bash
# G2D pilot stage 1: branch + fusion training, seeds 101/202/303.
# Resume-safe: a run counts as done only when its manifest.json
# exists; a partial directory (killed mid-run) is preserved under
# a -failed-interrupted name and the run is redone cleanly.
set -u
cd ~/workspace/jepa-pch-g2d
BIN=./jepa_pch
CFG=configs/pilot_g2.conf
mkdir -p results/pilot/branches results/pilot/arms results/pilot/controls
exec >> results/campaign-pilot-train.log 2>&1
run() { echo "=== $(date +%H:%M:%S) $*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
fresh() { # outdir: 0 = needs run, 1 = already complete
  if [ -f "$1/manifest.json" ]; then return 1; fi
  if [ -d "$1" ]; then mv "$1" "$1-failed-interrupted"; fi
  return 0
}
B() { echo results/pilot/branches/$1-s$2${3:-}; }
A() { echo results/pilot/arms/$1-s$2-$3; }

for s in 101 202 303; do
  for b in S-L S-R C-0 C-1 U-0 U-1 S-F C-F C-1L; do
    out=$(B $b $s)
    if fresh "$out"; then
      run $BIN train-branch --config $CFG --branch $b \
          --seed $s --out "$out"
    fi
  done
  for b in S-L C-1; do
    out=$(B $b $s -rand)
    if fresh "$out"; then
      run $BIN train-branch --config $CFG --branch $b \
          --seed $s --steps 0 --out "$out"
    fi
  done
  fus() { # arm kind suffix bl br [dropout]
    out=$(A $1 $s $2)$3
    if fresh "$out"; then
      run $BIN train-fusion --config $CFG --arm $1 \
          --kind $2 --seed $s --steps 2000 ${6:+--dropout $6} \
          --bl "$4" --br "$5" --out "$out"
    fi
  }
  fus D3 attn ""  "$(B S-L $s)" "$(B S-R $s)"
  fus D4 attn ""  "$(B C-0 $s)" "$(B C-1 $s)"
  fus D5 attn ""  "$(B S-L $s)" "$(B C-1 $s)"
  fus D6 attn ""  "$(B S-L $s)" "$(B S-R $s)"
  fus D7 attn ""  "$(B C-0 $s)" "$(B C-1 $s)"
  fus D8 attn ""  "$(B S-L $s)" "$(B C-1 $s)"
  fus D9 attn ""  "$(B C-0 $s)" "$(B S-R $s)"
  fus D10 attn "" "$(B U-0 $s)" "$(B U-1 $s)"
  fus D6 concat "" "$(B S-L $s)" "$(B S-R $s)"
  fus D7 concat "" "$(B C-0 $s)" "$(B C-1 $s)"
  fus D8 concat "" "$(B S-L $s)" "$(B C-1 $s)"
  fus D8 attn "-do" "$(B S-L $s)" "$(B C-1 $s)" 0.15
  fus D8 attn "-rand" "$(B S-L $s -rand)" "$(B C-1 $s -rand)"
  fus D8 attn "-ord" "$(B S-L $s)" "$(B C-1L $s)"
done
echo "PILOT TRAIN STAGE DONE $(date +%H:%M:%S)"
