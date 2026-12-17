#!/bin/bash
# G2D pilot per-seed worker: branches then fusions for one seed,
# confirmatory arms (D6/D7/D8) first. Resume-safe (manifest-gated;
# partial dirs preserved as -failed-interrupted).
# Usage: run_pilot_seed.sh <seed>
set -u
s=$1
cd ~/workspace/jepa-pch-g2d
BIN=./jepa_pch
CFG=configs/pilot_g2.conf
mkdir -p results/pilot/branches results/pilot/arms results/pilot/controls
exec >> results/campaign-pilot-train-s$s.log 2>&1
run() { echo "=== $(date +%H:%M:%S) $*"; "$@" || { echo "FAILED: $*"; exit 1; }; }
fresh() {
  if [ -f "$1/manifest.json" ]; then return 1; fi
  # a dir holding resume_state.bin is re-entered: the trainer
  # resumes bit-identically from its last periodic save
  if [ -f "$1/resume_state.bin" ]; then return 0; fi
  if [ -d "$1" ]; then mv "$1" "$1-failed-interrupted"; fi
  return 0
}
B() { echo results/pilot/branches/$1-s$s${2:-}; }
A() { echo results/pilot/arms/$1-s$s-$2; }

for b in S-L S-R C-0 C-1 U-0 U-1 S-F C-F C-1L; do
  out=$(B $b)
  if fresh "$out"; then
    run $BIN train-branch --config $CFG --branch $b --seed $s --out "$out"
  fi
done
for b in S-L C-1; do
  out=$(B $b -rand)
  if fresh "$out"; then
    run $BIN train-branch --config $CFG --branch $b --seed $s \
        --steps 0 --out "$out"
  fi
done
fus() { # arm kind suffix bl br [dropout]
  out=$(A $1 $2)$3
  if fresh "$out"; then
    run $BIN train-fusion --config $CFG --arm $1 --kind $2 --seed $s \
        --steps 2000 ${6:+--dropout $6} --bl "$4" --br "$5" --out "$out"
  fi
}
fus D6 attn ""  "$(B S-L)" "$(B S-R)"
fus D7 attn ""  "$(B C-0)" "$(B C-1)"
fus D8 attn ""  "$(B S-L)" "$(B C-1)"
fus D3 attn ""  "$(B S-L)" "$(B S-R)"
fus D4 attn ""  "$(B C-0)" "$(B C-1)"
fus D5 attn ""  "$(B S-L)" "$(B C-1)"
fus D9 attn ""  "$(B C-0)" "$(B S-R)"
fus D10 attn "" "$(B U-0)" "$(B U-1)"
fus D6 concat "" "$(B S-L)" "$(B S-R)"
fus D7 concat "" "$(B C-0)" "$(B C-1)"
fus D8 concat "" "$(B S-L)" "$(B C-1)"
fus D8 attn "-do" "$(B S-L)" "$(B C-1)" 0.15
fus D8 attn "-rand" "$(B S-L -rand)" "$(B C-1 -rand)"
fus D8 attn "-ord" "$(B S-L)" "$(B C-1L)"
echo "SEED $s TRAIN DONE $(date +%H:%M:%S)"
