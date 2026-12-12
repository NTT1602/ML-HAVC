#!/bin/bash
# Waits for chapter 7 seed 0 (run_ch7.sh), applies the pre-registered rule (decide.py), launches the follow-up.
cd "c:/Users/admin/Documents/sb2026/reference/sb26-stop-heating"
PY=/c/Users/admin/Documents/sb2026/.venv/Scripts/python.exe
D=runs/rlstudy/ch7_hbdknobs
LOG=$D/night_followup.log
echo "[follow] waiting for chapter 7 seed 0 ($(date +%H:%M))" >> $LOG
until grep -q "ALL DONE\|training FAILED" $D/run_ch7.log; do sleep 60; done
if grep -q "training FAILED" $D/run_ch7.log; then echo "[follow] chapter 7 training failed; nothing launched" >> $LOG; exit 1; fi
choice=$($PY $D/decide.py $D/sac_s0 | tr -d '\r')
echo "[follow] verdict: $(cat $D/sac_s0/verdict.json | tr -d '\n') -> $choice ($(date +%H:%M))" >> $LOG
if [ "$choice" = "seed1" ]; then
  RUN=$D/sac_s1
  $PY -u -m rlstudy.train_sb3 --base hbd --algo sac --steps 8000 --n-envs 2 --seed 1 --ckpts 4 --out $RUN \
      --resample-days 2 --prefill 1000 --context --hold-b8 --note "chapter 7 seed 1 (follow-up)" 2>&1 | grep --line-buffered -v -i warn >> $LOG
  $PY -u -m rlstudy.evaluate ckpts --run $RUN --workers 2 --days 7 2>&1 | grep --line-buffered -v -i warn >> $LOG
  $PY -u -m rlstudy.evaluate ckpts --run $RUN --workers 2 --days 7 --set b8 2>&1 | grep --line-buffered -v -i warn >> $LOG
elif [ "$choice" = "oracle" ]; then
  $PY -u -m rlstudy.knob_oracle --workers 2 --pop 8 --gens 10 --tag night1 \
      --runs building_train_8/fairbanks_8,building_hold_000/minneapolis_g1,building_train_8/phoenix_4 2>&1 \
      | grep --line-buffered -v -i warn >> $LOG
else
  echo "[follow] results missing; nothing launched" >> $LOG; exit 1
fi
echo "[follow] ALL DONE ($(date +%H:%M))" >> $LOG
