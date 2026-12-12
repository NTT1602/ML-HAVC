#!/bin/bash
# Package the chapter 7 / chapter 8 actors (sb13 + SAC on HBD knobs) into submission notebooks. Run with the
# chapter to package (ch7 | ch8) once its training has finished and no other simulator job runs (the night driver
# runs/rlstudy/night_driver.sh calls it in order). For the chapter: export the actor, check parity with the research
# code, build the notebook under a NEW coderntt slug, run it locally (300 steps). Never pushes or submits.
cd "c:/Users/admin/Documents/sb2026/reference/sb26-stop-heating"
PY=/c/Users/admin/Documents/sb2026/.venv/Scripts/python.exe
LOG=kaggle/package_hbd_knobs.log
echo "[pkg] start $1 $(date +%H:%M)" >> $LOG

pack() {  # run_dir slug title knobs_label
  local RUN=$1 SLUG=$2 TITLE=$3 LABEL=$4 OUT=kaggle/build/$2
  [ -f $RUN/ckpt_008000.zip ] || { echo "[pkg] $RUN: no final checkpoint, skipped" >> $LOG; return; }
  [ -e $OUT ] && { echo "[pkg] $OUT exists, not overwritten" >> $LOG; return; }
  $PY -u kaggle/export_hbd_knob_actor.py $RUN/ckpt_008000.zip 2>&1 | grep -v -i warn >> $LOG || return
  $PY -u kaggle/check_hbd_knob_policy.py --days 2 2>&1 | grep -v -i warn >> $LOG
  tail -n 1 $LOG | grep -q "IDENTICAL" || { echo "[pkg] $SLUG parity check FAILED, notebook not built" >> $LOG; return; }
  $PY kaggle/build_notebook.py --policy policies/rl_hbd_knobs.py:HBDKnobsRL --slug $SLUG --title "$TITLE" >> $LOG 2>&1 || return
  sed -i 's#"mors1337/#"coderntt/#' $OUT/kernel-metadata.json
  $PY - "$OUT/submission.ipynb" "$LABEL" <<'EOF' >> $LOG 2>&1
import json, sys
p, label = sys.argv[1], sys.argv[2]
nb = json.load(open(p, encoding="utf-8"))
cell = nb["cells"][0]
add = ["\n",
       f"**sb13 + RL ({label}).** Base controller: Heat-Balance Dispatch by **nmindui** (`ext_hbd.py`, unmodified) with the "
       "weather-regime layer by **elreyleon** (kaggle.com/code/elreyleon/alifeofavibecoder, `ext_hbd_regime.py`, unmodified) "
       "and our CMA-ES constants (sb13). HBD and CMA-ES are not RL.\n",
       "\n",
       "RL part: a SAC actor trained locally (stable-baselines3, 8000 hourly decisions, building_train_8 held out), exported "
       "to numpy (`rl_hbd_knobs_weights.py`). Once per hour it reads 18 features + 3 building-context features and "
       "re-weights three knobs of HBD's own optimiser; HBD still computes every actuator command. If the actor fails, u = 0 "
       "(plain sb13).\n"]
cell["source"] = cell["source"][:1] + add + cell["source"][1:]
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1)
print(f"[pkg] credits added to {p}")
EOF
  grep -q '"coderntt/' $OUT/kernel-metadata.json && echo "[pkg] $OUT id: $(grep '"id"' $OUT/kernel-metadata.json)" >> $LOG
  $PY -u kaggle/run_local.py $OUT/submission.ipynb --competition-data C:/Users/admin/Documents/sb2026/comp_data --max-steps 300 \
      > $OUT/run_local.log 2>&1 && echo "[pkg] $SLUG run_local OK" >> $LOG || echo "[pkg] $SLUG run_local FAILED (see $OUT/run_local.log)" >> $LOG
}

case "$1" in
  ch7) pack runs/rlstudy/ch7_hbdknobs/sac_s0 sb14-hbd-knobs-rl "sb14 HBD knobs RL" "chapter 7, comfort knobs" ;;
  ch8) pack runs/rlstudy/ch8_energyknobs/sac_s0 sb15-hbd-energy-knobs-rl "sb15 HBD energy knobs RL" "chapter 8, energy knobs" ;;
  *) echo "usage: package_hbd_knobs.sh ch7|ch8" >&2; exit 2 ;;
esac
echo "[pkg] $1 DONE $(date)" >> $LOG
