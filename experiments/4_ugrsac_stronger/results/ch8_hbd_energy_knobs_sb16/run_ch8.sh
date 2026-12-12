#!/bin/bash
# Chapter 8 (HBD energy knobs), seed 0: waits for chapter 7 to finish (one ~3 GB job at a time),
# checks u = 0 identity, trains, evaluates the final checkpoint on EVAL6 and b8 (see rlstudy/CH8_KE_HOACH.md).
cd "c:/Users/admin/Documents/sb2026/reference/sb26-stop-heating"
PY=/c/Users/admin/Documents/sb2026/.venv/Scripts/python.exe
RUN=runs/rlstudy/ch8_energyknobs/sac_s0
LOG=runs/rlstudy/ch8_energyknobs/run_ch8.log
CH7LOG=runs/rlstudy/ch7_hbdknobs/run_ch7.log
free_gb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)" | tr -d ''; }
echo "[ch8] queued $(date)" >> $LOG
until grep -q "\[ch7\] ALL DONE\|\[ch7\] training FAILED" $CH7LOG 2>/dev/null; do sleep 60; done
echo "[ch8] chapter 7 finished $(date +%H:%M)" >> $LOG
n=0
while true; do
  f=$(free_gb)
  awk -v f="$f" 'BEGIN{exit !(f>=3.0)}' && break
  [ $((n % 10)) -eq 0 ] && echo "[ch8] waiting for RAM: ${f} GB free, need 3.0 ($(date +%H:%M))" >> $LOG
  n=$((n+1)); sleep 60
done
echo "[ch8] start $(date) with ${f} GB free" >> $LOG

# 1. u = 0 must be bit-identical to sb13, and every knob must move the actions
$PY -u rlstudy/check_hbd_identity.py --base hbd_e 2>&1 | grep -v -i warn >> $LOG
grep -q "IDENTICAL" $LOG || { echo "[ch8] identity check FAILED" >> $LOG; exit 1; }

# 2. u = 0 reference = sb13, already computed by chapter 7's evaluation: reuse it (identity just checked)
$PY - <<'EOF' >> $LOG 2>&1
import json, pathlib
d = pathlib.Path("runs/rlstudy/ref")
for suf in ("", "_b8"):
    src, dst = d / f"hbd_d7{suf}.json", d / f"hbd_e_d7{suf}.json"
    if src.exists() and not dst.exists():
        r = json.loads(src.read_text(encoding="utf-8")); r["base"] = "hbd_e"; r["copied_from"] = src.name
        dst.write_text(json.dumps(r), encoding="utf-8"); print(f"[ch8] reference {dst.name} <- {src.name}")
EOF

# 3. train: identical settings to chapter 7, only the knobs differ
if [ ! -f $RUN/done.json ]; then
  $PY -u -m rlstudy.train_sb3 --base hbd_e --algo sac --steps 8000 --n-envs 2 --seed 0 --ckpts 4 --out $RUN \
      --resample-days 2 --prefill 1000 --context --hold-b8 --note "chapter 8: SAC on HBD energy knobs + building context" 2>&1 \
      | grep --line-buffered -v -i warn >> $LOG
  [ -f $RUN/done.json ] || { echo "[ch8] training FAILED" >> $LOG; exit 1; }
fi

# 4. held-out evaluation, final checkpoint only (the pre-registered verdict uses the final checkpoint)
$PY -u -m rlstudy.evaluate ckpts --run $RUN --workers 2 --days 7 --every 4 2>&1 | grep --line-buffered -v -i warn >> $LOG
$PY -u -m rlstudy.evaluate ckpts --run $RUN --workers 2 --days 7 --every 4 --set b8 2>&1 | grep --line-buffered -v -i warn >> $LOG
echo "[ch8] ALL DONE $(date)" >> $LOG
