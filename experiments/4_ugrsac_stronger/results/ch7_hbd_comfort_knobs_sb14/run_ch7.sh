#!/bin/bash
# Chapter 7 (HBD knobs), seed 0: train, then evaluate on EVAL6 and b8 (see rlstudy/CH7_KE_HOACH.md)
cd "c:/Users/admin/Documents/sb2026/reference/sb26-stop-heating"
PY=/c/Users/admin/Documents/sb2026/.venv/Scripts/python.exe
RUN=runs/rlstudy/ch7_hbdknobs/sac_s0
LOG=runs/rlstudy/ch7_hbdknobs/run_ch7.log
free_gb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)" | tr -d ''; }
echo "[ch7] queued $(date)" >> $LOG
n=0
while true; do
  f=$(free_gb)
  awk -v f="$f" 'BEGIN{exit !(f>=3.0)}' && break
  [ $((n % 10)) -eq 0 ] && echo "[ch7] waiting for RAM: ${f} GB free, need 3.0 ($(date +%H:%M))" >> $LOG
  n=$((n+1)); sleep 60
done
echo "[ch7] start $(date) with ${f} GB free" >> $LOG
if [ ! -f $RUN/done.json ]; then
  $PY -u -m rlstudy.train_sb3 --base hbd --algo sac --steps 8000 --n-envs 2 --seed 0 --ckpts 4 --out $RUN \
      --resample-days 2 --prefill 1000 --context --hold-b8 --note "chapter 7: SAC on HBD knobs + building context" 2>&1 \
      | grep -v -i warn >> $LOG
  [ -f $RUN/done.json ] || { echo "[ch7] training FAILED" >> $LOG; exit 1; }
fi
$PY -u -m rlstudy.evaluate ckpts --run $RUN --workers 2 --days 7 2>&1 | grep -v -i warn >> $LOG
$PY -u -m rlstudy.evaluate ckpts --run $RUN --workers 2 --days 7 --set b8 2>&1 | grep -v -i warn >> $LOG
echo "[ch7] ALL DONE $(date)" >> $LOG
