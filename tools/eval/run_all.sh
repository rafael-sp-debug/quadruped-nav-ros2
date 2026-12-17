#!/usr/bin/env bash
# Run the whole benchmark: one scenario x configuration per container run (a fresh simulation each time).
# Usage (repo root):  QNAV_DATA=$PWD/.data_004 ROS_DOMAIN_ID=14 IGN_PARTITION=c004 tools/eval/run_all.sh [name ...]
# Optional names (e.g. corridor_C kidnapped_B) restrict the list. Output: docs/results/raw/.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=docs/results/raw
mkdir -p "$OUT"
# survey_<world> runs first: it writes src/qnav_sim/maps/<world>_landmarks_survey.yaml used by every other run.
# corridor_C_rear_off: same as corridor_C with rear_lidar:=false (tag rear_off).
RUNS=(survey_corridor survey_warehouse survey_office survey_hall corridor_A corridor_B corridor_C warehouse_A warehouse_B warehouse_C office_A office_B office_C
      office_go2_C office_as2_C kidnapped_B kidnapped_C kidnapped_corridor_B kidnapped_corridor_C corridor_C_rear_off
      corridor_D office_people_C office_people_C_dyn corridor_people_C corridor_people_C_dyn kidnapped_people_C
      kidnapped_people_C_dyn hall_people_C_1 hall_people_C_2 hall_people_C_3 hall_people_C_nopred1 hall_people_C_nopred2
      hall_people_C_nopred3 corridor_B_2 corridor_B_3 corridor_C_2 corridor_C_3)
[ $# -gt 0 ] && RUNS=("$@")
for run in "${RUNS[@]}"; do
  extra=""
  case "$run" in
    survey_*) scenario="${run#survey_}"; config=B
              extra="--survey --survey-out /ws/src/repo/src/qnav_sim/maps --max-time ${SURVEY_TIME:-300}" ;;
    *_C_dyn) scenario="${run%_C_dyn}"; config=C; extra="--dynamic-filter --tag dyn" ;;
    *_C_nopred[0-9]) scenario="${run%_C_nopred*}"; config=C; extra="--no-prediction --tag ${run##*_}" ;;
    *_[BC]_[0-9]) scenario="${run%_[BC]_*}"; config="${run%_*}"; config="${config##*_}"; extra="--tag ${run##*_}" ;;  # repeats
    *_rear_off) scenario="${run%_C_rear_off}"; config=C; extra="--rear-lidar false --tag rear_off" ;;
    *) scenario="${run%_*}"; config="${run##*_}" ;;
  esac
  echo "== $run $(date +%T)"
  # hard wall-clock bound per run; the benchmark itself also has sim-time and wait limits
  TTY=" " timeout -s KILL 1500 docker/run.sh "python3 /ws/src/repo/tools/eval/run_benchmark.py --scenario $scenario --config $config --out /ws/src/repo/$OUT $extra" \
    < /dev/null 2>&1 | tail -5
  echo "   exit ${PIPESTATUS[0]}"
done
