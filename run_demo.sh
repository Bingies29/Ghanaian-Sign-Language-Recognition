#!/usr/bin/env bash
# Runs the whole pipeline on SYNTHETIC data. No keys, no downloads, no cost. Takes a few minutes on a laptop CPU.
# Every table and figure it makes is marked "SYNTHETIC DEMO DATA - not a result".
set -euo pipefail
cd "$(dirname "$0")"
CFG=03_configs/config_demo.yaml
PY=${PYTHON:-python}

echo "== 0. Check the environment";        $PY 04_src/00_check_env.py
echo "== 1. Make synthetic data";          $PY 04_src/make_demo_data.py $CFG
echo "== 2. Normalise and split";          $PY 04_src/02_prepare.py $CFG
echo "== 3. Simple ladder rungs";          $PY 04_src/03_ladder_simple.py $CFG
echo "== 4. SPOTER arms (pretrained, matched, paper schedule, components)"; $PY 04_src/04_train_spoter.py $CFG
echo "== 4b. WLASL100 rebuild commands (printed only in the demo)"; $PY 04_src/04b_rebuild_wlasl.py $CFG
echo "== 5. Tables and figures from logs"; $PY 04_src/05_tables_from_logs.py $CFG
echo "== 6. Positive control";            $PY 04_src/06_positive_control.py $CFG
echo "== 7. Cost on the device";          $PY 04_src/07_cost.py $CFG
echo "== 8. Trust list";                  $PY 04_src/08_trust_list.py $CFG
echo "== 9. Integrity report";            $PY 04_src/09_integrity_report.py $CFG
echo "== 10. Tests";                      $PY -m pytest -q tests
echo "Demo finished. Open 06_results/figures and 06_results/tables. Then read Appendix A, A13 and A14."
