#!/usr/bin/env bash
# Full pipeline from extracted arrays to multi-seed tables, ablations, latency benchmarks, and figures.
# Run from the repo root:  bash run_all.sh
set -e
cd code
[ -f ../results/calib.json ] || python calib.py
[ -f ../results/ekf_tuning.json ] || python tune_ekf.py
python features.py
python label_quality.py
python export_dataset.py
python synth.py
python models.py              # 3 seeds + window ablation + CPU latency (real)
EXP=synth python models.py    # 3 seeds + window ablation + CPU latency (synth)
python experiment.py          # expanded sigma_max oracle sweep on TRAIN
python eval_ekf.py real  baseline_td baseline heuristic mlp lstm oracle
python eval_ekf.py synth baseline_td baseline heuristic mlp lstm oracle
python analyze.py real
python analyze.py synth       # also generates figures/slip_case_study.png
python fig_labels.py
