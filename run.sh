#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./server.env
export PYTHONPATH="$PWD" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mode=${1:-help}
case "$mode" in
 prepare) python core/prepare.py; exit;;
 check) python check_gpu.py; exit;;
 train) python core/train_control.py; exit;;
 smoke) python smoke.py; exit;;
 import) python evaluation/import_iaps.py "$2" "$3";exit;;
 help) python method/full_method.py --help; exit;;
esac
corpus=${2:-README}
case "$corpus" in README) c=readme;; CEFR-SP) c=cefr;; *) echo 'README or CEFR-SP';exit 1;; esac
r="LLMGeneration/CH4/$RUN_ID"
mkdir -p "$r"
args=(--run "$r" --model "$VLLM_MODEL_PATH" --controller "$CONTROL_LOCAL_PATH" --evaluator "$READABERT_LOCAL_PATH" --corpus "$c")
if [[ "$QUANT" == 1 ]];then args+=(--quant);fi
n=${3:-1}
case "$mode" in
 pairs|fit|unpaired)
   if [[ "$mode" == unpaired ]];then mode=fit; args+=(--unpaired);fi
   args+=(--n "$n");;
 sweep) args+=(--n "$n" --targets B1);;
 dev|test)
   args+=(--n "$n" --split "$mode" --k "$K" --cap "$CAP" --tol "$TOL")
   if [[ -n "${LAYER:-}" ]];then args+=(--layer "$LAYER");elif [[ "$mode" == test ]];then echo 'Set LAYER from dev first'; exit 2;fi
   mode=run;;
 report)
   case "$n" in sweep) f=sweep_${c}_dev;; dev|test) f=run_${c}_${n};; *) exit 1;; esac
   args+=(--file "$r/$f.csv")
   if [[ -n "${EXTERNAL:-}" ]];then args+=(--external "$EXTERNAL");fi
   if [[ "${BERT:-0}" == 1 ]];then
      : "${BS_BASELINE:?Provide matching BERTScore baseline TSV}"
      args+=(--bert)
   fi;;
 *) echo 'Unknown mode';exit 1;;
esac
python method/full_method.py "$mode" "${args[@]}"
