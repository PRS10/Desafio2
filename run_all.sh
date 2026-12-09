#!/usr/bin/env bash
# Corre o pipeline completo pela ordem certa. Ver COMO_CORRER.md.
# Uso:  ./run_all.sh            (tudo, ~1 h 30)   |   Docker: docker compose run --rm modelo [rapido]
#       ./run_all.sh rapido     (só features + E1, ~65 min)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"     # no Docker: PYTHON=python (definido no Dockerfile)

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Falta o ambiente .venv. Cria-o com:"
  echo "  python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  echo "ou usa o Docker: docker compose run --rm modelo"
  exit 1
fi

passo() { echo; echo "=== $1 ($(date +%H:%M))"; }

passo "1/5 Features e etiquetas"
$PY -W ignore src/build_features.py

passo "2/5 E1: pré-processamento, modelos, calibração, componentes"
$PY -W ignore src/train.py | tee results/e1_previsao/e1_log.txt

if [ "${1:-}" = "rapido" ]; then
  echo; echo "Modo rápido: parei depois do E1."; exit 0
fi

passo "3/5 E1b: cenários de features, relevância, horizonte"
$PY -W ignore src/ablation.py | tee results/e1b_cenarios/e1b_log.txt

passo "4/5 SHAP"
$PY -W ignore src/explain.py

passo "5/5 Figuras do artigo (dataset e horizonte de 48 h)"
$PY -W ignore src/plot_dataset.py
$PY -W ignore src/plot_horizon.py

echo; echo "Concluído. Resultados em results/, previsões em dataset/processed/predictions_test.pkl"
