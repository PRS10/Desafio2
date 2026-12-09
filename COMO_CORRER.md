# Como correr o modelo

Guia passo a passo para reproduzir todos os resultados num Mac (em Linux é igual, sem o `brew`).

## 1. Preparar o ambiente (uma vez)

```bash
cd "PLNTDIA +AAUTIA"
brew install libomp                          # o LightGBM precisa de OpenMP no macOS
python3.12 -m venv .venv                     # tem de ser Python 3.12 (o numpy 2.0.2 não instala em 3.14)
.venv/bin/pip install -r requirements.txt
```

Para confirmar que ficou bem:

```bash
.venv/bin/python -c "import lightgbm, imblearn, sklearn, shap; print('ok')"
```

O `explain.py`, o `plot_dataset.py` e o `plot_appendix.py` usam LaTeX para as fontes das figuras: é preciso ter o MacTeX ou o TeX Live instalado.

### Alternativa: Docker (Mac, Windows ou Linux, sem instalar Python)

Só é preciso o [Docker Desktop](https://www.docker.com/products/docker-desktop/). A imagem fixa o Python 3.12, as bibliotecas e o OpenMP. O código e os dados não entram na imagem: a pasta do projeto é montada no contentor, por isso os resultados aparecem em `results/` como no `.venv`.

```bash
docker compose build                       # uma vez (~2 min, imagem de ~0,9 GB)
docker compose run --rm modelo             # pipeline completo (= ./run_all.sh)
docker compose run --rm modelo rapido      # só features + E1
docker compose run --rm --entrypoint python modelo src/ablation.py D   # um script à escolha
```

- **Memória:** no Docker Desktop, em *Settings → Resources*, dar **pelo menos 6 GB** ao Docker. Com menos, o treino é interrompido (`exit code 137`, "Killed").
- **Figuras:** a imagem não tem LaTeX, por isso o `explain.py`, o `plot_dataset.py` e o `plot_appendix.py` usam a fonte normal do matplotlib. Para as figuras finais do artigo, correr esses três scripts com o `.venv` num computador com LaTeX.
- **Tempo e números:** com a grelha de hiperparâmetros, o E1 demora ~65 min com o `.venv` num Mac com 8 CPUs; no Docker conte com ~30 % a mais. O Docker foi testado antes da grelha (modo `rapido` em ~33 min, contra ~25 min com o `.venv`), com os mesmos resultados nos modelos escolhidos (diferença máxima de PR-AUC: 0,0004).
- **Linux:** para os ficheiros gerados não ficarem do utilizador root, acrescentar `--user $(id -u):$(id -g)` ao `docker compose run`.
- **Notebook:** continua a abrir-se com o `.venv` (é mais simples). No Docker é preciso a extensão *Dev Containers* do VS Code.

## 2. Correr tudo de uma vez

```bash
./run_all.sh            # tudo (~1 h 30)
./run_all.sh rapido     # só features + E1 (~65 min)
```

## 3. Ou passo a passo

A ordem importa: cada passo usa o que o anterior gerou.

| # | Comando | O que faz | Tempo | Gera |
|---|---|---|---|---|
| 1 | `.venv/bin/python src/build_features.py` | junta os 5 CSV numa tabela máquina × hora, com 100 features e as etiquetas 24/48/72 h (total e por componente) | ~20 s | `dataset/processed/features.pkl` |
| 2 | `.venv/bin/python src/train.py` | E1: escolhas de pré-processamento (Stage A); LR, RF e LightGBM com grelha de hiperparâmetros na CV temporal, calibração de Platt e regra R1 (Stage B); modelos por componente, também com grelha (Stage C) | ~65 min | `results/e1_previsao/`, `dataset/processed/predictions_test.pkl` |
| 3 | `.venv/bin/python src/ablation.py` | E1b: cenários de features (A), relevância por feature (B), horizonte (C) e sinal dos sensores (D) e peça certa por antecedência (E, usa as previsões do passo 2). Pode correr-se só uma parte: `src/ablation.py D` | ~20 min | `results/e1b_cenarios/` |
| 4 | `.venv/bin/python src/explain.py` | SHAP global e local dos modelos escolhidos | ~1–2 min | `results/shap/` |
| 5 | `.venv/bin/python src/plot_dataset.py` | figura do dataset para o artigo | ~10 s | `paper/figures/dataset.pdf` |
| 6 | `.venv/bin/python src/plot_appendix.py` | figuras do anexo: horizonte de 48 h (EN e PT) e SHAP a 48 h | ~5 s | `paper/figures/horizon_*.pdf`, `shap_48h.pdf` |
| — | `.venv/bin/python src/export_features_excel.py` | (opcional) lista das features em Excel | ~1 s | `results/dados/features.xlsx` |

Acrescentar `-W ignore` (por exemplo `.venv/bin/python -W ignore src/train.py`) esconde os avisos de versões do scikit-learn, que não afetam os resultados.

## 4. Ver os resultados

| Ficheiro | Conteúdo |
|---|---|
| `results/e1_previsao/e1_stageA_preprocessing.csv` | SMOTE vs pesos de classe, StandardScaler vs MinMax, PCA (validação, 24 h) |
| `results/e1_previsao/e1_hyperparameters.csv`, `e1_hyperparameters_components.csv` | CV PR-AUC de cada combinação da grelha, por horizonte (e por componente) |
| `results/e1_previsao/e1_stageB_models.csv` | métricas no teste de cada modelo e horizonte (com os hiperparâmetros escolhidos), mais a regra R1 e o Brier de Platt vs isotónica |
| `results/e1_previsao/e1_coherent.csv` | métricas do modelo escolhido depois de impor p₂₄ ≤ p₄₈ ≤ p₇₂ |
| `results/e1_previsao/e1_components.csv` | métricas por componente e % de vezes que o componente mais provável é o que avariou |
| `results/e1b_cenarios/e1b_scenarios.csv` | PR-AUC por cenário de features |
| `results/e1b_cenarios/e1b_horizons.csv`, `e1b_sensor_signal_by_time_to_failure.csv`, `e1b_right_part_by_lead.csv` | análise do horizonte (porque 48 h) |
| `results/e1_previsao/e1_log.txt`, `results/e1b_cenarios/e1b_log.txt` | registo completo de cada execução |

## 5. Usar as previsões (entrada do planeamento)

`dataset/processed/predictions_test.pkl` tem uma linha por máquina e hora do bloco de teste (novembro e dezembro), com probabilidades **calibradas** e **coerentes entre horizontes**:

```python
import pandas as pd
P = pd.read_pickle("dataset/processed/predictions_test.pkl")
# colunas: machineID, datetime, p_24, p_48, p_72, p_24_comp1, ..., p_72_comp4

agora = P[P.datetime == "2015-12-01 06:00"]
top = agora.sort_values("p_48", ascending=False).head(5)
comps = [f"p_48_comp{k}" for k in range(1, 5)]
top["peça provável"] = top[comps].idxmax(axis=1).str[-5:]
print(top[["machineID", "p_48", "peça provável"]])
```

- `p_48 = 0,30` quer dizer 30 % de probabilidade de a máquina avariar nas próximas 48 h.
- As 4 colunas por componente **não somam 1**: uma máquina pode avariar em duas peças ao mesmo tempo.

## 6. Notebook e artigo

- **Notebook de EDA:** abrir `notebooks/eda_antes_depois.ipynb` no VS Code e escolher o kernel `.venv (Python 3.12)`. Precisa do `features.pkl` (passo 1).
- **Artigo:** `cd paper && latexmk main.tex` (inglês) ou `latexmk main_pt.tex` (português). O `paper/latexmkrc` põe os ficheiros auxiliares em `paper/build/`.

## 7. Problemas comuns

| Erro | Solução |
|---|---|
| `No module named 'imblearn'` (ou outro) | o `.venv` não tem os pacotes: correr o `pip install -r requirements.txt` do passo 1 |
| erro a instalar o numpy | o `.venv` foi criado com Python 3.13/3.14: recriar com `python3.12 -m venv --clear .venv` |
| `Library not loaded: libomp.dylib` | `brew install libomp` |
| `FileNotFoundError: features.pkl` | correr primeiro `src/build_features.py` |
| `selected_features.csv` não existe (ablation/explain) | correr primeiro `src/train.py` |
| erro de LaTeX no `explain.py` | instalar MacTeX, ou correr com `NO_LATEX=1 .venv/bin/python src/explain.py` |
| Docker: `exit code 137` ou "Killed" | pouca memória: no Docker Desktop, *Settings → Resources*, subir para ≥ 6 GB |
| Docker: `permission denied: ./run_all.sh` | `chmod +x run_all.sh` (acontece se o projeto foi copiado de um zip ou do Windows) |

## 8. Controlo de versões

O projeto está num repositório git local:

```bash
git log --oneline        # histórico
git status               # o que mudou desde o último commit
git add -A && git commit -m "mensagem"
```

`dataset/processed/` (~400 MB, gerado) e `.venv/` não são versionados.
