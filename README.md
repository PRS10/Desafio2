# Manutenção preditiva e planeamento — AAUTIA + PLNTDIA

Sistema que estima a probabilidade de avaria de cada máquina (AAUTIA) e transforma essas previsões num plano de manutenção (PLNTDIA). Dados: Microsoft Azure Predictive Maintenance (100 máquinas, 2015, registos horários). O plano metodológico está em [docs/plano/Plano_AAUTIA_PLNTDIA.docx](docs/plano/Plano_AAUTIA_PLNTDIA.docx); o artigo (Springer LNCS, máx. 12 páginas) em [paper/](paper/).

## Estrutura

```
README.md, COMO_CORRER.md    visão geral e guia de execução
requirements.txt              dependências (Python 3.12)
run_all.sh                    corre o pipeline completo pela ordem certa
Dockerfile, docker-compose.yml   o mesmo ambiente em qualquer sistema operativo

dataset/raw/                  5 CSV originais + Dataset.xlsx (folha "Novas Variaveis" do professor)
dataset/processed/            gerado: features.pkl, predictions_test.pkl (não versionado)

src/
  config.py                   caminhos, horizontes, datas da divisão, semente
  build_features.py           junta os 5 ficheiros -> 100 features + etiquetas 24/48/72 h (~20 s)
  train.py                    E1: pré-processamento, grelha LR/RF/LightGBM, R1, calibração, componentes (~65 min)
  ablation.py                 E1b: cenários de features, relevância, horizonte, peça certa (~20 min)
  explain.py                  SHAP global e local (~1 min)
  plot_dataset.py             figura do dataset para o artigo
  plot_horizon.py             figura do horizonte de 48 h para o artigo (EN e PT)
  export_features_excel.py    catálogo das features em Excel
notebooks/eda_antes_depois.ipynb   EDA antes e depois do feature engineering

results/e1_previsao/          E1: métricas por modelo/horizonte, calibração, componentes, log
results/e1b_cenarios/         E1b: cenários, importância, horizontes, sinal dos sensores, log
results/shap/                 explicabilidade (CSV + figuras)
results/dados/                figura do dataset, catálogo das features (features.xlsx)

paper/                        main.tex (inglês), main_pt.tex (português), references.bib, figures/
                              (latexmk põe os ficheiros auxiliares em paper/build/)
docs/plano/                   plano metodológico (docx)
docs/aulas/                   guia dos passos de pré-processamento
docs/literatura/              artigos do estado da arte (Excel + PDFs)
```

## Como correr

Guia completo, com tempos, ficheiros gerados e problemas comuns: [COMO_CORRER.md](COMO_CORRER.md). Para correr tudo: `./run_all.sh`.

```bash
brew install libomp                      # só macOS (LightGBM)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.12 (numpy 2.0.2 não instala em 3.14)
.venv/bin/python src/build_features.py   # 1.º
.venv/bin/python src/train.py            # 2.º
.venv/bin/python src/ablation.py         # 2.º-b (usa selected_features.csv do train.py)
.venv/bin/python src/explain.py          # 3.º
.venv/bin/python src/plot_dataset.py
.venv/bin/python src/plot_horizon.py
cd paper && latexmk -pdf main.tex
```

## O que já está feito

**Literatura e artigo**
- 58 artigos do Excel filtrados para 22 (sem repetições nem temas fora do âmbito): `docs/literatura/..._refinado.xlsx`.
- Artigo (inglês `paper/main.tex` e português `paper/main_pt.tex`, mesmo conteúdo) com introdução, estado da arte (3 subsecções + tabela de trabalhos que juntam previsão e planeamento), capítulo 3 (dados e previsão) e resultados da previsão. Autores e afiliação (ISEP) preenchidos. 9 páginas de texto + referências (10 de 12).

**Dados e features** (`src/build_features.py`)
- Sem valores em falta, duplicados nem horas em falta. Etiquetas `y_H = 1` se a máquina falha em ]t, t+H], H = 24/48/72 h (1,9 / 3,9 / 5,8 % de positivos) e etiquetas por componente.
- As 22 variáveis sugeridas pelo professor (janelas de 8 h e 24 h: médias, mín., máx., desvios, declive, variações; erros; horas desde substituição/falha/erro; substituições preventivas em 30 dias) mais algumas extra → 100 features.
- Leakage controlado: 743 das 761 falhas têm uma "manutenção" na mesma hora (a reparação); as features só usam dados até t.

**Previsão — experiência E1** (`src/train.py`, `results/e1_previsao/`)
- Os 5 passos do guia: preparação, aumento (features + SMOTE), redução (filtro de correlação 100 → 96; PCA testado e rejeitado), divisão cronológica (treino jan–ago, validação set–out, teste nov–dez, com intervalo de H h), escalonamento (StandardScaler só na LR).
- CV *forward chaining* no treino (3 dobras temporais com intervalo de H h). Antes usava `TimeSeriesSplit`, que, com as linhas ordenadas por máquina, dividia por máquinas; a correção não mudou os modelos escolhidos nem o teste.
- Regras de referência sem aprendizagem: R1 (nº de erros nas últimas 24 h), PR-AUC 0,46 / 0,26 / 0,21; R2 (houve algum erro nas últimas 24 h?), que apanha todas as avarias mas só 24 h antes e com precisão 0,20–0,23. Ambas muito abaixo dos modelos.
- Resultados no teste (PR-AUC): 24 h LightGBM 1,000 · 48 h LightGBM 0,958 · 72 h RF 0,818 (escolhidos pela CV). A LR desce de 0,87 para 0,44 com o horizonte. Antecedência mediana do 1.º alerta dos modelos escolhidos: 45 h a 48/72 h.
- O resultado a 24 h é quase perfeito por um artefacto do dataset sintético: 743 das 761 falhas têm um erro exatamente 24 h antes. Está discutido no artigo.
- Hiperparâmetros: grelha pequena por modelo (`GRID` em `src/modelling.py`: C da LR, `min_samples_leaf` do RF, `num_leaves` × `learning_rate` do LightGBM), escolhida pela CV temporal do treino, por horizonte e por componente (`e1_hyperparameters*.csv`).
- Score: no LightGBM usa-se a margem (log-odds) e não o `predict_proba`, que satura em float64 (< 1e-6 em ~98 % das horas) e cria empates; nos outros modelos, o logit da probabilidade (`score` em `src/modelling.py`).
- Calibração: sempre Platt, ajustado na validação. A isotónica é calculada só para comparação (Brier numa validação cruzada de 2 meses): nunca é melhor por mais de ~0,0003, mas, por ser uma função em escada, empata a maioria das horas, o que estraga a ordenação de que o planeamento precisa. Depois impõe-se p₂₄ ≤ p₄₈ ≤ p₇₂.
- Por componente: 12 modelos (4 componentes × 3 horizontes). PR-AUC 0,97–1,00 / 0,95–0,98 / 0,71–0,82, exceto comp1 a 48 h (0,63 no teste vs 0,90 na CV). Entre 30 e 42 h antes da avaria, antes do erro aparecer, o componente mais provável é o que avaria em 97–99 % dos casos (`results/e1_previsao/e1_components.csv`, `results/e1b_cenarios/e1b_right_part_by_lead.csv`).
- Previsões para o planeamento em `dataset/processed/predictions_test.pkl`: `p_24/48/72` e `p_H_compk`, calibradas e coerentes, para todas as horas de novembro e dezembro.

**Cenários e horizonte — E1b** (`src/ablation.py`, `results/e1b_cenarios/`)
- Cenários por família: erros dominam a 24 h; janelas dos sensores e horas desde a substituição a 48/72 h; extremos dos sensores, falhas passadas e dados da máquina são redundantes (≤ 0,005).
- Relevância por feature (permutação na validação): 7 features nunca ajudam; sem elas, ou só com as 20 melhores, o resultado é o mesmo.
- Horizonte: os sensores só se deslocam nas ~48 h antes da falha (0,48–1,7 desvios; < 0,09 antes). Um modelo só com sensores a 72 h alerta 7–9 % das horas entre 48–72 h antes, igual ao fundo (9 %). PR-AUC 0,96 / 0,80 / 0,69 / 0,54 a 48 / 72 / 96 / 168 h. Para lá das 48 h só resta a idade dos componentes.

**Explicabilidade** (`src/explain.py`): SHAP global (as horas desde a substituição dos componentes dominam a 48/72 h) e local (top 3 fatores por máquina).

## Próximos passos

**Previsão (pendentes)**
1. (Opcional) IC95 % por bootstrap de máquinas na Tabela 2 (resultados no teste).

**Planeamento — PLNTDIA** (ver plano, secções 5–7)
1. Cenário simulado documentado: custos preventivo/corretivo por componente, durações, técnicos por turno. Valores retirados da literatura (candidatos: wang2025, einabadi2023, tusar2024), com análise de sensibilidade.
2. Priorização: pesos com AHP (escala de Saaty, razão de consistência) + ordenação TOPSIS das intervenções candidatas.
3. Afetação de técnicos a tarefas (problema de afetação).
4. Calendário com algoritmo genético, comparado com pesquisa tabu (SA opcional).
5. Experiências E2–E5: risco vs TOPSIS, AG vs tabu, plano estático vs replaneamento periódico, sistema completo vs políticas periódica e por risco.

**Artigo**
- Capítulo 4 (planeamento), resultados E2–E5, conclusão e resumo; linha "This work" da Tabela 1.
- Faltam referências de pesquisa tabu.
- Espaço: restam ~2 páginas para o planeamento; a parte de previsão ocupa ~3,5. Se faltar espaço: encolher o estado da arte e a Tabela 3 (cenários).
