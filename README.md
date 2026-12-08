# Manutenção preditiva e planeamento — AAUTIA + PLNTDIA

Sistema que estima a probabilidade de avaria de cada máquina (AAUTIA) e transforma essas previsões num plano de manutenção (PLNTDIA). Dados: Microsoft Azure Predictive Maintenance (100 máquinas, 2015, registos horários). O plano metodológico está em [docs/Plano_AAUTIA_PLNTDIA.docx](docs/Plano_AAUTIA_PLNTDIA.docx); o artigo (Springer LNCS, máx. 12 páginas) em [paper/](paper/).

## Estrutura

```
dataset/              5 CSV originais + Dataset.xlsx (com a folha "Novas Variaveis" do professor)
dataset/processed/    gerado: features.pkl, predictions_test.pkl (não versionado)
src/
  config.py           caminhos, horizontes, datas da divisão treino/validação/teste, seed
  build_features.py   junta os 5 ficheiros -> 100 features + etiquetas 24/48/72 h (~10 s)
  train.py            experiência E1: pré-processamento + LR/RF/LightGBM + regra R1, calibração, teste (~10 min)
  ablation.py         experiência E1b: cenários de features, relevância por feature, horizonte (~15 min)
  explain.py          SHAP global e local dos modelos escolhidos (~1 min)
  plot_dataset.py     figura do dataset para o artigo
notebooks/            EDA antes/depois do feature engineering
results/              métricas (CSV), log do E1, figuras SHAP
paper/                main.tex, references.bib, figures/, template LNCS
docs/                 plano, guia dos passos de pré-processamento, literatura (Excel + PDFs)
```

## Como correr

```bash
brew install libomp                      # só macOS (LightGBM)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # Python 3.12 (numpy 2.0.2 não instala em 3.14)
.venv/bin/python src/build_features.py   # 1.º
.venv/bin/python src/train.py            # 2.º
.venv/bin/python src/ablation.py         # 2.º-b (usa selected_features.csv do train.py)
.venv/bin/python src/explain.py          # 3.º
.venv/bin/python src/plot_dataset.py
cd paper && latexmk -pdf main.tex
```

## O que já está feito

**Literatura e artigo**
- 58 artigos do Excel filtrados para 22 (sem repetições nem temas fora do âmbito): `docs/literatura/..._refinado.xlsx`.
- Artigo com introdução, estado da arte (3 subsecções + tabela de trabalhos que juntam previsão e planeamento), capítulo 3 (dados e previsão) e resultados da previsão. Autores e afiliação (ISEP) preenchidos. 9 de 12 páginas.

**Dados e features** (`src/build_features.py`)
- Sem valores em falta, duplicados nem horas em falta. Etiquetas `y_H = 1` se a máquina falha em ]t, t+H], H = 24/48/72 h (1,9 / 3,9 / 5,8 % de positivos) e etiquetas por componente.
- As 22 variáveis sugeridas pelo professor (janelas de 8 h e 24 h: médias, mín., máx., desvios, declive, variações; erros; horas desde substituição/falha/erro; substituições preventivas em 30 dias) mais algumas extra → 100 features.
- Leakage controlado: 743 das 761 falhas têm uma "manutenção" na mesma hora (a reparação); as features só usam dados até t.

**Previsão — experiência E1** (`src/train.py`, `results/e1_*.csv`)
- Os 5 passos do guia: preparação, aumento (features + SMOTE), redução (filtro de correlação 100 → 96; PCA testado e rejeitado), divisão cronológica (treino jan–ago, validação set–out, teste nov–dez, com intervalo de H h), escalonamento (StandardScaler só na LR).
- CV *forward chaining* no treino (3 dobras temporais com intervalo de H h). Antes usava `TimeSeriesSplit`, que, com as linhas ordenadas por máquina, dividia por máquinas; a correção não mudou os modelos escolhidos nem o teste.
- Regra de referência R1 (nº de erros nas últimas 24 h): PR-AUC 0,46 / 0,26 / 0,21, muito abaixo dos modelos.
- Resultados no teste (PR-AUC): 24 h RF 0,996 · 48 h LightGBM 0,955 · 72 h RF 0,808. A LR desce de 0,86 para 0,43 com o horizonte. Antecedência mediana do 1.º alerta: 44–58 h a 48/72 h.
- O resultado a 24 h é quase perfeito por um artefacto do dataset sintético: 743 das 761 falhas têm um erro exatamente 24 h antes. Está discutido no artigo.
- Probabilidades calibradas do melhor modelo por horizonte guardadas em `dataset/processed/predictions_test.pkl` (entrada do planeamento).

**Cenários e horizonte — E1b** (`src/ablation.py`, `results/e1b_*.csv`)
- Cenários por família: erros dominam a 24 h; janelas dos sensores e horas desde a substituição a 48/72 h; extremos dos sensores, falhas passadas e dados da máquina são redundantes (≤ 0,005).
- Relevância por feature (permutação na validação): 7 features nunca ajudam; sem elas, ou só com as 20 melhores, o resultado é o mesmo.
- Horizonte: os sensores só se deslocam nas ~48 h antes da falha (0,48–1,7 desvios; < 0,09 antes). Um modelo só com sensores a 72 h alerta 7–9 % das horas entre 48–72 h antes, igual ao fundo (9 %). PR-AUC 0,96 / 0,80 / 0,69 / 0,54 a 48 / 72 / 96 / 168 h. Para lá das 48 h só resta a idade dos componentes.

**Explicabilidade** (`src/explain.py`): SHAP global (as horas desde a substituição dos componentes dominam a 48/72 h) e local (top 3 fatores por máquina).

## Próximos passos

**Previsão (pendentes)**
1. Decidir a calibração: a isotónica dá probabilidade 0 a 63–98 % das horas do teste, o que deixa máquinas empatadas no planeamento → trocar para sigmoide ou desempatar com o score não calibrado.
2. (Opcional) Afinar hiperparâmetros; hoje estão fixos.

**Planeamento — PLNTDIA** (ver plano, secções 5–7)
1. Cenário simulado documentado: custos preventivo/corretivo por componente, durações, técnicos por turno. Valores retirados da literatura (candidatos: wang2025, einabadi2023, tusar2024), com análise de sensibilidade.
2. Priorização: pesos com AHP (escala de Saaty, razão de consistência) + ordenação TOPSIS das intervenções candidatas.
3. Afetação de técnicos a tarefas (problema de afetação).
4. Calendário com algoritmo genético, comparado com pesquisa tabu (SA opcional).
5. Experiências E2–E5: risco vs TOPSIS, AG vs tabu, plano estático vs replaneamento periódico, sistema completo vs políticas periódica e por risco.

**Artigo**
- Capítulo 4 (planeamento), resultados E2–E5, conclusão e resumo; linha "This work" da Tabela 1.
- Faltam referências de pesquisa tabu e de calibração.
- Espaço: ~3,2 páginas para o planeamento, para ficar equilibrado com a parte de aprendizagem automática (~2,4).
