"""Write results/features.xlsx: one row per column produced by build_features.py (features + labels).

Usage: .venv/bin/python src/export_features_excel.py
"""
import pandas as pd
from openpyxl.styles import Font

from config import COMPS, ERRORS, HORIZONS, RES_DATA, RES_E1, SENSORS

X, X3 = 8, 24
rows = []


def add(name, group, desc, source):
    rows.append({"feature": name, "grupo": group, "descrição": desc, "fonte": source})


add("machineID", "Identificação", "ID da máquina (chave, não é feature)", "telemetry")
add("datetime", "Identificação", "Instante de decisão t (chave, não é feature)", "telemetry")

for s in SENSORS:
    g = f"Sensor: {s}"
    add(f"{s}_mean_{X}h", g, f"Média de {s} nas últimas {X} h", "telemetry")
    add(f"{s}_mean_{X3}h", g, f"Média de {s} nas últimas {X3} h", "telemetry")
    add(f"{s}_mean_diff", g, f"mean_{X3}h − mean_{X}h", "telemetry")
    add(f"{s}_min_{X}h", g, f"Mínimo de {s} nas últimas {X} h", "telemetry")
    add(f"{s}_min_{X3}h", g, f"Mínimo de {s} nas últimas {X3} h", "telemetry")
    add(f"{s}_min_change", g, f"min_{X}h(t) − min_{X}h(t−{X} h)", "telemetry")
    add(f"{s}_max_{X}h", g, f"Máximo de {s} nas últimas {X} h", "telemetry")
    add(f"{s}_max_{X3}h", g, f"Máximo de {s} nas últimas {X3} h", "telemetry")
    add(f"{s}_max_change", g, f"max_{X}h(t) − max_{X}h(t−{X} h)", "telemetry")
    add(f"{s}_range_{X}h", g, f"max_{X}h − min_{X}h", "telemetry")
    add(f"{s}_std_{X}h", g, f"Desvio-padrão de {s} nas últimas {X} h", "telemetry")
    add(f"{s}_std_{X3}h", g, f"Desvio-padrão de {s} nas últimas {X3} h", "telemetry")
    add(f"{s}_mean_of_means", g, f"Média em {X3} h da média móvel de {X} h (\"média das médias\")", "telemetry")
    add(f"{s}_std_of_stds", g, f"Desvio-padrão em {X3} h do desvio móvel de {X} h (\"desvio dos desvios\")", "telemetry")
    add(f"{s}_slope_{X}h", g, f"Declive (mínimos quadrados) de {s} nas últimas {X} h, em unidades/h", "telemetry")

for s in SENSORS:
    g = "Sensor: limiares"
    add(f"{s}_high_hours_since", g, f"Horas desde a última leitura de {s} > p95 (p95 calculado só no treino)", "telemetry")
    add(f"{s}_low_hours_since", g, f"Horas desde a última leitura de {s} < p5 (p5 calculado só no treino)", "telemetry")

add(f"error_{X}h", "Erros", f"Nº de erros (qualquer tipo) em (t−{X} h, t]", "errors")
add(f"error_{X3}h", "Erros", f"Nº de erros (qualquer tipo) em (t−{X3} h, t]", "errors")
add("error_hours_since", "Erros", "Horas desde o último erro (qualquer tipo)", "errors")
for k in ERRORS:
    add(f"{k}_{X3}h", "Erros", f"Nº de {k} em (t−{X3} h, t]", "errors")
    add(f"{k}_hours_since", "Erros", f"Horas desde o último {k}", "errors")

add("failure_8h", "Falhas passadas", "Nº de falhas em (t−8 h, t]", "failures")
add("failure_24h", "Falhas passadas", "Nº de falhas em (t−24 h, t]", "failures")
add("failure_hours_since", "Falhas passadas", "Horas desde a última falha", "failures")
add("failure_cum", "Falhas passadas", "Nº acumulado de falhas até t", "failures")
for c in COMPS:
    add(f"{c}_failure_cum", "Falhas passadas", f"Nº acumulado de falhas do {c} até t", "failures")

for c in COMPS:
    add(f"{c}_repl_hours_since", "Manutenção", f"Horas desde a última substituição do {c} (inclui manutenções de 2014)", "maint")
add("repl_hours_since_mean", "Manutenção", "Média das horas desde substituição dos 4 componentes", "maint")
add("preventive_30d", "Manutenção", "Nº de manutenções preventivas (não coincidentes com falha) nos últimos 30 dias (720 h)", "maint + failures")

add("age", "Máquina", "Idade da máquina (anos)", "machines")
for m in ["model1", "model2", "model3", "model4"]:
    add(m, "Máquina", f"One-hot: máquina é do {m}", "machines")

for h in HORIZONS:
    add(f"y_{h}", "Label", f"1 se a máquina falha em (t, t+{h} h]; NaN se t+{h} h passa o fim dos dados", "failures")
    for c in COMPS:
        add(f"y_{h}_{c}", "Label", f"1 se o {c} falha em (t, t+{h} h]; NaN se t+{h} h passa o fim dos dados", "failures")

df = pd.DataFrame(rows)
selected = set(pd.read_csv(RES_E1 / "selected_features.csv")["feature"])
is_feat = ~df["grupo"].isin(["Identificação", "Label"])
df["selecionada"] = ""
df.loc[is_feat, "selecionada"] = df.loc[is_feat, "feature"].isin(selected).map({True: "sim", False: "não"})
df.insert(0, "#", range(1, len(df) + 1))

out = RES_DATA / "features.xlsx"
summary = df[is_feat].groupby("grupo", sort=False).size().rename("nº features").reset_index()
with pd.ExcelWriter(out, engine="openpyxl") as w:
    df.to_excel(w, sheet_name="features", index=False)
    summary.to_excel(w, sheet_name="resumo", index=False)
    for ws in w.book.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(90, max(len(str(c.value or "")) for c in col) + 2)
        for c in ws[1]:
            c.font = Font(bold=True)
print(f"{out}: {is_feat.sum()} features, {(df['grupo'] == 'Label').sum()} labels")
