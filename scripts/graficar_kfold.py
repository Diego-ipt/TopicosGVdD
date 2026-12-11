"""Gráficos del k-fold: sensibilidad de LSH 32×6 al tamaño de firma m (sin recalcular nada).

Lee solo los resultados ya guardados del experimento k-fold (5 folds, 9.227 pacientes,
semillas 2026, 2027 y 2028) y produce, en PNG (300 dpi) y SVG:

  accuracy_vs_m          accuracy de LSH (promedio y mínimo–máximo entre semillas) y la del exacto
  recall_vs_m            recall@10 (promedio y mínimo–máximo) y la meta original de 0,90
  memoria_vs_m           memoria de las firmas y del índice completo, y el costo teórico de
                         guardar los perfiles originales de la base de cada fold
  tiempo_vs_m            tiempo medio por consulta (promedio y mínimo–máximo entre semillas)
  perdida_accuracy_vs_m  accuracy del exacto − accuracy de LSH, en puntos porcentuales

y `valores_graficados.csv` con cada valor dibujado.

Antes de graficar verifica que:
- el resumen sea de LSH 32×6, k = 10, 5 folds y las semillas 2026, 2027 y 2028;
- el CSV de predicciones tenga 9.227 pacientes por semilla y 5 folds;
- la accuracy del exacto y de LSH (cada semilla y m) recalculada desde el CSV coincida
  con el resumen, y el recall medio coincida dentro del redondeo del CSV (4 decimales);
- la memoria no se cuente dos veces: índice completo = tablas + códigos + firmas, con
  tablas + códigos iguales para todo m y firmas = pacientes de la base × m × 4 bytes.

Uso:
    python scripts/graficar_kfold.py [--resumen results/kfold/resumen_m.json] \
        [--predicciones results/kfold/predicciones_kfold.csv] [--out results/kfold/figuras] \
        [--metadata data/kfold/metadata.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import textwrap
from collections import Counter
from pathlib import Path

N_PACIENTES = 9227
SEMILLAS = ["2026", "2027", "2028"]
FOLDS = 5
BYTES_FLOAT32 = 4
# Genes usados en cada fold (los que tienen variación en su base), tomados de
# data/kfold/metadata.json -> passes["2026"]["genes_used_by_fold"]. Ese archivo no se
# sube al repositorio; con --metadata se leen y verifican desde ahí.
GENES_POR_FOLD = [20310, 20305, 20307, 20310, 20309]
MB = 1e6  # MB decimales (10^6 bytes)

# Misma paleta y tintas que graficar_congeladas.py y graficar_compromiso.py.
LSH = "#2a78d6"
NARANJO = "#eb6834"
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NOTA_BANDA = "Banda: mínimo y máximo entre las 3 semillas (variabilidad por las proyecciones aleatorias); no es un intervalo de confianza."
PIE = "k-fold estratificado · 5 folds · 9.227 consultas por semilla · semillas 2026, 2027 y 2028 · LSH 32×6, k = 10."


def coma(x: float, dec: int = 1) -> str:
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def miles(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


# ----------------------------------------------------------------- datos y verificación

def cargar(resumen: Path, predicciones: Path, metadata: Path | None) -> dict:
    d = json.loads(resumen.read_text(encoding="utf-8"))
    if (d["L"], d["r"], d["k"], d["folds"]) != (32, 6, 10, FOLDS):
        raise SystemExit(f"El resumen no es de LSH 32×6, k = 10, 5 folds: {d['L']}, {d['r']}, {d['k']}, {d['folds']}")
    if [str(s) for s in d["seeds"]] != SEMILLAS or sorted(d["lsh"]) != SEMILLAS:
        raise SystemExit(f"Semillas inesperadas: {d['seeds']}")
    ms = [int(m) for m in d["ms"]]

    filas: Counter = Counter()
    fold_de: dict[str, Counter] = {s: Counter() for s in SEMILLAS}
    ok_ex: Counter = Counter()
    ok_lsh: Counter = Counter()
    rec: Counter = Counter()
    with predicciones.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            s = str(r["semilla"])
            filas[s] += 1
            fold_de[s][int(r["fold"])] += 1
            ok_ex[s] += r["pred_exacto"] == r["tipo_real"]
            for m in ms:
                ok_lsh[(s, m)] += r[f"pred_lsh_m{m}"] == r["tipo_real"]
                rec[(s, m)] += float(r[f"recall_m{m}"])
    if any(filas[s] != N_PACIENTES for s in SEMILLAS) or set(filas) != set(SEMILLAS):
        raise SystemExit(f"Pacientes por semilla en el CSV: {dict(filas)}")
    tam_fold = [fold_de[SEMILLAS[0]][f] for f in range(FOLDS)]
    if any(fold_de[s] != fold_de[SEMILLAS[0]] for s in SEMILLAS) or len(fold_de[SEMILLAS[0]]) != FOLDS:
        raise SystemExit("Los folds no son los mismos en las tres semillas")
    base = [N_PACIENTES - t for t in tam_fold]

    for s in SEMILLAS:
        if abs(ok_ex[s] / N_PACIENTES - d["exacto"]["accuracy"]) > 1e-12:
            raise SystemExit(f"Accuracy del exacto no coincide (semilla {s})")
        for m in ms:
            e = d["lsh"][s][str(m)]
            if abs(ok_lsh[(s, m)] / N_PACIENTES - e["accuracy"]) > 1e-12:
                raise SystemExit(f"Accuracy de LSH no coincide (semilla {s}, m = {m})")
            if abs(rec[(s, m)] / N_PACIENTES - e["recall_medio"]) > 1e-4:
                raise SystemExit(f"Recall medio no coincide (semilla {s}, m = {m})")

    genes = GENES_POR_FOLD
    if metadata is not None:
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        genes = [int(g) for g in meta["passes"]["2026"]["genes_used_by_fold"]]
        if [int(t) for t in meta["fold_sizes"]] != tam_fold:
            raise SystemExit("Tamaños de fold del metadata y del CSV no coinciden")

    # Memoria: sin doble conteo y consistente con base × m × 4 bytes.
    fijo = None
    for s in SEMILLAS:
        for m in ms:
            e = d["lsh"][s][str(m)]
            firmas, total = e["rerank_bytes_by_fold"], e["index_bytes_by_fold"]
            if firmas != [b * m * BYTES_FLOAT32 for b in base]:
                raise SystemExit(f"Bytes de firmas ≠ base × m × 4 (semilla {s}, m = {m})")
            tablas_codigos = [t - f for t, f in zip(total, firmas)]
            if fijo is None:
                fijo = tablas_codigos
            elif tablas_codigos != fijo:
                raise SystemExit(f"Tablas + códigos cambian con m o semilla (semilla {s}, m = {m})")
    return {"d": d, "ms": ms, "base": base, "genes": genes, "tablas_codigos": fijo}


def series(datos: dict) -> dict[str, list]:
    d, ms, base = datos["d"], datos["ms"], datos["base"]
    exacto = 100 * d["exacto"]["accuracy"]

    def por_semilla(f):
        return [[f(d["lsh"][s][str(m)]) for s in SEMILLAS] for m in ms]

    out = {
        "accuracy": por_semilla(lambda e: 100 * e["accuracy"]),
        "recall": por_semilla(lambda e: e["recall_medio"]),
        "tiempo": por_semilla(lambda e: 1000 * e["seconds_query"] / N_PACIENTES),
        "perdida": por_semilla(lambda e: exacto - 100 * e["accuracy"]),
    }
    s0 = SEMILLAS[0]
    out["mem_firmas"] = [sum(d["lsh"][s0][str(m)]["rerank_bytes_by_fold"]) / FOLDS / MB for m in ms]
    out["mem_indice"] = [sum(d["lsh"][s0][str(m)]["index_bytes_by_fold"]) / FOLDS / MB for m in ms]
    out["mem_perfiles"] = sum(b * g * BYTES_FLOAT32 for b, g in zip(base, datos["genes"])) / FOLDS / MB
    out["exacto"] = exacto
    return out


def resumen_semillas(v: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    return [sum(x) / len(x) for x in v], [min(x) for x in v], [max(x) for x in v]


# ----------------------------------------------------------------------------- gráficos

def graficar(datos: dict, s: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "svg.hashsalt": "kfold"})
    ms = datos["ms"]
    out.mkdir(parents=True, exist_ok=True)
    rutas: list[Path] = []

    def eje_m(ax):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(ms))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v)))
        ax.set_xlim(ms[0] / 1.3, ms[-1] * 1.3)
        ax.set_xlabel("Tamaño de la firma m (escala log₂)", color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=12)

    def curva(ax, v, etiqueta, fmt):
        media, mn, mx = resumen_semillas(v)
        ax.fill_between(ms, mn, mx, color=LSH, alpha=0.18, linewidth=0, zorder=2,
                        label="Mínimo–máximo entre semillas")
        ax.plot(ms, media, color=LSH, linewidth=2.2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=1.5, zorder=3, label=etiqueta)
        return media

    def etiqueta(ax, x, y, texto, dx=0, dy=-14, ha="center", va="top"):
        ax.annotate(texto, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=12, color=TEXT, zorder=4)

    def referencia(ax, y, texto, va="bottom"):
        ax.axhline(y, color=MUTED, linewidth=1.5, linestyle=(0, (5, 4)), zorder=1)
        ax.annotate(texto, (ms[0], y), xytext=(0, 5 if va == "bottom" else -5), textcoords="offset points",
                    color=MUTED, fontsize=11.5, va=va, ha="left")

    def guardar(fig, ax, titulo, nombre, notas, legend_loc="lower right"):
        ax.set_title(titulo, color=TEXT, loc="left", fontsize=15, pad=12)
        if legend_loc:
            ax.legend(loc=legend_loc, frameon=False, fontsize=11.5, labelcolor=TEXT)
        lineas = [linea for n in [*notas, PIE] for linea in textwrap.wrap(n, 138)]
        texto = "\n".join(lineas)
        fig.text(0.012, 0.012, texto, color=MUTED, fontsize=9.5, va="bottom", ha="left", linespacing=1.4)
        fig.tight_layout(rect=(0, 0.035 + 0.032 * len(lineas), 1, 1))
        for ext, kw in (("png", {"dpi": 300}), ("svg", {"metadata": {"Date": None}})):
            p = out / f"{nombre}.{ext}"
            fig.savefig(p, **kw)
            rutas.append(p)
        plt.close(fig)

    # 1) Accuracy
    fig, ax = plt.subplots(figsize=(10, 6.4))
    media = curva(ax, s["accuracy"], "LSH 32×6 (promedio de 3 semillas)", None)
    referencia(ax, s["exacto"], f"k-NN exacto: {coma(s['exacto'], 2)} %")
    etiqueta(ax, ms[0], media[0], f"{coma(media[0], 2)} %", dx=10, dy=-4, ha="left")
    etiqueta(ax, ms[-1], media[-1], f"{coma(media[-1], 2)} %")
    eje_m(ax)
    ax.set_ylim(88, 94)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 0)))
    ax.set_ylabel("Accuracy (%)", color=TEXT)
    guardar(fig, ax, "Accuracy de LSH 32×6 según el tamaño de la firma", "accuracy_vs_m", [NOTA_BANDA])

    # 2) Recall@10
    fig, ax = plt.subplots(figsize=(10, 6.4))
    media = curva(ax, s["recall"], "LSH 32×6 (promedio de 3 semillas)", None)
    referencia(ax, 0.90, "Meta original: recall@10 = 0,90")
    etiqueta(ax, ms[0], media[0], coma(media[0], 2), dx=10, dy=-4, ha="left")
    etiqueta(ax, ms[-1], media[-1], coma(media[-1], 2))
    eje_m(ax)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 1)))
    ax.set_ylabel("Recall@10", color=TEXT)
    guardar(fig, ax, "Recall@10 de LSH 32×6 según el tamaño de la firma", "recall_vs_m",
            ["Recall@10: fracción de los 10 vecinos del k-NN exacto que LSH recupera.", NOTA_BANDA])

    # 3) Memoria
    fig, ax = plt.subplots(figsize=(10, 6.4))
    ax.plot(ms, s["mem_indice"], color=LSH, linewidth=2.2, marker="o", markersize=8, markeredgecolor="white",
            markeredgewidth=1.5, zorder=3, label="Índice completo (firmas + códigos + tablas hash)")
    ax.plot(ms, s["mem_firmas"], color=NARANJO, linewidth=2.2, marker="s", markersize=7.5,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3, label="Solo firmas de m columnas")
    referencia(ax, s["mem_perfiles"],
               f"Perfiles originales de la base (teórico, float32): {coma(s['mem_perfiles'], 0)} MB")
    etiqueta(ax, ms[-1], s["mem_indice"][-1], f"{coma(s['mem_indice'][-1], 1)} MB", dx=0, dy=10, va="bottom")
    etiqueta(ax, ms[0], s["mem_indice"][0], f"{coma(s['mem_indice'][0], 1)} MB", dx=0, dy=10, va="bottom")
    etiqueta(ax, ms[0], s["mem_firmas"][0], f"{coma(s['mem_firmas'][0], 1)} MB", dx=0, dy=-12)
    eje_m(ax)
    ax.set_yscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v)))
    ax.set_ylim(1, 1000)
    ax.set_ylabel("Memoria por fold (MB, escala log)", color=TEXT)
    guardar(fig, ax, "Memoria de las estructuras de LSH 32×6 según el tamaño de la firma", "memoria_vs_m",
            ["Memoria de las estructuras (bytes de los arreglos), no consumo total de RAM del proceso. "
             "Promedio de los 5 folds; MB = 10⁶ bytes.",
             "Cada estructura se cuenta una vez. La matriz de proyección no se guarda: sus filas se "
             "regeneran por gen desde la semilla.",
             "Perfiles: pacientes de la base × genes usados en el fold × 4 bytes."],
            legend_loc="lower right")

    # 4) Tiempo por consulta
    fig, ax = plt.subplots(figsize=(10, 6.4))
    media = curva(ax, s["tiempo"], "LSH 32×6 (promedio de 3 semillas)", None)
    etiqueta(ax, ms[0], media[0], f"{coma(media[0], 2)} ms", dx=0, dy=12, va="bottom")
    etiqueta(ax, ms[-1], media[-1], f"{coma(media[-1], 1)} ms", dx=-12, dy=0, ha="right", va="center")
    eje_m(ax)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 0)))
    ax.set_ylabel("Tiempo medio por consulta (ms)", color=TEXT)
    guardar(fig, ax, "Tiempo de consulta de LSH 32×6 según el tamaño de la firma", "tiempo_vs_m",
            ["Tiempo acumulado de las 9.227 consultas de cada semilla / 9.227. Incluye: lectura y normalización de "
             "las firmas de las consultas, códigos de banda, búsqueda en las 32 tablas, unión de candidatos y "
             "reordenamiento con la firma de m columnas. No incluye: construcción del índice, preparación en "
             "streaming ni voto. Un solo proceso en WSL2.",
             "No es comparable con el benchmark del exacto del avance (otro protocolo).", NOTA_BANDA],
            legend_loc="upper left")

    # 5) Pérdida de accuracy
    fig, ax = plt.subplots(figsize=(10, 6.4))
    media = curva(ax, s["perdida"], "Exacto − LSH 32×6 (promedio de 3 semillas)", None)
    ax.axhline(0, color=MUTED, linewidth=1.5, zorder=1)
    ax.annotate("Sin pérdida (igual al exacto)", (ms[0], 0), xytext=(0, 5), textcoords="offset points",
                color=MUTED, fontsize=11.5, va="bottom", ha="left")
    etiqueta(ax, ms[0], media[0], f"{coma(media[0], 2)} pp", dx=10, dy=0, ha="left", va="center")
    etiqueta(ax, ms[-1], media[-1], f"{coma(media[-1], 2)} pp", dx=0, dy=12, va="bottom")
    eje_m(ax)
    ax.set_ylim(-0.5, 5.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 0)))
    ax.set_ylabel("Pérdida de accuracy (puntos porcentuales)", color=TEXT)
    guardar(fig, ax, "Pérdida de accuracy de LSH 32×6 frente al k-NN exacto", "perdida_accuracy_vs_m",
            ["Pérdida = accuracy del exacto − accuracy de LSH. Valores negativos: LSH acierta más que el exacto.",
             NOTA_BANDA], legend_loc="upper right")
    return rutas


def guardar_valores(datos: dict, s: dict, out: Path) -> Path:
    p = out / "valores_graficados.csv"
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metrica", "m", *[f"semilla_{x}" for x in SEMILLAS], "promedio", "minimo", "maximo"])
        for clave, nombre in (("accuracy", "accuracy_pct"), ("recall", "recall_at_10"),
                              ("tiempo", "ms_por_consulta"), ("perdida", "perdida_accuracy_pp")):
            media, mn, mx = resumen_semillas(s[clave])
            for m, v, a, b, c in zip(datos["ms"], s[clave], media, mn, mx):
                w.writerow([nombre, m, *[f"{x:.6f}" for x in v], f"{a:.6f}", f"{b:.6f}", f"{c:.6f}"])
        for m, f, i in zip(datos["ms"], s["mem_firmas"], s["mem_indice"]):
            w.writerow(["memoria_firmas_MB_por_fold", m, "", "", "", f"{f:.6f}", "", ""])
            w.writerow(["memoria_indice_MB_por_fold", m, "", "", "", f"{i:.6f}", "", ""])
        w.writerow(["memoria_perfiles_MB_por_fold", "", "", "", "", f"{s['mem_perfiles']:.6f}", "", ""])
        w.writerow(["accuracy_exacto_pct", "", "", "", "", f"{s['exacto']:.6f}", "", ""])
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resumen", type=Path, default=Path("results/kfold/resumen_m.json"))
    ap.add_argument("--predicciones", type=Path, default=Path("results/kfold/predicciones_kfold.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/kfold/figuras"))
    ap.add_argument("--metadata", type=Path, default=None,
                    help="data/kfold/metadata.json (opcional) para leer los genes usados por fold")
    a = ap.parse_args()
    datos = cargar(a.resumen, a.predicciones, a.metadata)
    s = series(datos)
    try:
        rutas = graficar(datos, s, a.out)
    except ImportError as exc:
        raise SystemExit("Instala las dependencias para gráficas: pip install -e '.[plot]'") from exc
    rutas.append(guardar_valores(datos, s, a.out))
    for p in rutas:
        print(p)


if __name__ == "__main__":
    main()
