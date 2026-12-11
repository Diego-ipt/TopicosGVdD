"""Gráficos comparativos del k-fold: SimHash 32×6, E2LSH p=2 (8×2) y E2LSH p=1 (16×2) según m.

Lee solo resultados ya guardados (no ejecuta búsquedas):
  SimHash: results/kfold/resumen_m.json y predicciones_kfold.csv
  p=2:     results/kfold_pstable/p2/resumen_m.json y predicciones_kfold.csv
  p=1:     results/kfold_pstable/p1/resumen_m.json y predicciones_kfold.csv

Genera en PNG (300 dpi) y SVG:
  perdida_accuracy_metodos_vs_m  accuracy de su exacto − accuracy del método (pp); panel completo y
                                 ampliación desde m = 512
  recall_techo_metodos_vs_m      recall@10 de cada método y el techo de sus cubetas (fracción de los
                                 10 vecinos exactos que entran como candidatos)
  memoria_metodos_vs_m           memoria del índice por fold y costo teórico de los perfiles originales
y `valores_graficados_metodos.csv` con cada valor dibujado.

Cada método se compara con su propio exacto: SimHash y p=2 con coseno; p=1 con Manhattan (L1).
Antes de graficar verifica, para cada método: 5 folds, 9.227 pacientes por semilla, semillas 2026-2028,
los mismos pacientes y folds en los tres métodos, accuracy (exacto y LSH) recalculada desde el CSV
igual al JSON, recall y techo dentro del redondeo del CSV, y memoria sin doble conteo
(índice − firmas constante en m; firmas = base × m × 4 bytes).

Uso:
    python scripts/graficar_comparacion_kfold.py [--out results/kfold_comparacion/figuras_metodos]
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
# Genes usados por fold (data/kfold/metadata.json -> passes["2026"]["genes_used_by_fold"]); igual que
# graficar_kfold.py. Solo se usan para la referencia teórica de los perfiles originales.
GENES_POR_FOLD = [20310, 20305, 20307, 20310, 20309]
MB = 1e6

# Misma paleta que graficar_congeladas.py / graficar_compromiso.py (un color fijo por método).
METODOS = {
    "simhash": dict(nombre="SimHash 32×6 (vs exacto coseno)", corto="SimHash", color="#2a78d6", marker="o",
                    dir="results/kfold", L=32, r=6),
    "p2": dict(nombre="E2LSH p = 2, 8×2 (vs exacto coseno)", corto="p = 2", color="#eb6834", marker="s",
               dir="results/kfold_pstable/p2", L=8, r=2),
    "p1": dict(nombre="E2LSH p = 1, 16×2 (vs exacto L1)", corto="p = 1", color="#1baf7a", marker="D",
               dir="results/kfold_pstable/p1", L=16, r=2),
}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PIE = ("k-fold estratificado · 5 folds · 9.227 consultas por semilla · semillas 2026, 2027 y 2028 · k = 10. "
       "Mismos pacientes y folds en los tres métodos.")
NOTA_BANDA = "Bandas: mínimo y máximo entre las 3 semillas (variabilidad de las proyecciones); no son intervalos de confianza."


def coma(x: float, dec: int = 1) -> str:
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def miles(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


# ----------------------------------------------------------------- datos y verificación

def cargar_metodo(clave: str, raiz: Path) -> dict:
    cfg = METODOS[clave]
    carpeta = raiz / cfg["dir"]
    d = json.loads((carpeta / "resumen_m.json").read_text(encoding="utf-8"))
    if (d["L"], d["r"], d["k"], d["folds"]) != (cfg["L"], cfg["r"], 10, FOLDS):
        raise SystemExit(f"{clave}: configuración inesperada {d['L']}×{d['r']}, k={d['k']}, folds={d['folds']}")
    if [str(s) for s in d["seeds"]] != SEMILLAS or sorted(d["lsh"]) != SEMILLAS:
        raise SystemExit(f"{clave}: semillas inesperadas {d['seeds']}")
    ms = [int(m) for m in d["ms"]]

    filas: Counter = Counter()
    ok_ex: Counter = Counter()
    ok: Counter = Counter()
    rec: Counter = Counter()
    techo: Counter = Counter()
    pacientes: dict[str, dict[str, str]] = {s: {} for s in SEMILLAS}
    tiene_techo = None
    with (carpeta / "predicciones_kfold.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            s = str(r["semilla"])
            if tiene_techo is None:
                tiene_techo = "recall_candidatos" in r
            filas[s] += 1
            pacientes[s][r["patient_id"]] = r["fold"]
            ok_ex[s] += r["pred_exacto"] == r["tipo_real"]
            if tiene_techo:
                techo[s] += float(r["recall_candidatos"])
            for m in ms:
                ok[(s, m)] += r[f"pred_lsh_m{m}"] == r["tipo_real"]
                rec[(s, m)] += float(r[f"recall_m{m}"])
    if set(filas) != set(SEMILLAS) or any(filas[s] != N_PACIENTES for s in SEMILLAS):
        raise SystemExit(f"{clave}: pacientes por semilla {dict(filas)}")
    if any(pacientes[s] != pacientes[SEMILLAS[0]] for s in SEMILLAS):
        raise SystemExit(f"{clave}: pacientes o folds distintos entre semillas")
    tam = Counter(pacientes[SEMILLAS[0]].values())
    if len(tam) != FOLDS:
        raise SystemExit(f"{clave}: {len(tam)} folds en el CSV")
    base = [N_PACIENTES - tam[str(f)] for f in range(FOLDS)]

    for s in SEMILLAS:
        if abs(ok_ex[s] / N_PACIENTES - d["exacto"]["accuracy"]) > 1e-12:
            raise SystemExit(f"{clave}: accuracy del exacto no coincide (semilla {s})")
        for m in ms:
            e = d["lsh"][s][str(m)]
            if abs(ok[(s, m)] / N_PACIENTES - e["accuracy"]) > 1e-12:
                raise SystemExit(f"{clave}: accuracy no coincide (semilla {s}, m = {m})")
            if abs(rec[(s, m)] / N_PACIENTES - e["recall_medio"]) > 1e-4:
                raise SystemExit(f"{clave}: recall no coincide (semilla {s}, m = {m})")
            if tiene_techo and abs(techo[s] / N_PACIENTES - e["recall_candidatos_medio"]) > 1e-4:
                raise SystemExit(f"{clave}: techo de candidatos no coincide (semilla {s}, m = {m})")

    fijo = None
    for s in SEMILLAS:
        for m in ms:
            e = d["lsh"][s][str(m)]
            firmas, total = e["rerank_bytes_by_fold"], e["index_bytes_by_fold"]
            if firmas != [b * m * BYTES_FLOAT32 for b in base]:
                raise SystemExit(f"{clave}: bytes de firmas ≠ base × m × 4 (semilla {s}, m = {m})")
            resto = [t - f for t, f in zip(total, firmas)]
            if fijo is None:
                fijo = resto
            elif resto != fijo:
                raise SystemExit(f"{clave}: índice − firmas cambia con m o semilla (semilla {s}, m = {m})")

    exacto = 100 * d["exacto"]["accuracy"]

    def por_semilla(f):
        return [[f(d["lsh"][s][str(m)]) for s in SEMILLAS] for m in ms]

    return {
        "ms": ms, "base": base, "pacientes": pacientes[SEMILLAS[0]], "exacto": exacto,
        "perdida": por_semilla(lambda e: exacto - 100 * e["accuracy"]),
        "recall": por_semilla(lambda e: e["recall_medio"]),
        "techo": [techo[s] / N_PACIENTES for s in SEMILLAS] if tiene_techo else None,
        "memoria": [sum(d["lsh"][SEMILLAS[0]][str(m)]["index_bytes_by_fold"]) / FOLDS / MB for m in ms],
        "candidatos": [d["lsh"][s][str(ms[0])]["fraccion_candidatos_media"] for s in SEMILLAS],
    }


def techo_simhash(raiz: Path, diag: Path, ms: list[int]) -> list[float] | None:
    """Techo de candidatos de SimHash desde la copia de diagnóstico (scripts/diagnosticar_candidatos_simhash.py).

    Verifica que la copia conserve fila a fila todas las columnas del CSV original y que, para cada
    paciente, el techo no sea menor que el recall@10 de ningún m (LSH no puede encontrar vecinos que no
    son candidatos).
    """
    ruta = raiz / diag / "predicciones_kfold.csv"
    if not ruta.exists():
        return None
    with (raiz / METODOS["simhash"]["dir"] / "predicciones_kfold.csv").open(encoding="utf-8", newline="") as fh:
        original = list(csv.DictReader(fh))
    with ruta.open(encoding="utf-8", newline="") as fh:
        copia = list(csv.DictReader(fh))
    if len(copia) != len(original):
        raise SystemExit(f"Diagnóstico SimHash: {len(copia)} filas, original {len(original)}")
    numericas = {f"recall_m{m}" for m in ms}
    techo: Counter = Counter()
    for o, c in zip(original, copia):
        for col, val in o.items():
            igual = abs(float(val) - float(c[col])) < 1e-9 if col in numericas else val == c[col]
            if not igual:
                raise SystemExit(f"Diagnóstico SimHash: columna {col} distinta del original (paciente {o['patient_id']})")
        t = float(c["recall_candidatos"])
        if any(t + 1e-9 < float(o[f"recall_m{m}"]) for m in ms):
            raise SystemExit(f"Diagnóstico SimHash: techo menor que el recall (paciente {o['patient_id']})")
        techo[str(o["semilla"])] += t
    return [techo[s] / N_PACIENTES for s in SEMILLAS]


def cargar(raiz: Path, diag: Path) -> dict:
    datos = {c: cargar_metodo(c, raiz) for c in METODOS}
    datos["simhash"]["techo"] = techo_simhash(raiz, diag, datos["simhash"]["ms"])
    ref = datos["simhash"]
    for c, v in datos.items():
        if v["ms"] != ref["ms"] or v["pacientes"] != ref["pacientes"]:
            raise SystemExit(f"{c}: valores de m, pacientes o folds distintos de SimHash")
    if abs(datos["p2"]["exacto"] - ref["exacto"]) > 1e-9:
        raise SystemExit("El exacto coseno de p=2 no coincide con el de SimHash")
    return datos


def resumen(v: list[list[float]]) -> tuple[list[float], list[float], list[float]]:
    return [sum(x) / len(x) for x in v], [min(x) for x in v], [max(x) for x in v]


# ----------------------------------------------------------------------------- gráficos

def graficar(datos: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "svg.hashsalt": "kfold-metodos"})
    ms = datos["simhash"]["ms"]
    out.mkdir(parents=True, exist_ok=True)
    rutas: list[Path] = []

    def eje_m(ax, desde=None):
        ax.set_xscale("log", base=2)
        xs = [m for m in ms if desde is None or m >= desde]
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v)))
        ax.set_xlim(xs[0] / 1.3, xs[-1] * 1.3)
        ax.set_xlabel("Tamaño de la firma m (escala log₂)", color=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=12)

    def curva(ax, clave, valores, xs=None, etiqueta=True):
        cfg = METODOS[clave]
        idx = [i for i, m in enumerate(ms) if xs is None or m in xs]
        x = [ms[i] for i in idx]
        media, mn, mx = (lambda t: ([t[0][i] for i in idx], [t[1][i] for i in idx], [t[2][i] for i in idx]))(
            resumen(valores))
        ax.fill_between(x, mn, mx, color=cfg["color"], alpha=0.16, linewidth=0, zorder=2)
        ax.plot(x, media, color=cfg["color"], linewidth=2.2, marker=cfg["marker"], markersize=7.5,
                markeredgecolor="white", markeredgewidth=1.4, zorder=3, label=cfg["nombre"] if etiqueta else None)
        return x, media

    def etiquetas_finales(ax, items, dx=9, min_gap_pt=13.0):
        """Etiquetas al final de cada línea, separadas para que no se tapen."""
        fig = ax.figure
        fig.canvas.draw()
        pts = []
        for x, y, texto, color in items:
            y_pt = ax.transData.transform((x, y))[1] / fig.dpi * 72
            pts.append([y_pt, y_pt, x, y, texto, color])
        pts.sort(key=lambda t: t[0])
        for i in range(1, len(pts)):
            pts[i][1] = max(pts[i][1], pts[i - 1][1] + min_gap_pt)
        for orig, placed, x, y, texto, color in pts:
            ax.annotate(texto, (x, y), xytext=(dx, placed - orig), textcoords="offset points", va="center",
                        ha="left", fontsize=12, color=TEXT, fontweight="bold")

    def guardar(fig, titulo, nombre, notas, leyenda_ax=None, legend_loc="upper right"):
        fig.suptitle(titulo, color=TEXT, fontsize=15, x=0.012, ha="left", y=0.985)
        if leyenda_ax is not None:
            leyenda_ax.legend(loc=legend_loc, frameon=False, fontsize=11, labelcolor=TEXT)
        lineas = [linea for n in [*notas, PIE] for linea in textwrap.wrap(n, 150)]
        fig.text(0.012, 0.012, "\n".join(lineas), color=MUTED, fontsize=9.5, va="bottom", ha="left",
                 linespacing=1.4)
        fig.tight_layout(rect=(0, 0.035 + 0.03 * len(lineas), 1, 0.95))
        for ext, kw in (("png", {"dpi": 300}), ("svg", {"metadata": {"Date": None}})):
            p = out / f"{nombre}.{ext}"
            fig.savefig(p, **kw)
            rutas.append(p)
        plt.close(fig)

    # 1) Pérdida de accuracy: panel completo + ampliación desde m = 512.
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"width_ratios": [1.15, 1]})
    for clave in METODOS:
        curva(a1, clave, datos[clave]["perdida"])
    a1.axhline(0, color=MUTED, linewidth=1.2, zorder=1)
    eje_m(a1)
    a1.set_ylim(-0.5, 14)
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 0)))
    a1.set_ylabel("Pérdida de accuracy frente a su exacto (pp)", color=TEXT)
    a1.set_title("Todos los tamaños", color=TEXT, fontsize=12.5, loc="left")
    zoom = [m for m in ms if m >= 512]
    finales = []
    for clave in METODOS:
        x, media = curva(a2, clave, datos[clave]["perdida"], xs=zoom, etiqueta=False)
        finales.append((x[-1], media[-1], f"{METODOS[clave]['corto']}: {coma(media[-1], 2)} pp", METODOS[clave]["color"]))
    a2.axhline(0, color=MUTED, linewidth=1.2, zorder=1)
    a2.annotate("Sin pérdida", (zoom[0], 0), xytext=(0, 5), textcoords="offset points", color=MUTED,
                fontsize=11, va="bottom", ha="left")
    eje_m(a2, desde=512)
    a2.set_xlim(zoom[0] / 1.3, zoom[-1] * 3.2)
    a2.set_ylim(-0.25, 2.2)
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 1)))
    a2.set_title("Ampliación desde m = 512", color=TEXT, fontsize=12.5, loc="left")
    etiquetas_finales(a2, finales)
    guardar(fig, "Pérdida de accuracy de cada método frente a su k-NN exacto", "perdida_accuracy_metodos_vs_m",
            ["Pérdida = accuracy del exacto de referencia − accuracy del método. Exacto coseno: "
             f"{coma(datos['simhash']['exacto'], 2)} % (SimHash y p = 2); exacto L1: "
             f"{coma(datos['p1']['exacto'], 2)} % (p = 1). Valores negativos: el método acierta más que su exacto.",
             NOTA_BANDA], leyenda_ax=a1)

    # 2) Recall@10 y techo de las cubetas.
    fig, ax = plt.subplots(figsize=(12, 6.6))
    finales = []
    for clave in METODOS:
        x, media = curva(ax, clave, datos[clave]["recall"])
        finales.append((x[-1], media[-1], f"{METODOS[clave]['corto']}: {coma(media[-1], 2)}", METODOS[clave]["color"]))
    posicion = {"simhash": "abajo", "p1": "arriba", "p2": "abajo"}
    for clave in METODOS:
        cfg, t = METODOS[clave], datos[clave]["techo"]
        if t is None:
            continue
        tm = sum(t) / len(t)
        ax.axhspan(min(t), max(t), color=cfg["color"], alpha=0.10, linewidth=0, zorder=1)
        ax.axhline(tm, color=cfg["color"], linewidth=1.6, linestyle=(0, (6, 4)), zorder=1)
        rango = "" if max(t) - min(t) < 0.02 else f" (entre {coma(min(t), 3)} y {coma(max(t), 3)} según la semilla)"
        arriba = posicion[clave] == "arriba"
        ax.annotate(f"Techo de las cubetas {cfg['corto']}: {coma(tm, 3)}{rango}", (ms[0], tm),
                    xytext=(0, 5 if arriba else -5), textcoords="offset points",
                    va="bottom" if arriba else "top", ha="left", fontsize=11, color=TEXT)
    eje_m(ax)
    ax.set_xlim(ms[0] / 1.3, ms[-1] * 2.6)
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 1)))
    ax.set_ylabel("Recall@10 frente a su exacto", color=TEXT)
    etiquetas_finales(ax, finales)
    nota_simhash = ("Techo de SimHash: diagnóstico sobre los mismos candidatos del k-fold "
                    "(scripts/diagnosticar_candidatos_simhash.py)." if datos["simhash"]["techo"] is not None else
                    "El techo de SimHash no se midió en el k-fold; en la validación del avance (LSH 32×6, n = 6.459) "
                    "fue 0,965.")
    guardar(fig, "Recall@10 de cada método y techo de sus cubetas", "recall_techo_metodos_vs_m",
            ["Recall@10: fracción de los 10 vecinos del exacto que el método recupera. Techo (línea discontinua): "
             "fracción de esos 10 vecinos que entra como candidato; es igual para todo m porque las cubetas no "
             "cambian, y la firma no puede recuperar vecinos que no son candidatos.",
             nota_simhash,
             NOTA_BANDA], leyenda_ax=ax, legend_loc="lower right")

    # 3) Memoria del índice.
    fig, ax = plt.subplots(figsize=(12, 6.4))
    finales = []
    for clave in METODOS:
        cfg = METODOS[clave]
        ax.plot(ms, datos[clave]["memoria"], color=cfg["color"], linewidth=2.2, marker=cfg["marker"],
                markersize=7.5, markeredgecolor="white", markeredgewidth=1.4, zorder=3, label=cfg["nombre"])
    base = datos["simhash"]["base"]
    perfiles = sum(b * g * BYTES_FLOAT32 for b, g in zip(base, GENES_POR_FOLD)) / FOLDS / MB
    ax.axhline(perfiles, color=MUTED, linewidth=1.5, linestyle=(0, (5, 4)), zorder=1)
    ax.annotate(f"Perfiles originales de la base (teórico, float32): {coma(perfiles, 0)} MB", (ms[0], perfiles),
                xytext=(0, 5), textcoords="offset points", color=MUTED, fontsize=11.5, va="bottom", ha="left")
    for clave in METODOS:
        finales.append((ms[-1], datos[clave]["memoria"][-1], f"{METODOS[clave]['corto']}: {coma(datos[clave]['memoria'][-1], 1)} MB",
                        METODOS[clave]["color"]))
    eje_m(ax)
    ax.set_xlim(ms[0] / 1.3, ms[-1] * 3.4)
    ax.set_yscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v)))
    ax.set_ylim(1, 1000)
    ax.set_ylabel("Memoria del índice por fold (MB, escala log)", color=TEXT)
    etiquetas_finales(ax, finales)
    guardar(fig, "Memoria del índice de cada método según el tamaño de la firma", "memoria_metodos_vs_m",
            ["Índice = firmas de m columnas + tablas hash y demás arreglos del índice, cada estructura contada una "
             "vez; no incluye la matriz aleatoria completa ni la RAM total del proceso. Promedio de los 5 folds; "
             "MB = 10⁶ bytes. Perfiles: pacientes de la base × genes usados en el fold × 4 bytes.",
             "Con m grande la firma domina, por eso los tres métodos ocupan casi lo mismo. No se comparan tiempos "
             "entre métodos: se midieron con procedimientos distintos."], leyenda_ax=ax, legend_loc="lower right")
    return rutas


def guardar_valores(datos: dict, out: Path) -> Path:
    p = out / "valores_graficados_metodos.csv"
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metodo", "metrica", "m", *[f"semilla_{s}" for s in SEMILLAS], "promedio", "minimo", "maximo"])
        for clave, v in datos.items():
            for metrica, nombre in (("perdida", "perdida_accuracy_pp"), ("recall", "recall_at_10")):
                media, mn, mx = resumen(v[metrica])
                for m, vals, a, b, c in zip(v["ms"], v[metrica], media, mn, mx):
                    w.writerow([clave, nombre, m, *[f"{x:.6f}" for x in vals], f"{a:.6f}", f"{b:.6f}", f"{c:.6f}"])
            if v["techo"] is not None:
                t = v["techo"]
                w.writerow([clave, "techo_cubetas", "", *[f"{x:.6f}" for x in t], f"{sum(t) / len(t):.6f}",
                            f"{min(t):.6f}", f"{max(t):.6f}"])
            c = v["candidatos"]
            w.writerow([clave, "fraccion_candidatos", "", *[f"{x:.6f}" for x in c], f"{sum(c) / len(c):.6f}",
                        f"{min(c):.6f}", f"{max(c):.6f}"])
            for m, mem in zip(v["ms"], v["memoria"]):
                w.writerow([clave, "memoria_indice_MB_por_fold", m, "", "", "", f"{mem:.6f}", "", ""])
            w.writerow([clave, "accuracy_exacto_referencia_pct", "", "", "", "", f"{v['exacto']:.6f}", "", ""])
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raiz", type=Path, default=Path("."), help="raíz del repositorio")
    ap.add_argument("--out", type=Path, default=Path("results/kfold_comparacion/figuras_metodos"))
    ap.add_argument("--diagnostico", type=Path, default=Path("results/kfold_simhash_diagnostico"),
                    help="copia de SimHash con recall_candidatos (si no existe, se omite su techo)")
    a = ap.parse_args()
    datos = cargar(a.raiz, a.diagnostico)
    try:
        rutas = graficar(datos, a.out)
    except ImportError as exc:
        raise SystemExit("Instala las dependencias para gráficas: pip install -e '.[plot]'") from exc
    rutas.append(guardar_valores(datos, a.out))
    for p in rutas:
        print(p)


if __name__ == "__main__":
    main()
