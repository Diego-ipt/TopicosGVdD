"""Figuras para la presentación: un panel por figura y letra grande.

    python scripts/figuras_presentacion.py

Usa `results/analisis/analisis.json`, `results/mapa/mapa.csv` y la caché
`data/analisis/` (para la muestra de la matriz). Salida: `results/figures/pres_*.png`
(13,33 × 6 pulgadas = proporción de diapositiva bajo un título y una línea de texto).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from tcgaknn import analisis as an  # noqa: E402

FIG = ROOT / "results" / "figures"
ROSA, VINO, GRIS, BEIGE = "#d4316d", "#761237", "#9b8f86", "#efe4d8"
plt.rcParams.update({"font.size": 22, "axes.titlesize": 24, "axes.labelsize": 22, "xtick.labelsize": 20,
                     "ytick.labelsize": 20, "legend.fontsize": 19, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white"})
coma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def fmt(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def guardar(fig, nombre: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / nombre, dpi=120)
    plt.close(fig)


def barras_h(etiquetas, valores, colores, _titulo, xlabel, nombre, xmax=None, decimales=2):
    fig, ax = plt.subplots(figsize=(13.33, 6))
    y = np.arange(len(etiquetas))[::-1]
    ax.barh(y, valores, color=colores, height=0.65)
    ax.set_yticks(y, etiquetas)
    for yi, v in zip(y, valores):
        ax.text(v + (xmax or max(valores)) * 0.01, yi, fmt(v, decimales), va="center", fontsize=21, fontweight="bold")
    ax.set_xlim(0, xmax or max(valores) * 1.15)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(coma)
    guardar(fig, nombre)


def main() -> None:
    R = json.loads((ROOT / "results" / "analisis" / "analisis.json").read_text(encoding="utf-8"))

    # 1. ¿Qué datos usar? (pureza@5 por ómica; apéndice 006)
    om = [("Expresión génica", .79), ("miRNA", .79), ("Metilación 450K", .75), ("Vías (PARADIGM)", .70),
          ("Metilación 27K", .69), ("Proteínas (RPPA)", .68), ("Mutaciones", .17), ("Al azar", .03)]
    barras_h([o for o, _ in om], [v for _, v in om],
             [ROSA, ROSA] + [VINO] * 4 + [GRIS, GRIS],
             "De 5 vecinos, ¿qué fracción tiene el mismo cáncer?", "pureza@5 (mejor variante de cada ómica)",
             "pres_omicas.png", xmax=1.0)

    # 2. ¿Cómo representarlos? (exactitud del k-NN exacto, bloque F)
    knn = R["F_separabilidad"]["knn_exacto"]
    rep = [("Escala original", knn["as_is coseno (sin z)"]["k5"]["exactitud"]),
           ("Original + z-score", knn["as_is+z coseno"]["k5"]["exactitud"]),
           ("log2 + z-score", knn["log2+z coseno"]["k5"]["exactitud"])]
    barras_h([r for r, _ in rep], [v for _, v in rep], [GRIS, VINO, ROSA],
             "Acierto del tipo de cáncer con los 5 vecinos exactos", "exactitud", "pres_representacion.png",
             xmax=1.0, decimales=3)

    # 3. ¿Cuánta información hay? (escala logarítmica de "dimensiones")
    B = R["B_dimension"]
    dims = [("Genes medidos", 20531), ("PCA: 90 % de la varianza", B["pca_componentes"]["90%"]),
            ("PCA: 50 % de la varianza", B["pca_componentes"]["50%"]),
            ("Dimensión intrínseca (TwoNN)", round(B["twonn"]))]
    fig, ax = plt.subplots(figsize=(13.33, 6))
    y = np.arange(len(dims))[::-1]
    ax.barh(y, [d for _, d in dims], color=[GRIS, VINO, VINO, ROSA], height=0.65)
    ax.set_xscale("log")
    ax.set_yticks(y, [d for d, _ in dims])
    for yi, (_, v) in zip(y, dims):
        ax.text(v * 1.15, yi, f"{v:,}".replace(",", "."), va="center", fontsize=22, fontweight="bold")
    ax.set_xlim(1, 2e5)
    ax.set_xlabel("número de dimensiones (escala logarítmica)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    guardar(fig, "pres_dimension.png")

    # 4. ¿Qué tan difícil es buscar? (distancias relativas de un paciente típico)
    D = R["D_distancias"]["coseno"]
    r10 = D["dk_sobre_d1"]["q50"]
    rmed = r10 * D["c_efectivo"]["q50"]
    barras_h(["1.er vecino", "10.º vecino", "Paciente típico\nde la base"], [1.0, r10, rmed], [ROSA, ROSA, GRIS],
             "Distancia desde un paciente (relativa a su vecino más cercano)", "distancia relativa",
             "pres_distancias.png", xmax=2.0)

    # 5. ¿Se distinguen los tipos? (t-SNE, solo un panel)
    with (ROOT / "results" / "mapa" / "mapa.csv").open(encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    t = np.array([[float(r["tsne1"]), float(r["tsne2"])] for r in filas])
    tipo = np.array([r["tipo"] for r in filas])
    tipos = sorted(set(tipo))
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(13.33, 6.4))
    for i, k in enumerate(tipos):
        m = tipo == k
        ax.scatter(t[m, 0], t[m, 1], s=4, color=cmap(i % 20), alpha=.7)
    destacar = ["BRCA", "LGG", "KIRC", "THCA", "PRAD", "LUAD", "COAD/READ", "STAD", "ESCA", "LIHC", "OV", "SKCM"]
    for k in destacar:
        m = np.isin(tipo, k.split("/"))
        c = np.median(t[m], axis=0)
        ax.text(c[0], c[1], k, fontsize=19, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=.85))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    guardar(fig, "pres_mapa.png")

    # 6. ¿Cuánto pierde un sketch? (recall@10 sin re-ranking)
    E = R["E_proyeccion"]["recall10"]
    fig, ax = plt.subplots(figsize=(13.33, 6))
    ax.plot([r["k"] for r in E["rp"]], [r["recall"] for r in E["rp"]], "o-", color=VINO, lw=4, ms=12,
            label="Proyección aleatoria (k números)")
    ax.plot([r["bits"] for r in E["simhash"]], [r["recall"] for r in E["simhash"]], "s-", color=ROSA, lw=4,
            ms=12, label="SimHash (bits)")
    ax.axhline(1, color=GRIS, ls="--", lw=2)
    ax.text(40, 1.02, "búsqueda exacta", color=GRIS, fontsize=19)
    ax.set_xscale("log")
    ax.set_xticks([64, 128, 256, 512, 1024], ["64", "128", "256", "512", "1.024"])
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(coma)
    ax.set_xlabel("tamaño del sketch por paciente")
    ax.set_ylabel("de los 10 vecinos,\nfracción recuperada")
    ax.legend(loc="lower right", frameon=False)
    guardar(fig, "pres_proyeccion.png")

    # 7. ¿Y el LSH del paper? (ρ frente a w en ℓ2, c mediano)
    G = R["G_e2lsh"]["l2"]["q50"]
    c = G["c"]
    w = np.linspace(0.5, 15, 120)
    rho = [an.e2lsh_params(1, c, x, R["G_e2lsh"]["n_base"])["rho"] for x in w]
    fig, ax = plt.subplots(figsize=(13.33, 6))
    ax.plot(w, rho, color=ROSA, lw=5)
    ax.axhline(1 / c, color=GRIS, ls="--", lw=2)
    ax.text(10.5, 1 / c + .02, "1/c (LSH clásico)", color=GRIS, fontsize=19)
    b = G["mejor"]
    ax.plot(b["w_sobre_R"], b["rho"], "o", color=VINO, ms=16)
    ax.annotate(f"mínimo: ρ ≈ {fmt(b['rho'])}", (b["w_sobre_R"], b["rho"]), (5.5, .5), fontsize=21, color=VINO,
                arrowprops=dict(arrowstyle="->", color=VINO, lw=2))
    ax.set_ylim(.4, 1)
    ax.yaxis.set_major_formatter(coma)
    ax.xaxis.set_major_formatter(coma)
    ax.set_xlabel("ancho de celda w (en unidades de R = distancia al 10.º vecino)")
    ax.set_ylabel("ρ  (costo ≈ n^ρ)")
    guardar(fig, "pres_e2lsh.png")

    # 0. Datos: muestra real de la matriz (solo el mapa de calor)
    d = an.load_cache(ROOT / "data" / "analisis")
    X, y = d["X"], d["y"]
    rng = np.random.default_rng(0)
    sel = ["BRCA", "LUAD", "KIRC", "LGG", "THCA", "PRAD"]
    cols = np.concatenate([rng.choice(np.flatnonzero(y == k), 12, replace=False) for k in sel])
    L = an.log2clip(np.asarray(X[:, cols], dtype=np.float64))
    L = np.where(np.isfinite(L), L, 0)
    M = L[np.argsort(L.var(1))[::-1][:60]]
    M = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
    from scipy.cluster.hierarchy import leaves_list, linkage

    M = M[leaves_list(linkage(M, "average"))]
    fig, ax = plt.subplots(figsize=(13.33, 6))
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    for i in range(1, len(sel)):
        ax.axvline(i * 12 - .5, color="k", lw=2)
    ax.set_xticks([i * 12 + 5.5 for i in range(len(sel))], sel, fontsize=22, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylabel("60 genes")
    cb = fig.colorbar(im, ax=ax, fraction=.03, ticks=[-2, 0, 2])
    cb.ax.set_yticklabels(["apagado", "medio", "encendido"], fontsize=19)
    guardar(fig, "pres_datos.png")
    print("listo")


if __name__ == "__main__":
    main()
