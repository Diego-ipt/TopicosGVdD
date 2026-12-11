"""Análisis preliminar de la expresión (bloques A–G de ``tcgaknn.analisis``).

    python scripts/analisis_preliminar.py <carpeta_gdc>      # primera vez: crea la caché (una pasada del stream)
    python scripts/analisis_preliminar.py                     # usa data/analisis/ ya creada

Cohorte A1+A2+A3 con una alícuota por paciente (``cohorte_validada``), sin
partición train/val/test: es un análisis descriptivo de los datos.
Salidas: ``results/analisis/analisis.json`` y ``results/figures/analisis_*.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcgaknn import analisis as an  # noqa: E402

KS = [32, 64, 128, 256, 512, 1024]
BITS = [64, 128, 256, 512, 1024]
SEEDS = [0, 1, 2]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def coma(ax) -> None:
    from matplotlib.ticker import FuncFormatter

    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(f)
    ax.yaxis.set_major_formatter(f)


def run(cache: Path, out: Path, fig: Path, n_queries: int, n_l1: int) -> dict:
    d = an.load_cache(cache)
    X, y = d["X"], d["y"]
    N = y.size
    allp = np.arange(N)
    R: dict = {"cohorte": {"pacientes": int(N), "genes": int(X.shape[0]), "tipos": len(set(y.tolist())),
                           "por_tipo": dict(sorted({t: int((y == t).sum()) for t in set(y.tolist())}.items())),
                           "razones_exclusion": d["meta"]["razones_exclusion"]}}

    log("A. dispersión")
    A = an.dispersion(X, allp)
    R["A_dispersion"] = A

    log("preprocesamiento log2 + z-score (toda la cohorte)")
    Z, info = an.fit_transform(X, allp, transform="log2")
    R["preprocesamiento"] = info
    U = an.unit_rows(Z)
    D2 = an.sq_dists(U, U)

    log("B. dimensión intrínseca")
    ev = an.pca_spectrum(Z)
    tipos = {}
    for t in sorted(set(y.tolist())):
        m = np.flatnonzero(y == t)
        if m.size >= 60:
            sub = D2[np.ix_(m, m)]
            tipos[t] = {"n": int(m.size), "twonn": an.twonn(sub), "levina_bickel": an.levina_bickel(sub)}
    R["B_dimension"] = {"pca_componentes": an.components_for(ev), "participation_ratio": an.participation_ratio(ev),
                        "twonn": an.twonn(D2), "levina_bickel_k10": an.levina_bickel(D2, 10),
                        "por_tipo": tipos, "_ev": ev}

    log("C. efecto entre dimensiones")
    var_log = A["_por_gen"]["var_log"][info["_keep"]]
    C = an.gene_correlation(Z, var_log, top=2000)
    rng = np.random.default_rng(0)
    ns = min(600, N)
    sub = rng.choice(N, ns, replace=False)
    pairs = rng.choice(ns, (3000, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    L_sub = an.log2clip(np.asarray(X[:, sub], dtype=np.float64)).T
    L_sub = np.where(np.isfinite(L_sub), L_sub, np.nanmean(L_sub, 0))
    C["cuota_distancia2_log2"] = an.distance_share(L_sub, pairs)
    C["cuota_distancia2_log2_z"] = an.distance_share(Z[sub], pairs)
    R["C_correlacion"] = C

    log("D. concentración de distancias")
    q = an.query_sample(y, n_queries, seed=0)
    base = np.setdiff1d(allp, q)
    Dc = np.sqrt(D2[np.ix_(q, base)])
    Dl2 = np.sqrt(an.sq_dists(Z[q], Z[base]))
    Dl1 = an.l1_dists(Z[q[:n_l1]], Z[base])
    prof = {"coseno": an.distance_profile(Dc), "l2": an.distance_profile(Dl2), "l1": an.distance_profile(Dl1)}
    R["D_distancias"] = {"consultas": int(q.size), "base": int(base.size), "consultas_l1": int(n_l1),
                         **prof, "hubness_coseno": an.hubness(D2, 10)}

    log("E. sensibilidad a la proyección")
    true_nb = an.topk(Dc, 10)
    qs = q[:300]
    far = base[rng.choice(base.size, qs.size)]
    near = base[true_nb[:300, 9]]
    E = {"rp_pares_lejanos": an.rp_distortion(Z[qs], Z[far], KS, SEEDS),
         "rp_pares_cercanos": an.rp_distortion(Z[qs], Z[near], KS, SEEDS),
         "simhash_pares_lejanos": an.simhash_angle_error(Z[qs], Z[far], BITS, SEEDS),
         "simhash_pares_cercanos": an.simhash_angle_error(Z[qs], Z[near], BITS, SEEDS)}
    log("   recall@10 por proyección")
    E["recall10"] = an.projection_recall(Z[qs], Z[base], true_nb[:300], ks=KS, bits=BITS, seeds=SEEDS)
    R["E_proyeccion"] = E

    log("F. separabilidad por tipo")
    F = an.separability(D2, y)
    F["knn_exacto"] = {"log2+z coseno": an.knn_vote_eval(Dc, y[base], y[q]),
                       "log2+z L2": an.knn_vote_eval(Dl2, y[base], y[q])}
    F["pares_confundidos"] = an.confused_pairs(y[q], F["knn_exacto"]["log2+z coseno"]["_pred1"])
    del Dl2, D2
    for nombre, kw in {"as_is+z coseno": dict(transform="as_is"),
                       "as_is coseno (sin z)": dict(transform="as_is", zscore=False),
                       "log2 coseno (sin z)": dict(transform="log2", zscore=False)}.items():
        log(f"   variante {nombre}")
        Zv, _ = an.fit_transform(X, allp, **kw)
        Uv = an.unit_rows(Zv)
        F["knn_exacto"][nombre] = an.knn_vote_eval(np.sqrt(an.sq_dists(Uv[q], Uv[base])), y[base], y[q])
        del Zv, Uv
    R["F_separabilidad"] = F

    log("G. E2LSH con las distancias reales")
    n = int(base.size)
    wgrid = np.round(np.concatenate([np.arange(0.25, 4, 0.25), np.arange(4, 30.5, 0.5)]), 2)
    G = {}
    for p, key in ((2, "l2"), (1, "l1")):
        ce = prof[key]["c_efectivo"]
        G[key] = {}
        for qn in ("q25", "q50", "q75"):
            curve = an.rho_curve(ce[qn], wgrid, n, p)
            best = min(curve, key=lambda r: r["rho"])
            G[key][qn] = {"c": ce[qn], "mejor": best, "w=4R": an.e2lsh_params(1, ce[qn], 4, n, p),
                          "_curva": curve}
    G["n_base"] = n
    R["G_e2lsh"] = G

    out.mkdir(parents=True, exist_ok=True)
    (out / "analisis.json").write_text(json.dumps(an.public(R), indent=1, ensure_ascii=False), encoding="utf-8")
    log("figuras")
    figures(R, fig)
    return R


def figures(R: dict, fig: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

    # A
    g = R["A_dispersion"]["_por_gen"]
    f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for v, lab in ((g["var_raw"], "crudo"), (g["var_log"], "log2(x+1)")):
        v = v[np.isfinite(v) & (v > 0)]
        ax[0].hist(np.log10(v), bins=80, alpha=.6, label=lab)
    ax[0].set(xlabel="log10 varianza por gen", ylabel="genes", title="Escala de la varianza por gen")
    ax[0].legend()
    for v, lab in ((g["sk_raw"], "crudo"), (g["sk_log"], "log2(x+1)")):
        v = v[np.isfinite(v)]
        ax[1].hist(np.clip(v, -5, 30), bins=80, alpha=.6, label=lab)
    ax[1].set(xlabel="asimetría por gen (recortada a [−5, 30])", title="Asimetría por gen")
    ax[1].legend()
    for a in ax:
        coma(a)
    f.tight_layout()
    f.savefig(fig / "analisis_dispersion.png")
    plt.close(f)

    # B
    B = R["B_dimension"]
    ev = B["_ev"]
    cum = np.cumsum(ev) / ev.sum()
    f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    m = min(1000, cum.size)
    ax[0].plot(np.arange(1, m + 1), cum[:m])
    for fr, c in B["pca_componentes"].items():
        ax[0].axvline(c, ls=":", c="gray")
        ax[0].text(c, 0.05, f" {fr}: {c}", rotation=90, fontsize=7)
    ax[0].set(xscale="log", xlabel="componentes", ylabel="varianza acumulada",
              title=f"PCA (participation ratio = {B['participation_ratio']:.1f})".replace(".", ","))
    t = sorted(B["por_tipo"].items(), key=lambda kv: kv[1]["twonn"])
    ax[1].barh([k for k, _ in t], [v["twonn"] for _, v in t], color="#2563eb")
    ax[1].axvline(B["twonn"], c="#dc2626", ls="--", label=f"global {B['twonn']:.1f}".replace(".", ","))
    ax[1].set(xlabel="dimensión intrínseca TwoNN", title="Dimensión intrínseca por tipo (n ≥ 60)")
    ax[1].tick_params(axis="y", labelsize=6)
    ax[1].legend()
    for a in ax:
        coma(a)
    f.tight_layout()
    f.savefig(fig / "analisis_dimension.png")
    plt.close(f)

    # C
    C = R["C_correlacion"]
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(C["_abs_r"], bins=80, alpha=.7, density=True, label="genes reales")
    ax[0].hist(C["_abs_r_nula"], bins=80, alpha=.7, density=True, label="nula (pacientes permutados)")
    ax[0].set(xlabel="|r| entre pares de genes (2.000 más variables)", ylabel="densidad",
              title="Correlación entre dimensiones")
    ax[0].legend()
    from scipy.cluster.hierarchy import leaves_list, linkage

    M = C["_C_muestra"]
    o = leaves_list(linkage(M, "average"))
    im = ax[1].imshow(M[np.ix_(o, o)], cmap="RdBu_r", vmin=-1, vmax=1)
    ax[1].set(title="Correlación de 300 genes, ordenados por clustering", xticks=[], yticks=[])
    f.colorbar(im, ax=ax[1], fraction=.046)
    coma(ax[0])
    f.tight_layout()
    f.savefig(fig / "analisis_correlacion.png")
    plt.close(f)

    # D
    D = R["D_distancias"]
    f, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, c in (("coseno", "#2563eb"), ("l2", "#059669"), ("l1", "#7c3aed")):
        v = D[k]["_c_eff"]
        ax[0].hist(v[np.isfinite(v)], bins=50, alpha=.55, color=c, density=True,
                   label=f"{k}: mediana {D[k]['c_efectivo']['q50']:.2f}".replace(".", ","))
        ax[1].hist(D[k]["_dk"] / D[k]["_d1"], bins=50, alpha=.55, color=c, density=True, label=k)
    ax[0].set(xlabel="c efectivo = distancia mediana / distancia al 10.º vecino", ylabel="densidad",
              title="¿Qué tan lejos está «el resto» del vecindario?")
    ax[0].legend()
    ax[1].set(xlabel="d(10.º vecino) / d(1.er vecino)", title="Dispersión dentro del vecindario")
    ax[1].legend()
    for a in ax:
        coma(a)
    f.tight_layout()
    f.savefig(fig / "analisis_distancias.png")
    plt.close(f)

    # E
    E = R["E_proyeccion"]
    f, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for key, lab, mk in (("rp_pares_lejanos", "pares al azar", "o"), ("rp_pares_cercanos", "pares vecinos", "s")):
        ax[0].plot([r["k"] for r in E[key]], [r["de"] for r in E[key]], mk + "-", label=lab)
    ax[0].plot(KS, [np.sqrt(2 / k) for k in KS], "k--", label="teoría √(2/k)")
    ax[0].set(xscale="log", yscale="log", xlabel="k (dimensiones de RP)", ylabel="d.e. de ||Ωᵀx||²/(k||x||²)",
              title="Distorsión de distancias (RP)")
    ax[0].legend()
    for key, lab, mk in (("simhash_pares_lejanos", "pares al azar", "o"),
                         ("simhash_pares_cercanos", "pares vecinos", "s")):
        ax[1].plot([r["bits"] for r in E[key]], [np.degrees(r["de_error_rad"]) for r in E[key]], mk + "-", label=lab)
        ax[1].plot([r["bits"] for r in E[key]], [np.degrees(r["de_teoria_rad"]) for r in E[key]], "k:", lw=.8)
    ax[1].set(xscale="log", xlabel="bits", ylabel="d.e. del error de ángulo (°)",
              title="Error angular de SimHash (punteado: teoría)")
    ax[1].legend()
    rp, sh = E["recall10"]["rp"], E["recall10"]["simhash"]
    ax[2].errorbar([r["k"] for r in rp], [r["recall"] for r in rp], [r["de_semillas"] for r in rp],
                   fmt="o-", label="RP (coseno proyectado)")
    ax[2].errorbar([r["bits"] for r in sh], [r["recall"] for r in sh], [r["de_semillas"] for r in sh],
                   fmt="s-", label="SimHash (Hamming)")
    ax[2].set(xscale="log", ylim=(0, 1), xlabel="k o bits", ylabel="recall@10 sin re-ranking",
              title="Vecinos recuperados frente a tamaño del sketch")
    ax[2].legend()
    for a in ax:
        coma(a)
    f.tight_layout()
    f.savefig(fig / "analisis_proyeccion.png")
    plt.close(f)

    # F
    F = R["F_separabilidad"]["por_tipo"]
    t = sorted(F.items(), key=lambda kv: kv[1]["silhouette"])
    f, ax = plt.subplots(figsize=(8, 5.5))
    vals = [v["silhouette"] for _, v in t]
    ax.barh([k for k, _ in t], vals, color=["#dc2626" if v < 0 else "#2563eb" for v in vals])
    ax.axvline(R["F_separabilidad"]["silhouette_global"], c="k", ls="--", label="global")
    ax.set(xlabel="silhouette (coseno, log2 + z)", title="Separabilidad de cada tipo de cáncer")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend()
    coma(ax)
    f.tight_layout()
    f.savefig(fig / "analisis_separabilidad.png")
    plt.close(f)

    # G
    G = R["G_e2lsh"]
    f, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (key, title) in enumerate((("l2", "ℓ₂ (Gauss)"), ("l1", "ℓ₁ (Cauchy)"))):
        for qn, c in (("q25", "#93c5fd"), ("q50", "#2563eb"), ("q75", "#1e3a8a")):
            g = G[key][qn]
            cur = g["_curva"]
            ax[i].plot([r["w_sobre_R"] for r in cur], [r["rho"] for r in cur], c=c,
                       label=f"c = {g['c']:.2f} ({qn})".replace(".", ","))
            ax[i].axhline(1 / g["c"], c=c, ls=":", lw=.8)
        ax[i].axvline(4, c="#dc2626", ls="--", lw=1, label="w = 4R (usado antes)")
        ax[i].set(xlabel="w / R", ylabel="ρ", ylim=(0, 1.05), title=f"E2LSH en {title}: ρ frente a w")
        ax[i].legend(fontsize=7)
        coma(ax[i])
    f.tight_layout()
    f.savefig(fig / "analisis_e2lsh.png")
    plt.close(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gdc", nargs="?", help="carpeta de gdc-client (solo si falta la caché)")
    ap.add_argument("--cache", default=str(ROOT / "data" / "analisis"))
    ap.add_argument("--out", default=str(ROOT / "results" / "analisis"))
    ap.add_argument("--fig", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--consultas", type=int, default=1000)
    ap.add_argument("--consultas-l1", type=int, default=150)
    a = ap.parse_args()
    cache = Path(a.cache)
    if not (cache / "meta.json").exists():
        if not a.gdc:
            sys.exit("Falta la caché: pasar la carpeta de gdc-client")
        an.build_cache(a.gdc, cache, log=log)
    run(cache, Path(a.out), Path(a.fig), a.consultas, a.consultas_l1)
    log("listo")


if __name__ == "__main__":
    main()
