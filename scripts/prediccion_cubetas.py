"""Predicciones teóricas de cubetas (LSH) a partir de las distancias medidas entre pacientes (sin construir sketches).

    python scripts/prediccion_cubetas.py --src <src de origin/testing> --processed <processed/> --frozen <congeladas.json>

Para cada diapositiva: dato medido -> fórmula teórica -> predicción.
- Ángulos consulta-base (validación vs train) y 10 vecinos reales.
- P_cand(θ) = 1 - (1 - (1 - θ/π)^r)^L (SimHash por bandas) y su versión E2LSH gaussiano (Datar et al., 2004).
- Ruido de ordenar con proyección aleatoria de m dimensiones: σ_θ = sqrt(2/m)·tan(θ/2).
Salida: ``results/analisis/prediccion_cubetas.json`` y ``results/figures/cub_pred_*.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROSA, VINO, GRIS, NEGRO = "#d4316d", "#761237", "#cfc6bf", "#222222"
M = 512


def pcand_simhash(theta_deg, L, r):
    p = 1 - np.asarray(theta_deg, dtype=np.float64) / 180.0
    return 1 - (1 - p ** r) ** L


def p_gauss(c, w):
    """Probabilidad de colisión de una función E2LSH gaussiana (p = 2) a distancia c con ancho w."""
    c = np.maximum(np.asarray(c, dtype=np.float64), 1e-9)
    u = w / c
    phi = 0.5 * (1 + np.vectorize(math.erf)(-u / math.sqrt(2)))
    return 1 - 2 * phi - (2 / (math.sqrt(2 * math.pi) * u)) * (1 - np.exp(-u ** 2 / 2))


def pcand_e2lsh(theta_deg, L, r, w):
    c = 2 * np.sin(np.radians(theta_deg) / 2)
    return 1 - (1 - p_gauss(c, w) ** r) ** L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    from tcgaknn import experimento_streaming as ex  # noqa: E402

    plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                         "legend.fontsize": 19, "axes.spines.top": False, "axes.spines.right": False})
    data = ex._phase(a.processed, "val", verify_hash=False)
    base, q, lab = data["order"], data["query"], data["labels"]
    n, nq = base.size, q.size
    yb, yq = lab[base], lab[q]
    truth, _, _ = ex._truth(data, n, 10, "cosine")
    S = np.asarray(data["G"][:, :n], dtype=np.float32) / (np.sqrt(data["sq"][q])[:, None] * np.sqrt(data["sq"][base])[None, :])
    ang = np.degrees(np.arccos(np.clip(S, -1, 1))).astype(np.float32)
    ang_nn = np.take_along_axis(ang, truth, axis=1)  # (nq, 10) ordenados por cercanía
    mask = np.ones_like(ang, dtype=bool)
    np.put_along_axis(mask, truth, False, axis=1)
    rest = ang[mask]
    out: dict = {"n_base": int(n), "n_consultas": int(nq)}
    bins = np.arange(20, 124, 2.0)
    fig_kw = dict(figsize=(13.33, 6.2))

    # ------------------------------------------------------------ p. 4: dato medido
    fig, ax = plt.subplots(**fig_kw)
    ax.hist(rest, bins=bins, density=True, color=GRIS, label="resto de la base")
    ax.hist(ang_nn.ravel(), bins=bins, density=True, color=ROSA, alpha=.85, label="10 vecinos reales")
    mv, mr = float(np.median(ang_nn)), float(np.median(rest))
    ax.axvline(mv, color=VINO, lw=3, ls="--")
    ax.axvline(mr, color=NEGRO, lw=3, ls="--")
    ax.text(mv - 1, ax.get_ylim()[1] * .55, f"{mv:.0f}°", color=VINO, fontsize=24, fontweight="bold", ha="right")
    ax.text(mr + 1, ax.get_ylim()[1] * .55, f"{mr:.0f}°", color=NEGRO, fontsize=24, fontweight="bold")
    ax.set_xlabel("ángulo entre el paciente consultado y otro (°)")
    ax.set_ylabel("densidad")
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_pred_angulos.png", dpi=120)
    plt.close(fig)
    out["angulos"] = {"vecinos_p5_p50_p95": [float(np.percentile(ang_nn, p)) for p in (5, 50, 95)],
                      "resto_p5_p50_p95": [float(np.percentile(rest, p)) for p in (5, 50, 95)]}

    # ------------------------------------------------------------ p. 9: curva S sobre los datos
    pred = {}
    for L, r in ((16, 6), (32, 6)):
        pc = pcand_simhash(ang, L, r)
        pred[f"{L}x{r}"] = {"cobertura_pred": float(pcand_simhash(ang_nn, L, r).mean()), "candidatos_pred": float(pc.mean())}
    out["simhash_pred"] = pred
    fig, ax = plt.subplots(**fig_kw)
    ax.hist(rest, bins=bins, density=True, color=GRIS, label="resto de la base")
    ax.hist(ang_nn.ravel(), bins=bins, density=True, color=ROSA, alpha=.85, label="10 vecinos reales")
    ax.set_yticks([])
    ax.set_ylabel("densidad de pacientes")
    ax.set_xlabel("ángulo entre el paciente consultado y otro (°)")
    ax2 = ax.twinx()
    th = np.arange(20, 121, 1.0)
    for (L, r), col in (((16, 6), VINO), ((32, 6), NEGRO)):
        ax2.plot(th, 100 * pcand_simhash(th, L, r), color=col, lw=4, label=f"{L} × {r}")
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("% que comparte alguna cubeta")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=4, fontsize=18, columnspacing=1.2)
    ax.set_xlim(20, 120)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_pred_curva.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------ p. 10: ruido de ordenar con la firma
    sig = lambda t: np.sqrt(2.0 / M) * np.tan(np.radians(t) / 2)  # rad, ruido del ángulo estimado
    th10 = ang_nn[:, -1]
    s10 = np.degrees(sig(th10))
    comp = np.array([np.sum(np.abs(ang[i] - th10[i]) <= 2 * s10[i]) for i in range(nq)])
    fig, ax = plt.subplots(**fig_kw)
    ax.hist(comp, bins=np.arange(0, comp.max() + 6, 5), color=ROSA)
    med = float(np.median(comp))
    ax.axvline(med, color=NEGRO, lw=3, ls="--")
    ax.text(med + 2, ax.get_ylim()[1] * .9, f"mediana {med:.0f}", fontsize=22, fontweight="bold")
    ax.set_xlabel("pacientes tan cerca como el 10.º vecino, dentro del error de la firma (±2σ)")
    ax.set_ylabel("consultas")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_pred_orden.png", dpi=120)
    plt.close(fig)
    rng = np.random.default_rng(2026)
    K = 8

    def recall_mc(L=None, r=None) -> float:
        rec = []
        for i in range(nq):
            a_i = ang[i].astype(np.float64)
            for _ in range(K):
                member = np.ones(n, dtype=bool) if L is None else rng.random(n) < pcand_simhash(a_i, L, r)
                noisy = a_i + np.degrees(sig(a_i)) * rng.standard_normal(n)
                noisy = np.where(member, noisy, np.inf)
                top = np.argpartition(noisy, 10)[:10]
                top = top[np.isfinite(noisy[top])]
                rec.append(np.isin(top, truth[i]).sum() / 10)
        return float(np.mean(rec))

    out["orden"] = {"sigma_theta_10_mediana_grados": float(np.median(s10)), "competidores_mediana": med,
                    "recall_pred_toda_la_base_m512": recall_mc(), "recall_pred_32x6_m512": recall_mc(32, 6),
                    "recall_pred_16x6_m512": recall_mc(16, 6)}
    print(out["orden"], flush=True)

    # ------------------------------------------------------------ p. 11: tipos y pares
    pares = [("GBM", "GBM"), ("GBM", "LGG"), ("READ", "READ"), ("READ", "COAD"), ("PRAD", "PRAD"), ("PRAD", "LAML")]
    res = []
    for A, B in pares:
        qa = np.flatnonzero(yq == A)
        bb = np.flatnonzero(yb == B)
        aa = ang[np.ix_(qa, bb)].ravel()
        res.append({"consulta": A, "base": B, "n_pares": int(aa.size), "angulo_mediano": float(np.median(aa)),
                    "p_cubeta_16x6": float(pcand_simhash(aa, 16, 6).mean()), "p_cubeta_32x6": float(pcand_simhash(aa, 32, 6).mean())})
    out["pares"] = res
    fig, ax = plt.subplots(**fig_kw)
    etiquetas = [f"{r_['consulta']} → {r_['base']}" for r_ in res]
    y = np.arange(len(res))[::-1]
    cols = [ROSA if r_["consulta"] == r_["base"] else VINO for r_ in res]
    ax.barh(y, [100 * r_["p_cubeta_16x6"] for r_ in res], color=cols, height=.68)
    for yi, r_ in zip(y, res):
        ax.text(100 * r_["p_cubeta_16x6"] + 1.2, yi, f"{100 * r_['p_cubeta_16x6']:.0f} %  ({r_['angulo_mediano']:.0f}°)", va="center", fontsize=20)
    ax.set_yticks(y, etiquetas)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de pares en alguna cubeta común (16 × 6)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ROSA, label="mismo tipo"), Patch(color=VINO, label="tipos distintos")], frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_pred_pares.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------ p. 12: E2LSH gaussiano (teoría)
    w_ref = [b["w_reference"] for b in json.load(open(a.frozen))["selected_by_size"] if b["n"] == n][0]["e2lsh_p2"]
    R = float(np.median(2 * np.sin(np.radians(ang_nn[:, -1]) / 2)))  # distancia al 10.º vecino (vectores unitarios)
    c_ef = float(np.median(2 * np.sin(np.radians(ang) / 2)) / R)
    w_opt = 3.25 * R
    p1, p2 = float(p_gauss(R, w_ref)), float(p_gauss(c_ef * R, w_ref))
    rho = math.log(1 / p1) / math.log(1 / p2)
    pr = {}
    k_t = math.log(n) / math.log(1 / float(p_gauss(c_ef * R, w_opt)))
    L_t = n ** (math.log(1 / float(p_gauss(R, w_opt))) / math.log(1 / float(p_gauss(c_ef * R, w_opt))))
    for nombre, w, LL, rr in (("w_equipo", w_ref, 32, 4), ("teorico", w_opt, int(round(L_t)), int(round(k_t)))):
        pr[nombre] = {"w": float(w), "w_sobre_R": float(w / R), "L": LL, "r": rr,
                      "cobertura_pred": float(pcand_e2lsh(ang_nn, LL, rr, w).mean()),
                      "candidatos_pred": float(pcand_e2lsh(ang, LL, rr, w).mean())}
    out["e2lsh"] = {"R": R, "c_efectivo": c_ef, "p1_w_equipo": p1, "p2_w_equipo": p2, "rho_w_equipo": rho, **pr,
                    "k_teorico": k_t, "L_teorico": L_t}
    fig, ax = plt.subplots(**fig_kw)
    ax.hist(rest, bins=bins, density=True, color=GRIS, label="resto de la base")
    ax.hist(ang_nn.ravel(), bins=bins, density=True, color=ROSA, alpha=.85, label="10 vecinos reales")
    ax.set_yticks([])
    ax.set_ylabel("densidad de pacientes")
    ax.set_xlabel("ángulo entre el paciente consultado y otro (°)")
    ax2 = ax.twinx()
    ax2.plot(th, 100 * pcand_e2lsh(th, 32, 4, w_ref), color=VINO, lw=4, label="w = R, 32 × 4 (equipo)")
    ax2.plot(th, 100 * pcand_e2lsh(th, pr["teorico"]["L"], pr["teorico"]["r"], w_opt), color=NEGRO, lw=4, ls="--",
             label=f"w = 3,25 R, {pr['teorico']['L']} × {pr['teorico']['r']} (teórico)")
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("% que comparte alguna cubeta")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=18, columnspacing=1.2)
    ax.set_xlim(20, 120)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_pred_e2lsh.png", dpi=120)
    plt.close(fig)

    (ROOT / "results" / "analisis" / "prediccion_cubetas.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
