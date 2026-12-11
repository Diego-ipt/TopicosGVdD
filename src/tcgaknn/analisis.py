"""Análisis preliminar de la expresión génica para cruzar con los experimentos.

La cohorte es la de ``cohorte_validada.build_cohort`` (A1+A2+A3, una alícuota
aprobada por paciente; mismo criterio que la rama ``correcciones``). Es un
análisis descriptivo de los datos: usa toda la cohorte, sin partición
train/val/test. Las medidas basadas en vecinos toman un subconjunto
estratificado de pacientes como consultas contra el resto (sin incluirse).

Bloques:

A. Dispersión y forma por gen (crudo frente a log2).
B. Dimensión intrínseca: espectro PCA, TwoNN y MLE de Levina–Bickel.
C. Efecto entre dimensiones: correlación entre genes, número efectivo de
   dimensiones y aporte de los genes de mayor varianza a la distancia.
D. Concentración de distancias y c efectivo (vecino 10.º frente a la mediana).
E. Sensibilidad a la proyección: distorsión de RP y error angular de SimHash
   frente a la teoría; recall@10 frente a k o bits, con varias semillas.
F. Separabilidad por tipo: silhouette, k-NN exacto y comparación de
   transformaciones (``as_is`` frente a log2).
G. E2LSH: p₁, p₂, ρ, k y L en función de w con las fórmulas cerradas de
   Datar et al. (2004).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# --------------------------------------------------------------------------
# Carga: una pasada del stream a una matriz en caché
# --------------------------------------------------------------------------


def build_cache(root: Path | str, cache: Path | str, *, seed: int = 2026,
                log: Callable[[str], None] = print) -> dict[str, Any]:
    """Lee A1 una vez y guarda genes × pacientes (crudo, float32) de la cohorte."""
    from .cohorte_validada import build_cohort, save_audit
    from .stream import StreamService

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows: list[np.ndarray] = []
    genes: list[str] = []
    t0 = time.perf_counter()
    cohort = None
    for rec in StreamService(root, data_types=["expression"]):
        if rec.kind == "schema":
            cohort = build_cohort(rec.fields["columns"], root)
            cols = cohort.columns
            log(f"  cohorte: {cols.size:,} pacientes de {len(rec.fields['columns']):,} columnas")
            continue
        if rec.kind != "feature_row" or cohort is None:
            continue
        rows.append(rec.values[cols].astype(np.float32))
        genes.append(rec.key)
        if len(rows) % 4000 == 0:
            log(f"  {len(rows):,} genes, {time.perf_counter() - t0:,.0f} s")
    if cohort is None:
        raise ValueError("El stream no entregó el esquema de expresión")
    X = np.stack(rows)
    np.save(cache / "X_raw_genes.npy", X)
    save_audit(cohort.audit, cache / "auditoria_muestras.csv")
    meta = {"genes": genes, "patients": cohort.patient_ids, "samples": cohort.sample_ids,
            "labels": cohort.labels.tolist(), "seed": seed,
            "razones_exclusion": dict(Counter(r["reason"] for r in cohort.audit)),
            "segundos_pasada": time.perf_counter() - t0}
    (cache / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    log(f"  matriz {X.shape[0]:,} genes × {X.shape[1]:,} pacientes en {meta['segundos_pasada']:,.0f} s")
    return load_cache(cache)


def load_cache(cache: Path | str) -> dict[str, Any]:
    cache = Path(cache)
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    return {"X": np.load(cache / "X_raw_genes.npy", mmap_mode="r"), "y": np.asarray(meta["labels"]),
            "meta": meta}


def query_sample(y: np.ndarray, n: int, seed: int = 0, min_per_class: int = 2) -> np.ndarray:
    """Pacientes consulta estratificados por tipo (el resto es la base)."""
    from .perfil import stratified_allocation

    rng = np.random.default_rng(seed)
    alloc = stratified_allocation(Counter(y.tolist()), n)
    out = []
    for t, m in alloc.items():
        pos = np.flatnonzero(y == t)
        m = min(max(m, min_per_class), pos.size - 1)
        if m > 0:
            out.extend(rng.choice(pos, m, replace=False).tolist())
    return np.sort(np.asarray(out, dtype=np.int64))


# --------------------------------------------------------------------------
# Preprocesamiento
# --------------------------------------------------------------------------


def log2clip(x: np.ndarray) -> np.ndarray:
    return np.log2(np.maximum(x, 0) + 1)


def fit_transform(X_genes: np.ndarray, train: np.ndarray, *, transform: str = "log2",
                  zscore: bool = True, chunk: int = 2000) -> tuple[np.ndarray, dict[str, Any]]:
    """Devuelve pacientes × genes estandarizados con los estadísticos de ``train``
    (índices de pacientes; en este análisis, toda la cohorte); NA → media del gen.

    Se descartan genes con varianza 0 o con menos de 2 valores finitos.
    """
    G, N = X_genes.shape
    keep, mu, sd = [], [], []
    for a in range(0, G, chunk):
        B = np.asarray(X_genes[a:a + chunk], dtype=np.float64)
        if transform == "log2":
            B = log2clip(B)
        T = B[:, train]
        n_fin = np.isfinite(T).sum(1)
        m = np.nanmean(np.where(n_fin[:, None] > 0, T, 0.0), axis=1)
        s = np.nanstd(np.where(n_fin[:, None] > 0, T, 0.0), axis=1)
        ok = (n_fin >= 2) & (s > 0)
        keep.append(np.flatnonzero(ok) + a)
        mu.append(m[ok])
        sd.append(s[ok])
    keep_i = np.concatenate(keep)
    mu_a, sd_a = np.concatenate(mu), np.concatenate(sd)
    Z = np.empty((N, keep_i.size), dtype=np.float32)
    for a in range(0, keep_i.size, chunk):
        idx = keep_i[a:a + chunk]
        B = np.asarray(X_genes[idx], dtype=np.float64)
        if transform == "log2":
            B = log2clip(B)
        m, s = mu_a[a:a + chunk, None], sd_a[a:a + chunk, None]
        B = np.where(np.isfinite(B), B, m)
        Z[:, a:a + chunk] = ((B - m) / s if zscore else B).T
    info = {"genes_entrada": int(G), "genes_usados": int(keep_i.size), "transform": transform, "zscore": zscore,
            "_keep": keep_i}
    return Z, info


def unit_rows(A: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.where(n > 0, n, 1)


def sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distancias euclidianas al cuadrado A × B (float32, sin copiar las entradas; recortadas en 0)."""
    A = np.asarray(A, dtype=np.float32)
    B = A if B is A else np.asarray(B, dtype=np.float32)
    na = np.einsum("ij,ij->i", A, A, dtype=np.float64).astype(np.float32)
    nb = na if B is A else np.einsum("ij,ij->i", B, B, dtype=np.float64).astype(np.float32)
    d = A @ B.T
    d *= -2
    d += na[:, None]
    d += nb[None, :]
    np.maximum(d, 0, out=d)
    return d


def l1_dists(A: np.ndarray, B: np.ndarray, chunk: int = 1) -> np.ndarray:
    out = np.empty((A.shape[0], B.shape[0]))
    for i in range(0, A.shape[0], chunk):
        out[i:i + chunk] = np.abs(A[i:i + chunk, None, :] - B[None, :, :]).sum(2)
    return out


# --------------------------------------------------------------------------
# A. Dispersión y forma
# --------------------------------------------------------------------------


def _skew(B: np.ndarray) -> np.ndarray:
    m = np.nanmean(B, 1, keepdims=True)
    s = np.nanstd(B, 1)
    m3 = np.nanmean((B - m) ** 3, 1)
    return np.where(s > 0, m3 / np.where(s > 0, s, 1) ** 3, 0.0)


def dispersion(X_genes: np.ndarray, train: np.ndarray, chunk: int = 2000) -> dict[str, Any]:
    G = X_genes.shape[0]
    var_raw, var_log, mean_raw, cv, zeros, nas, neg, sk_raw, sk_log = ([] for _ in range(9))
    for a in range(0, G, chunk):
        R = np.asarray(X_genes[a:a + chunk][:, train], dtype=np.float64)
        L = log2clip(R)
        nas.append(np.isnan(R).mean(1))
        zeros.append((R == 0).mean(1))
        neg.append((R < 0).mean(1))
        m = np.nanmean(R, 1)
        v = np.nanvar(R, 1)
        mean_raw.append(m)
        var_raw.append(v)
        cv.append(np.where(m > 0, np.sqrt(v) / np.where(m > 0, m, 1), np.nan))
        var_log.append(np.nanvar(L, 1))
        sk_raw.append(_skew(R))
        sk_log.append(_skew(L))
    cat = {k: np.concatenate(v) for k, v in dict(var_raw=var_raw, var_log=var_log, mean_raw=mean_raw, cv=cv,
                                                  zeros=zeros, nas=nas, neg=neg, sk_raw=sk_raw,
                                                  sk_log=sk_log).items()}

    def top_share(v: np.ndarray, frac: float) -> float:
        v = np.sort(np.nan_to_num(v))[::-1]
        return float(v[: max(1, int(len(v) * frac))].sum() / v.sum())

    q = lambda a, p: float(np.nanquantile(a, p))  # noqa: E731
    return {
        "genes": int(G), "pacientes": int(train.size),
        "na_celdas": float(np.mean(cat["nas"])), "genes_con_na": int((cat["nas"] > 0).sum()),
        "genes_varianza_cero": int((np.nan_to_num(cat["var_raw"]) == 0).sum()),
        "ceros_celdas": float(np.mean(cat["zeros"])), "negativos_celdas": float(np.mean(cat["neg"])),
        "max_crudo": float(np.nanmax(cat["mean_raw"])),
        "cuota_varianza_top1": {"crudo": top_share(cat["var_raw"], 0.01), "log2": top_share(cat["var_log"], 0.01)},
        "cuota_varianza_top10": {"crudo": top_share(cat["var_raw"], 0.10), "log2": top_share(cat["var_log"], 0.10)},
        "var_q99_q01": {"crudo": q(cat["var_raw"], .99) / max(q(cat["var_raw"], .01), 1e-12),
                        "log2": q(cat["var_log"], .99) / max(q(cat["var_log"], .01), 1e-12)},
        "asimetria_mediana": {"crudo": q(cat["sk_raw"], .5), "log2": q(cat["sk_log"], .5)},
        "cv_mediano": q(cat["cv"], .5),
        "_por_gen": cat,
    }


# --------------------------------------------------------------------------
# B y C. Dimensión intrínseca y efecto entre dimensiones
# --------------------------------------------------------------------------


def pca_spectrum(Z_train: np.ndarray) -> np.ndarray:
    """Autovalores (descendentes) de la covarianza vía la matriz de Gram n × n."""
    C = np.asarray(Z_train, dtype=np.float32)
    C = C - C.mean(0, dtype=np.float64).astype(np.float32)
    Gm = (C @ C.T).astype(np.float64) / (C.shape[0] - 1)
    del C
    ev = np.linalg.eigvalsh(Gm)[::-1]
    return np.maximum(ev, 0)


def components_for(ev: np.ndarray, fracs: Sequence[float] = (0.5, 0.8, 0.9, 0.95)) -> dict[str, int]:
    c = np.cumsum(ev) / ev.sum()
    return {f"{int(f * 100)}%": int(np.searchsorted(c, f) + 1) for f in fracs}


def participation_ratio(ev: np.ndarray) -> float:
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def _knn_sorted(D2: np.ndarray, k: int, exclude_self: bool) -> np.ndarray:
    D = D2.copy()
    if exclude_self:
        np.fill_diagonal(D, np.inf)
    part = np.partition(D, k, axis=1)[:, :k]
    return np.sqrt(np.sort(part, axis=1))


def twonn(D2: np.ndarray, exclude_self: bool = True) -> float:
    """Dimensión intrínseca TwoNN (Facco et al. 2017), estimador de máxima verosimilitud."""
    r = _knn_sorted(D2, 2, exclude_self)
    ok = r[:, 0] > 0
    mu = r[ok, 1] / r[ok, 0]
    mu = mu[mu > 1]
    return float(mu.size / np.log(mu).sum())


def levina_bickel(D2: np.ndarray, k: int = 10, exclude_self: bool = True) -> float:
    """MLE de Levina–Bickel (2005) con la corrección de MacKay–Ghahramani."""
    T = _knn_sorted(D2, k, exclude_self)
    T = T[(T > 0).all(1)]
    inv = np.log(T[:, -1:] / T[:, :-1]).sum(1) / (k - 1)
    return float(1 / inv.mean())


def gene_correlation(Z_train: np.ndarray, var_raw_genes: np.ndarray | None = None, top: int = 2000,
                     seed: int = 0) -> dict[str, Any]:
    """Correlación entre los ``top`` genes de mayor varianza (log2) de train."""
    var = Z_train.var(0) if var_raw_genes is None else var_raw_genes
    top = min(top, Z_train.shape[1])
    idx = np.argsort(var)[::-1][:top]
    C = np.corrcoef(Z_train[:, idx].T.astype(np.float64))
    iu = np.triu_indices(top, 1)
    r = np.abs(C[iu])
    ev = np.linalg.eigvalsh(C)[::-1]
    rng = np.random.default_rng(seed)
    Zs = rng.permuted(Z_train[:, idx], axis=0)  # nula: genes independientes
    rn = np.abs(np.corrcoef(Zs.T.astype(np.float64))[iu])
    return {
        "genes": int(top),
        "abs_r_media": float(r.mean()), "abs_r_q90": float(np.quantile(r, .9)),
        "frac_abs_r_mayor_05": float((r > 0.5).mean()), "frac_abs_r_mayor_07": float((r > 0.7).mean()),
        "nula_abs_r_media": float(rn.mean()), "nula_frac_abs_r_mayor_05": float((rn > 0.5).mean()),
        "pr_genes_correlacion": participation_ratio(np.maximum(ev, 0)),
        "componentes_90%_correlacion": int(np.searchsorted(np.cumsum(ev) / ev.sum(), .9) + 1),
        "_abs_r": r[rng.choice(r.size, min(r.size, 200_000), replace=False)],
        "_abs_r_nula": rn[rng.choice(rn.size, min(rn.size, 200_000), replace=False)],
        "_orden": idx,
        "_C_muestra": C[:300, :300],
    }


def distance_share(L_rows: np.ndarray, pairs: np.ndarray, fracs: Sequence[float] = (0.01, 0.1)) -> dict[str, float]:
    """Fracción de la distancia² aportada por los genes de mayor varianza (en las columnas dadas)."""
    var = L_rows.var(0)
    order = np.argsort(var)[::-1]
    D = (L_rows[pairs[:, 0]] - L_rows[pairs[:, 1]]).astype(np.float64) ** 2
    tot = D.sum(1)
    out = {}
    for f in fracs:
        top = order[: max(1, int(len(order) * f))]
        out[f"top{int(f * 100)}%"] = float(np.median(D[:, top].sum(1) / tot))
    return out


# --------------------------------------------------------------------------
# D. Concentración de distancias y c efectivo
# --------------------------------------------------------------------------


def distance_profile(D: np.ndarray, k: int = 10) -> dict[str, Any]:
    """D: distancias consulta × base (no al cuadrado). Por consulta: d1, dk, mediana, máx."""
    Ds = np.sort(D, axis=1)
    d1, dk, med, dmax = Ds[:, 0], Ds[:, k - 1], np.median(Ds, 1), Ds[:, -1]
    c_eff = med / np.where(dk > 0, dk, np.nan)
    contrast = (dmax - d1) / np.where(d1 > 0, d1, np.nan)
    q = lambda a: {f"q{int(p * 100)}": float(np.nanquantile(a, p)) for p in (.1, .25, .5, .75, .9)}  # noqa: E731
    return {"c_efectivo": q(c_eff), "contraste_relativo": q(contrast),
            "dk_sobre_d1": q(dk / np.where(d1 > 0, d1, np.nan)),
            "cv_distancias": float(np.median(Ds.std(1) / Ds.mean(1))),
            "_c_eff": c_eff, "_dk": dk, "_med": med, "_d1": d1}


def hubness(D2_base: np.ndarray, k: int = 10) -> dict[str, float]:
    D = D2_base.copy()
    np.fill_diagonal(D, np.inf)
    nb = np.argpartition(D, k, axis=1)[:, :k]
    Nk = np.bincount(nb.ravel(), minlength=D.shape[0]).astype(float)
    s = Nk.std()
    return {"asimetria_Nk": float(((Nk - Nk.mean()) ** 3).mean() / s ** 3) if s else 0.0,
            "max_Nk": int(Nk.max()), "frac_anti_hubs": float((Nk == 0).mean()), "k": k}


# --------------------------------------------------------------------------
# E. Sensibilidad a la proyección
# --------------------------------------------------------------------------


def rp_matrix(d: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((d, k)).astype(np.float32)


def rp_distortion(A: np.ndarray, B: np.ndarray, ks: Sequence[int], seeds: Sequence[int]) -> list[dict[str, Any]]:
    """Razón ||Ωᵀ(a−b)||²/(k·||a−b||²) en pares (a_i, b_i); la teoría da media 1 y d.e. √(2/k)."""
    diff = (A - B).astype(np.float32)
    true = (diff.astype(np.float64) ** 2).sum(1)
    out = []
    for k in ks:
        ratios = []
        for s in seeds:
            P = diff @ rp_matrix(A.shape[1], k, s)
            ratios.append((P.astype(np.float64) ** 2).sum(1) / (k * true))
        r = np.concatenate(ratios)
        out.append({"k": int(k), "media": float(r.mean()), "de": float(r.std()), "de_teoria": math.sqrt(2 / k),
                    "q05": float(np.quantile(r, .05)), "q95": float(np.quantile(r, .95)),
                    "frac_error_mayor_10%": float((np.abs(r - 1) > 0.1).mean())})
    return out


def simhash_angle_error(A: np.ndarray, B: np.ndarray, bits: Sequence[int], seeds: Sequence[int]) -> list[dict[str, Any]]:
    """Error de θ̂ = π·(bits distintos)/b frente a θ; teoría: d.e. = π·√(p(1−p)/b), p = θ/π."""
    Au, Bu = unit_rows(A.astype(np.float64)), unit_rows(B.astype(np.float64))
    theta = np.arccos(np.clip((Au * Bu).sum(1), -1, 1))
    out = []
    for b in bits:
        errs = []
        for s in seeds:
            Om = rp_matrix(A.shape[1], b, 10_000 + s)
            ham = ((A @ Om) > 0) != ((B @ Om) > 0)
            errs.append(np.pi * ham.mean(1) - theta)
        e = np.concatenate(errs)
        p = theta / np.pi
        out.append({"bits": int(b), "error_abs_medio_rad": float(np.abs(e).mean()),
                    "de_error_rad": float(e.std()),
                    "de_teoria_rad": float(np.mean(np.pi * np.sqrt(p * (1 - p) / b))),
                    "theta_mediano_grados": float(np.degrees(np.median(theta)))})
    return out


def recall_at_k(true_nb: np.ndarray, approx_nb: np.ndarray) -> float:
    k = true_nb.shape[1]
    return float(np.mean([len(set(a) & set(t)) / k for a, t in zip(approx_nb, true_nb)]))


def topk(D: np.ndarray, k: int) -> np.ndarray:
    nb = np.argpartition(D, k, axis=1)[:, :k]
    order = np.take_along_axis(D, nb, 1).argsort(1)
    return np.take_along_axis(nb, order, 1)


def projection_recall(Zq: np.ndarray, Zb: np.ndarray, true_nb: np.ndarray, *, ks: Sequence[int],
                      bits: Sequence[int], seeds: Sequence[int], k: int = 10) -> dict[str, list[dict[str, Any]]]:
    """recall@k del k-NN coseno en el espacio proyectado (RP) y en Hamming (SimHash), sin re-ranking."""
    rp, sh = [], []
    for kk in ks:
        vals = []
        for s in seeds:
            Om = rp_matrix(Zq.shape[1], kk, s)
            Pq, Pb = unit_rows(Zq @ Om), unit_rows(Zb @ Om)
            vals.append(recall_at_k(true_nb, topk(-(Pq @ Pb.T), k)))
        rp.append({"k": int(kk), "recall": float(np.mean(vals)), "de_semillas": float(np.std(vals))})
    for b in bits:
        vals = []
        for s in seeds:
            Om = rp_matrix(Zq.shape[1], b, 10_000 + s)
            Hq, Hb = (Zq @ Om) > 0, (Zb @ Om) > 0
            ham = Hq.astype(np.float32) @ (~Hb).astype(np.float32).T + (~Hq).astype(np.float32) @ Hb.astype(np.float32).T
            ham = ham + np.random.default_rng(s).random(ham.shape) * 1e-3  # desempate aleatorio
            vals.append(recall_at_k(true_nb, topk(ham, k)))
        sh.append({"bits": int(b), "recall": float(np.mean(vals)), "de_semillas": float(np.std(vals))})
    return {"rp": rp, "simhash": sh}


# --------------------------------------------------------------------------
# F. Separabilidad por tipo
# --------------------------------------------------------------------------


def knn_vote_eval(D: np.ndarray, y_base: np.ndarray, y_q: np.ndarray, ks: Sequence[int] = (1, 5, 10)) -> dict[str, Any]:
    from sklearn.metrics import f1_score

    out = {}
    nb = topk(D, max(ks))
    for k in ks:
        pred = []
        for row in y_base[nb[:, :k]]:
            c = Counter(row.tolist())
            top = max(c.values())
            pred.append(next(l for l in row if c[l] == top))  # empate → el más cercano
        pred = np.asarray(pred)
        out[f"k{k}"] = {"exactitud": float((pred == y_q).mean()),
                        "f1_macro": float(f1_score(y_q, pred, average="macro", zero_division=0))}
    out["pureza@5"] = float((y_base[nb[:, :5]] == y_q[:, None]).mean())
    out["_pred1"] = y_base[nb[:, 0]]
    return out


def separability(D2_train: np.ndarray, y: np.ndarray, min_n: int = 10) -> dict[str, Any]:
    from sklearn.metrics import silhouette_samples

    D = np.sqrt(D2_train)
    np.fill_diagonal(D, 0)
    sil = silhouette_samples(D, y, metric="precomputed")
    per = {}
    for t in sorted(set(y.tolist())):
        m = y == t
        if m.sum() < min_n:
            continue
        intra = D[np.ix_(m, m)][np.triu_indices(int(m.sum()), 1)].mean()
        inter = D[np.ix_(m, ~m)].mean()
        per[t] = {"n": int(m.sum()), "silhouette": float(sil[m].mean()), "intra": float(intra),
                  "inter": float(inter), "razon_intra_inter": float(intra / inter)}
    return {"silhouette_global": float(sil.mean()), "por_tipo": per}


def confused_pairs(y_true: np.ndarray, y_pred: np.ndarray, top: int = 10) -> list[dict[str, Any]]:
    c = Counter((a, b) for a, b in zip(y_true.tolist(), y_pred.tolist()) if a != b)
    return [{"real": a, "predicho": b, "n": n} for (a, b), n in c.most_common(top)]


# --------------------------------------------------------------------------
# G. E2LSH: p(c), ρ(w), k y L (Datar et al. 2004, §4.1)
# --------------------------------------------------------------------------


def _Phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def p_collision(dist: float, w: float, p: int = 2) -> float:
    """Pr[h(u)=h(v)] para ||u−v||ₚ = dist y ancho de celda w (fórmulas cerradas)."""
    if dist <= 0:
        return 1.0
    u = w / dist
    if p == 2:
        return 1 - 2 * _Phi(-u) - 2 / (math.sqrt(2 * math.pi) * u) * (1 - math.exp(-u * u / 2))
    if p == 1:
        return 2 / math.pi * math.atan(u) - 1 / (math.pi * u) * math.log(1 + u * u)
    raise ValueError("Solo p = 1 (Cauchy) o p = 2 (Gauss)")


def e2lsh_params(R: float, c: float, w: float, n: int, p: int = 2) -> dict[str, float]:
    p1, p2 = p_collision(R, w, p), p_collision(c * R, w, p)
    rho = math.log(1 / p1) / math.log(1 / p2)
    k = math.log(n) / math.log(1 / p2)
    return {"w_sobre_R": w / R, "p1": p1, "p2": p2, "rho": rho, "k": k, "L": n ** rho}


def rho_curve(c: float, w_over_R: Sequence[float], n: int, p: int = 2) -> list[dict[str, float]]:
    return [e2lsh_params(1.0, c, float(w), n, p) for w in w_over_R]


# --------------------------------------------------------------------------
# Utilidades de salida
# --------------------------------------------------------------------------


def public(d: Any) -> Any:
    """Quita las claves privadas (``_…``) y convierte numpy a tipos JSON."""
    if isinstance(d, dict):
        return {k: public(v) for k, v in d.items() if not str(k).startswith("_")}
    if isinstance(d, (list, tuple)):
        return [public(v) for v in d]
    if isinstance(d, np.generic):
        return d.item()
    if isinstance(d, float) and not math.isfinite(d):
        return None
    return d
