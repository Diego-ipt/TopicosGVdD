"""Cubetas (buckets) de LSH coseno sobre la cohorte del equipo: reparto, colisión, cobertura y re-ranking.

    python scripts/analisis_cubetas.py --src <carpeta con src/ de origin/testing> --processed <carpeta processed/>

Solo VALIDACIÓN: base = train (6.459 pacientes), consultas = validación (1.384). Usa el mismo código de
``origin/testing`` (``experimento_streaming``, ``BandedLSH``) para reproducir su protocolo. Verificación de
paridad contra ``diagnostico_rerank_val.csv`` (recall con orden comprimido / exacto de 16×6, 32×6 y 16×4).

Por lotes y con poca memoria: la matriz consulta×base ocupa ≈36 MB (float32).
Salida: ``results/analisis/cubetas.json`` y ``results/analisis/cubetas_arrays.npz``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
K = 10
CONFIGS_PARIDAD = {(16, 6): (0.6830924855491328, 0.8559248554913296), (32, 6): (0.7250722543352601, 0.9646676300578034),
                   (16, 4): (0.7312861271676301, 0.9814306358381503)}
REJILLA_L = (4, 8, 16, 32, 64)
REJILLA_R = (4, 5, 6, 7, 8)
BINS = np.arange(20, 124, 4.0)  # grados


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--processed", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    from tcgaknn import experimento_streaming as ex  # noqa: E402
    from tcgaknn.algoritmos.coseno.lsh import BandedLSH, s_curve  # noqa: E402
    from tcgaknn.algoritmos.evaluacion import recall_at_k  # noqa: E402

    data = ex._phase(a.processed, "val", verify_hash=False)
    base, q, lab = data["order"], data["query"], data["labels"]
    n, nq = base.size, q.size
    yb, yq = lab[base], lab[q]
    log(f"base {n}, consultas {nq}, tipos {len(data['classes'])}; dataset {data['meta'].get('dataset_id', '?')[:12]}")

    truth, _, _ = ex._truth(data, n, K, "cosine")
    S = np.asarray(data["G"][:, :n], dtype=np.float32) / (np.sqrt(data["sq"][q])[:, None] * np.sqrt(data["sq"][base])[None, :])
    ang = np.degrees(np.arccos(np.clip(S, -1, 1))).astype(np.float32)
    Pb = ex._normalized_projected(data, base, 512, 0, 1)
    Pq = ex._normalized_projected(data, q, 512, 0, 1)
    out: dict = {"n_base": int(n), "n_consultas": int(nq), "dataset_id": data["meta"].get("dataset_id")}
    arrays: dict[str, np.ndarray] = {}

    # ángulo a los vecinos reales vs el resto
    ang_truth = np.take_along_axis(ang, truth, axis=1)
    out["angulo_vecinos"] = {"p25": float(np.percentile(ang_truth, 25)), "mediana": float(np.median(ang_truth)),
                             "p75": float(np.percentile(ang_truth, 75)), "mediana_base": float(np.median(ang))}
    arrays["angulo_vecinos_mediana_por_rango"] = np.median(ang_truth, axis=0)

    def indice(L: int, r: int):
        B = data["Y"][base, : L * r] >= 0
        Qb = data["Y"][q, : L * r] >= 0
        idx = BandedLSH(L=L, r=r, m=512, seed=2026, rerank="m", fallback=False).fit_bits(B, rerank_data=Pb)
        return idx, B, Qb

    def cobertura_y_recalls(idx, Qb):
        cands = idx.candidates_bits(Qb)
        frac = np.array([c.size for c in cands], dtype=np.float64) / n
        cov = np.array([np.isin(truth[i], cands[i]).mean() for i in range(nq)])
        return cands, frac, cov

    # ---- 1. rejilla L×r (candidatos vs vecinos reales recuperados)
    grid = []
    for L in REJILLA_L:
        for r in REJILLA_R:
            if L * r > 512:
                continue
            idx, _, Qb = indice(L, r)
            _, frac, cov = cobertura_y_recalls(idx, Qb)
            grid.append({"L": L, "r": r, "frac_candidatos": float(frac.mean()), "cobertura_vecinos": float(cov.mean())})
            log(f"rejilla {L}x{r}: candidatos {frac.mean():.3f} cobertura {cov.mean():.3f}")
    out["rejilla"] = grid

    # ---- 2. configuraciones detalladas
    det = {}
    for (L, r), (rec_proy_ref, rec_exacto_ref) in CONFIGS_PARIDAD.items():
        idx, B, Qb = indice(L, r)
        cands, frac, cov = cobertura_y_recalls(idx, Qb)
        ids, _, st = idx.query_bits(Qb, K, rerank_data=Pq)
        rec_proy = float(recall_at_k(ids, truth, K))
        ex_ids = np.full((nq, K), -1, dtype=np.int64)
        for i, c in enumerate(cands):
            if c.size:
                top = c[np.argsort(-S[i, c], kind="stable")[:K]]
                ex_ids[i, : top.size] = top
        rec_ex = float(recall_at_k(ex_ids, truth, K))
        sizes = np.stack([np.diff(idx._offsets[t]) for t in range(L)]) if all(
            np.diff(idx._offsets[t]).size == np.diff(idx._offsets[0]).size for t in range(L)) else None
        tab0 = np.sort(np.diff(idx._offsets[0]))[::-1]
        resumen = idx.bucket_summary()
        # curva de colisión empírica por ángulo (par consulta-base es candidato)
        cnt = np.zeros(BINS.size - 1)
        hit = np.zeros(BINS.size - 1)
        for i, c in enumerate(cands):
            m = np.zeros(n, dtype=bool)
            m[c] = True
            h = np.digitize(ang[i], BINS) - 1
            ok = (h >= 0) & (h < cnt.size)
            cnt += np.bincount(h[ok], minlength=cnt.size)
            hit += np.bincount(h[ok], weights=m[ok], minlength=cnt.size)
        # cobertura por tipo de la consulta
        por_tipo = {str(t): float(cov[yq == t].mean()) for t in data["classes"] if (yq == t).any()}
        # tipos que se mezclan en los candidatos
        mezcla = {}
        for t in data["classes"]:
            sel = np.flatnonzero(yq == t)
            if sel.size == 0:
                continue
            tipos, cuenta = np.unique(np.concatenate([yb[cands[i]] for i in sel]), return_counts=True)
            mezcla[str(t)] = {str(u): float(c_ / cuenta.sum()) for u, c_ in zip(tipos, cuenta)}
        det[f"{L}x{r}"] = {
            "L": L, "r": r, "frac_candidatos": float(frac.mean()), "distancias_completas_por_consulta": float(frac.mean() * n),
            "recall_orden_comprimido": rec_proy, "recall_orden_original": rec_ex,
            "cobertura_candidatos": float(cov.mean()), "paridad_ref": [rec_proy_ref, rec_exacto_ref],
            "paridad_dif": [abs(rec_proy - rec_proy_ref), abs(rec_ex - rec_exacto_ref)],
            "resumen_cubetas": resumen, "tabla0_tamanos_ordenados": tab0.tolist(),
            "curva_empirica": {"centros": ((BINS[:-1] + BINS[1:]) / 2).tolist(), "pares": cnt.tolist(), "candidatos": hit.tolist()},
            "cobertura_por_tipo": por_tipo, "mezcla_tipos": mezcla,
            "curva_teorica": {"angulos": np.arange(20, 121, 2.0).tolist(),
                              "prob": [float(s_curve(np.radians(t), L, r)) for t in np.arange(20, 121, 2.0)]},
        }
        log(f"{L}x{r}: cand {frac.mean():.3f} recall comprimido {rec_proy:.4f} (ref {rec_proy_ref:.4f}) "
            f"original {rec_ex:.4f} (ref {rec_exacto_ref:.4f})")
        if L == 16 and r == 6:
            # firmas de ejemplo: 5 pacientes de 6 tipos y la cubeta de una consulta
            tipos_ej = [t for t in ("BRCA", "LGG", "LAML", "LUAD", "KIRC", "SKCM") if (yb == t).sum() >= 5]
            filas, etiquetas = [], []
            for t in tipos_ej:
                for j in np.flatnonzero(yb == t)[:5]:
                    filas.append(B[j])
                    etiquetas.append(str(t))
            arrays["firmas_bits"] = np.array(filas, dtype=np.uint8)
            arrays["firmas_tipos"] = np.array(etiquetas)
            codes = idx.codes  # (n, L) uint64
            q0 = int(np.flatnonzero(yq == "BRCA")[0]) if (yq == "BRCA").any() else 0
            from tcgaknn.algoritmos.coseno.lsh import band_codes  # noqa: E402
            qc = band_codes(Qb[q0 : q0 + 1], L, r)[0]
            ej = []
            for t in range(4):
                mism = np.flatnonzero(codes[:, t] == qc[t])
                ej.append({"tabla": t, "codigo": int(qc[t]), "bits": format(int(qc[t]), f"0{r}b")[::-1],
                           "miembros": int(mism.size), "mismo_tipo": int((yb[mism] == yq[q0]).sum())})
            out["ejemplo_consulta"] = {"tipo": str(yq[q0]), "tablas": ej}
            # pureza por cubeta de la tabla 0
            keys0 = idx._keys[0]
            off0 = idx._offsets[0]
            ids0 = idx._ids[0]
            pur = []
            for b in range(keys0.size):
                mem = ids0[off0[b] : off0[b + 1]]
                tipos, cuenta = np.unique(yb[mem], return_counts=True)
                pur.append({"codigo": int(keys0[b]), "tamano": int(mem.size), "tipo_dominante": str(tipos[np.argmax(cuenta)]),
                            "pureza": float(cuenta.max() / mem.size)})
            out["cubetas_tabla0_16x6"] = pur
        del idx
    out["detalle"] = det
    out["tipos_n_base"] = {str(t): int((yb == t).sum()) for t in data["classes"]}
    (ROOT / "results" / "analisis" / "cubetas.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez(ROOT / "results" / "analisis" / "cubetas_arrays.npz", **arrays)
    log("listo")


if __name__ == "__main__":
    main()
