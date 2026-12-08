"""k-NN exacto y LSH (L×r fijo) con firmas de distinto tamaño m, sobre el k-fold preparado.

Para cada fold y semilla:
- exacto: top-k por coseno desde el Gram del fold (consultas del fold × base del fold);
- LSH: las cubetas usan siempre las primeras L·r columnas de la proyección, así que los
  candidatos son idénticos para todo m; solo cambia la firma de m números con que se ordenan.
Las predicciones son voto de mayoría de los k vecinos (empate → clase del vecino más cercano).

Salidas en --out:
- predicciones_kfold.csv: una fila por (semilla, paciente) con tipo real, predicción del
  exacto, predicción de LSH para cada m, recall@k por m y número de candidatos;
- resumen_m.json: por semilla y m, accuracy, recall medio, fracción de candidatos y memoria.

Uso:
    python scripts/kfold_lsh_m.py --data data/kfold --out results/kfold
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

from tcgaknn.algoritmos.base import topk
from tcgaknn.algoritmos.coseno.lsh import BandedLSH
from tcgaknn.algoritmos.evaluacion import knn_vote
from tcgaknn.kfold_streaming import FOLDS_FILE

DEFAULT_MS = (64, 128, 256, 512, 1024, 2048, 4096)


def exact_topk(G: np.ndarray, sq_q: np.ndarray, sq_b: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    """Top-k coseno exacto por bloques de filas del Gram (en disco)."""
    out = np.empty((G.shape[0], k), dtype=np.int64)
    nb = np.sqrt(sq_b)
    for s in range(0, G.shape[0], chunk):
        num = np.asarray(G[s:s + chunk], dtype=np.float64)
        den = np.sqrt(sq_q[s:s + chunk])[:, None] * nb[None, :]
        S = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-24)
        out[s:s + chunk], _ = topk(S, k, largest=True)
    return out


def projected(Y: np.ndarray, rows: np.ndarray, m: int, norms: np.ndarray) -> np.ndarray:
    """Firma de dimensión m: Y[:, :m]/√m/‖z‖ (igual que _normalized_projected del protocolo)."""
    P = np.asarray(Y[rows, :m], dtype=np.float64) / np.sqrt(m)
    return (P / norms[rows, None]).astype(np.float32)


def recall_rows(ids: np.ndarray, truth: np.ndarray) -> np.ndarray:
    k = truth.shape[1]
    return np.array([np.isin(ids[i][ids[i] >= 0], truth[i]).sum() / k for i in range(len(ids))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="por defecto, todas las preparadas")
    ap.add_argument("--ms", type=int, nargs="+", default=list(DEFAULT_MS))
    ap.add_argument("--L", type=int, default=32)
    ap.add_argument("--r", type=int, default=6)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    fz = np.load(args.data / FOLDS_FILE, allow_pickle=False)
    folds, labels = fz["folds"], fz["labels"]
    pids, sids = fz["patient_ids"], fz["sample_ids"]
    K = int(meta["k"])
    seeds = args.seeds or sorted({int(s) for s in (re.findall(r"_s(\d+)\.npy$", p.name)[0]
                                                    for p in args.data.glob("Y_f0_s*.npy"))})
    ms = sorted(args.ms)
    if max(ms) > int(meta["cols"]):
        raise SystemExit(f"m máximo {max(ms)} supera las columnas preparadas ({meta['cols']})")
    nbits = args.L * args.r
    rows: list[dict] = []
    resumen: dict = {"L": args.L, "r": args.r, "k": args.k, "ms": ms, "seeds": seeds, "folds": K,
                     "exacto": {}, "lsh": {}}

    exact_pred = np.empty(len(labels), dtype=object)
    truth_by_fold = {}
    for f in range(K):
        q, b = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        sq = np.load(args.data / f"sqnorm_f{f}.npy")
        G = np.load(args.data / f"gram_f{f}.npy", mmap_mode="r")
        if G.shape != (q.size, b.size):
            raise SystemExit(f"Gram del fold {f} con forma {G.shape}, se esperaba {(q.size, b.size)}")
        truth = exact_topk(G, sq[q], sq[b], args.k)
        truth_by_fold[f] = truth
        exact_pred[q] = knn_vote(truth, labels[b])
    resumen["exacto"]["accuracy"] = float(np.mean(exact_pred == labels))
    print(f"exacto: accuracy {resumen['exacto']['accuracy']:.4f} sobre {len(labels)} consultas", flush=True)

    for seed in seeds:
        pred = {m: np.empty(len(labels), dtype=object) for m in ms}
        rec = {m: np.zeros(len(labels)) for m in ms}
        ncand = np.zeros(len(labels), dtype=np.int64)
        frac = np.zeros(len(labels))
        per_m = {m: {"seconds_query": 0.0, "rerank_bytes_by_fold": [], "index_bytes_by_fold": []} for m in ms}
        for f in range(K):
            q, b = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
            norms = np.sqrt(np.load(args.data / f"sqnorm_f{f}.npy"))
            Y = np.load(args.data / f"Y_f{f}_s{seed}.npy", mmap_mode="r")
            bits_b, bits_q = np.asarray(Y[b, :nbits]) >= 0, np.asarray(Y[q, :nbits]) >= 0
            first = None
            for m in ms:
                idx = BandedLSH(L=args.L, r=args.r, m=m, seed=seed, rerank="m", fallback=False)
                idx.fit_bits(bits_b, projected(Y, b, m, norms))
                t0 = time.perf_counter()
                ids, _, stats = idx.query_bits(bits_q, args.k, rerank_data=projected(Y, q, m, norms))
                per_m[m]["seconds_query"] += time.perf_counter() - t0
                nb_ = idx.index_bytes()
                per_m[m]["rerank_bytes_by_fold"].append(nb_["rerank_data"])
                per_m[m]["index_bytes_by_fold"].append(nb_["total_sin_omega"])
                cands = np.asarray(stats["n_candidates"], dtype=np.int64)
                if first is None:
                    first = cands
                elif not np.array_equal(first, cands):  # mismas cubetas para todo m
                    raise SystemExit(f"Candidatos distintos entre m en fold {f}, semilla {seed}")
                pred[m][q] = knn_vote(ids, labels[b])
                rec[m][q] = recall_rows(ids, truth_by_fold[f])
            ncand[q] = first
            frac[q] = first / b.size
            print(f"semilla {seed} · fold {f}: listo ({q.size} consultas, base {b.size})", flush=True)
        resumen["lsh"][str(seed)] = {
            str(m): {"accuracy": float(np.mean(pred[m] == labels)), "recall_medio": float(rec[m].mean()),
                     "fraccion_candidatos_media": float(frac.mean()),
                     "concordancia_con_exacto": float(np.mean(pred[m] == exact_pred)), **per_m[m]}
            for m in ms}
        for m in ms:
            s = resumen["lsh"][str(seed)][str(m)]
            print(f"semilla {seed} · m={m:5d}: accuracy {s['accuracy']:.4f} recall {s['recall_medio']:.4f} "
                  f"candidatos {s['fraccion_candidatos_media']:.3f}", flush=True)
        for i in range(len(labels)):
            row = {"fold": int(folds[i]), "semilla": seed, "fila": i, "patient_id": str(pids[i]),
                   "sample_id": str(sids[i]), "tipo_real": str(labels[i]), "pred_exacto": str(exact_pred[i])}
            row.update({f"pred_lsh_m{m}": str(pred[m][i]) for m in ms})
            row.update({f"recall_m{m}": round(float(rec[m][i]), 4) for m in ms})
            row["n_candidatos"] = int(ncand[i])
            rows.append(row)

    with (args.out / "predicciones_kfold.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "resumen_m.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK: {len(rows)} filas en {args.out / 'predicciones_kfold.csv'}")


if __name__ == "__main__":
    main()
