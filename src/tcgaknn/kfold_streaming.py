"""k-fold estratificado en streaming: una sola lectura gen a gen para todos los folds.

En el fold f, los pacientes del fold son las consultas y los otros k−1 folds forman la
base. Por gen se calcula la media y desviación SOLO con la base del fold (regla anti-fuga),
se obtiene z_f y se acumula, para cada fold:

- Y_f = Z_f · Ω[:, :cols] (proyecciones aleatorias para SimHash y para ordenar candidatos);
- ‖z_f‖² por paciente;
- opcionalmente, el Gram coseno exacto consultas × base (archivo .npy en disco).

Ω se genera desde (semilla, ID de gen), así que las primeras m columnas de Y son la
proyección de dimensión m: las cubetas (primeras L·r columnas) son las mismas para todo m.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .algoritmos.base import StreamingProjectionAccumulator
from .algoritmos.exacto.exact import StreamingExactKNN
from .cohorte_validada import build_cohort, save_audit
from .preparacion_streaming import DEFAULT_TRANSFORM, _single_source, _transform, peak_rss_mib, RowAccumulator
from .algoritmos.lp.e2lsh import E2LSH

FOLDS_FILE = "folds.npz"


def stratified_kfold(labels: np.ndarray, k: int = 5, seed: int = 2026) -> np.ndarray:
    """Fold (0..k−1) de cada paciente, estratificado por etiqueta y reproducible.

    Dentro de cada tipo se mezcla con la semilla y se reparte en rotación; el punto de
    partida de la rotación avanza entre tipos para que los folds queden de tamaño parejo.
    """
    labels = np.asarray(labels)
    if k < 2:
        raise ValueError("k debe ser ≥ 2")
    rng = np.random.default_rng(seed)
    folds = np.full(labels.shape[0], -1, dtype=np.int64)
    offset = 0
    for label in sorted(set(labels.tolist())):
        pos = np.flatnonzero(labels == label)
        if pos.size < k:
            raise ValueError(f"La clase {label} tiene {pos.size} pacientes: se requieren al menos k={k}")
        rng.shuffle(pos)
        folds[pos] = (np.arange(pos.size) + offset) % k
        offset += pos.size
    assert (folds >= 0).all()
    return folds


def prepare_kfold_streaming(
    root: Path | str, out: Path | str, *, k: int = 5, fold_seed: int = 2026, lsh_seed: int = 2026,
    cols: int = 4096, with_exact: bool = True, transform: str = DEFAULT_TRANSFORM,
    batch_size: int = 256, max_genes: int | None = None, check_annotations: bool = False,
    log: Callable[[str], None] = lambda s: None, p: int | None = None,
) -> dict[str, Any]:
    """Una pasada sobre A1 que deja listos los k folds para una semilla de proyección."""
    if p not in (None, 1, 2):
        raise ValueError("p debe ser None (SimHash), 1 o 2")
    root, out = Path(root), Path(out)
    if root.resolve() == out.resolve() or root.resolve() in out.resolve().parents:
        raise ValueError("La salida debe estar fuera de la carpeta de entrada")
    if cols < 1 or batch_size < 1:
        raise ValueError("cols y batch_size deben ser positivos")
    out.mkdir(parents=True, exist_ok=True)
    old_meta_path = out / "metadata.json"
    if old_meta_path.exists():
        old = json.loads(old_meta_path.read_text(encoding="utf-8"))
        expected = dict(k=k, fold_seed=fold_seed, cols=cols, transform=transform, p=p, max_genes=max_genes)
        if any(old.get(key) != val for key, val in expected.items() if key != "max_genes" or p is not None):
            raise ValueError("Preparación incompatible con metadata.json; utilice otra carpeta")
        if p is not None:
            # Una pasada interrumpida nunca debe quedar marcada como completa.
            old.get("passes", {}).pop(str(lsh_seed), None)
            if with_exact:
                old.pop("exact_from_seed_pass", None)
            old_meta_path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    a1 = _single_source(root, "expression")
    _single_source(root, "clinical_cdr")
    _single_source(root, "sample_quality")
    reader = a1.records()
    schema = next(reader)
    reader.close()
    if schema.kind != "schema":
        raise ValueError("Cabecera A1 inválida")
    cohort = build_cohort(schema.fields["columns"], root, check_annotations=check_annotations)
    n = len(cohort.labels)
    folds = stratified_kfold(cohort.labels, k, fold_seed)
    folds_path = out / FOLDS_FILE
    if folds_path.exists():  # una pasada posterior (otra semilla) debe usar exactamente los mismos folds
        prev = np.load(folds_path, allow_pickle=False)
        if not (np.array_equal(prev["folds"], folds) and list(prev["patient_ids"]) == list(cohort.patient_ids)):
            raise ValueError("Los folds o la cohorte no coinciden con los ya guardados en la carpeta de salida")
    base_masks = [folds != f for f in range(k)]
    if p is None:
        accs = [StreamingProjectionAccumulator(n, cols, lsh_seed, standardize=False, batch_size=batch_size)
                for _ in range(k)]
    else:
        generator = E2LSH(p=p, L=cols, r=1, seed=lsh_seed, rerank="proj")
        accs = [RowAccumulator(n, cols, generator.a_row, batch_size) for _ in range(k)]
        sqnorms = np.zeros((k, n), dtype=np.float64)
    metric = "l1" if p == 1 else "cosine"
    exact = ([StreamingExactKNN(n, np.flatnonzero(folds == f), np.flatnonzero(folds != f), metrics=(metric,),
                                standardize=False, batch_size=batch_size, gram_path=out / f"gram_f{f}.npy",
                                l1_path=out / f"l1_f{f}.npy")
              for f in range(k)] if with_exact else None)
    used = np.zeros(k, dtype=np.int64)
    rejected = [Counter() for _ in range(k)]
    seen: set[str] = set()
    read = 0
    start = time.perf_counter()
    for rec in a1.records():
        if rec.kind != "feature_row":
            continue
        if max_genes is not None and read >= max_genes:
            break
        read += 1
        gid = str(rec.key)
        if gid in seen:
            raise ValueError(f"Gen repetido en A1: {gid}")
        seen.add(gid)
        v = _transform(rec.values[cohort.columns], transform)
        finite = np.isfinite(v)
        for f in range(k):
            ref = v[base_masks[f] & finite]
            if ref.size < 2:
                rejected[f]["base_insuficiente"] += 1
                continue
            mu, sd = float(ref.mean()), float(ref.std())
            if not np.isfinite(sd) or sd <= 1e-12:
                rejected[f]["sin_variacion_en_base"] += 1
                continue
            z = np.where(finite, (v - mu) / sd, 0.0).astype(np.float32)
            accs[f].update(gid, z)
            if p is not None:
                sqnorms[f] += np.square(z, dtype=np.float64)
            if exact is not None:
                exact[f].update(gid, z)
            used[f] += 1
        if read % 2000 == 0:
            log(f"  genes leídos: {read:,}; tiempo {time.perf_counter() - start:.0f}s")
    if not used.all():
        raise ValueError("Algún fold quedó sin genes utilizables")
    for f in range(k):
        Y = accs[f].raw() if p is None else accs[f].result()
        np.save(out / f"Y_f{f}_s{lsh_seed}.npy", Y)
        del Y
        norm = accs[f].sqnorm if p is None else sqnorms[f]
        norm_path = out / f"sqnorm_f{f}.npy"
        if p is not None and norm_path.exists() and not np.allclose(np.load(norm_path), norm, rtol=1e-10, atol=1e-8):
            raise ValueError("Normas distintas respecto a preparación anterior")
        np.save(norm_path, norm)
        accs[f] = None  # libera memoria antes del siguiente fold
        if exact is not None:
            exact[f]._flush()
            (exact[f].L1 if p == 1 else exact[f].G).flush()
            exact[f] = None
    if not folds_path.exists():
        np.savez_compressed(folds_path, folds=folds, labels=cohort.labels,
                            patient_ids=np.asarray(cohort.patient_ids), sample_ids=np.asarray(cohort.sample_ids))
        save_audit(cohort.audit, out / "auditoria_muestras.csv")
    meta_path = out / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update({
        "mode": "kfold_streaming", "k": k, "fold_seed": fold_seed, "cols": cols, "transform": transform,
        "cohort_total": n, "genes_read": read, "p": p, "max_genes": max_genes, "metric": metric,
        "fold_sizes": [int((folds == f).sum()) for f in range(k)],
        "count_by_class": cohort.counts(),
        "class_counts_by_fold": [dict(Counter(cohort.labels[folds == f].tolist())) for f in range(k)],
    })
    meta.setdefault("passes", {})[str(lsh_seed)] = {
        "with_exact": with_exact, "genes_used_by_fold": used.tolist(),
        "genes_rejected_by_fold": [dict(r) for r in rejected],
        "pass_seconds": time.perf_counter() - start, "peak_rss_mib": peak_rss_mib(),
    }
    if with_exact:
        meta["exact_from_seed_pass"] = lsh_seed
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
