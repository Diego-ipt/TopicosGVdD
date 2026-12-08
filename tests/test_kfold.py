"""Pruebas del k-fold en streaming: folds, anti-fuga por fold, proyecciones anidadas y CSV final."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tcgaknn.algoritmos.base import omega_matrix
from tcgaknn.kfold_streaming import prepare_kfold_streaming, stratified_kfold
from tcgaknn.preparacion_streaming import _transform
from tcgaknn.stream import StreamService

ROOT = Path(__file__).parents[1]
RAW = ROOT / "demo" / "raw"
K = 3


def test_stratified_kfold_balanced_disjoint_and_reproducible():
    labels = np.array(["a"] * 12 + ["b"] * 7 + ["c"] * 5)
    folds = stratified_kfold(labels, k=5, seed=1)
    assert set(folds.tolist()) == set(range(5))
    sizes = np.bincount(folds, minlength=5)
    assert sizes.max() - sizes.min() <= 1
    for c in "abc":
        counts = np.bincount(folds[labels == c], minlength=5)
        assert counts.min() >= 1 and counts.max() - counts.min() <= 1
    np.testing.assert_array_equal(folds, stratified_kfold(labels, k=5, seed=1))
    with pytest.raises(ValueError):
        stratified_kfold(np.array(["a"] * 4 + ["b"] * 6), k=5)


@pytest.fixture()
def prepared(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(RAW, raw)
    out = tmp_path / "kfold"
    prepare_kfold_streaming(raw, out, k=K, lsh_seed=6, cols=48, max_genes=40, batch_size=7)
    return raw, out


def _z_by_fold(raw, out):
    """Reconstruye Z por fold de forma densa (solo para la prueba)."""
    fz = np.load(out / "folds.npz")
    folds = fz["folds"]
    rows = {f: [] for f in range(K)}
    genes = {f: [] for f in range(K)}
    read = 0
    for rec in StreamService(raw, data_types=["expression"]):
        if rec.kind != "feature_row":
            continue
        if read >= 40:
            break
        read += 1
        v = _transform(rec.values.astype(np.float64), "log2clip")
        assert v.shape == folds.shape  # en la demo cada columna es un paciente incluido
        for f in range(K):
            ref = v[(folds != f) & np.isfinite(v)]
            sd = ref.std()
            if sd <= 1e-12:
                continue
            rows[f].append(np.where(np.isfinite(v), (v - ref.mean()) / sd, 0).astype(np.float32))
            genes[f].append(str(rec.key))
    return folds, {f: np.stack(rows[f], axis=1).astype(np.float64) for f in range(K)}, genes


def test_projections_gram_and_norms_match_dense(prepared):
    raw, out = prepared
    folds, Z, genes = _z_by_fold(raw, out)
    for f in range(K):
        q, b = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        Y = np.load(out / f"Y_f{f}_s6.npy")
        np.testing.assert_allclose(Y, Z[f] @ omega_matrix(genes[f], 48, 6).astype(np.float64), rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(np.load(out / f"sqnorm_f{f}.npy"), (Z[f] ** 2).sum(axis=1), rtol=1e-5)
        np.testing.assert_allclose(np.load(out / f"gram_f{f}.npy"), Z[f][q] @ Z[f][b].T, rtol=1e-5, atol=1e-4)


def test_nested_columns_and_extra_seed_pass(prepared, tmp_path):
    raw, out = prepared
    small = tmp_path / "small"
    prepare_kfold_streaming(raw, small, k=K, lsh_seed=6, cols=16, max_genes=40, batch_size=5, with_exact=False)
    np.testing.assert_allclose(np.load(small / "Y_f0_s6.npy"), np.load(out / "Y_f0_s6.npy")[:, :16], rtol=1e-6)
    gram_before = np.load(out / "gram_f0.npy").copy()
    prepare_kfold_streaming(raw, out, k=K, lsh_seed=7, cols=48, max_genes=40, batch_size=7, with_exact=False)
    assert (out / "Y_f0_s7.npy").exists()
    np.testing.assert_array_equal(np.load(out / "gram_f0.npy"), gram_before)
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert set(meta["passes"]) == {"6", "7"} and meta["exact_from_seed_pass"] == 6


def test_lsh_m_script_writes_consistent_csv(prepared, tmp_path):
    raw, out = prepared
    res = tmp_path / "res"
    cmd = [sys.executable, str(ROOT / "scripts" / "kfold_lsh_m.py"), "--data", str(out), "--out", str(res),
           "--ms", "8", "16", "48", "--L", "4", "--r", "2", "--k", "3"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    with (res / "predicciones_kfold.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fz = np.load(out / "folds.npz")
    assert len(rows) == len(fz["folds"])
    assert {"tipo_real", "pred_exacto", "pred_lsh_m8", "pred_lsh_m48", "recall_m16", "n_candidatos"} <= set(rows[0])
    assert sorted(int(r["fila"]) for r in rows) == list(range(len(rows)))
    for r in rows:
        assert int(r["fold"]) == int(fz["folds"][int(r["fila"])])
        assert 0.0 <= float(r["recall_m48"]) <= 1.0
    resumen = json.loads((res / "resumen_m.json").read_text(encoding="utf-8"))
    assert set(resumen["lsh"]["6"]) == {"8", "16", "48"}
