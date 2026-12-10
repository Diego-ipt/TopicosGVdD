"""Regresión de extensión p-estable: proyecciones, exacto, abstenciones y CSV."""
import json,sys,subprocess,os
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from tcgaknn.kfold_streaming import prepare_kfold_streaming
from tcgaknn.algoritmos.lp.e2lsh import E2LSH
from tcgaknn.analisis_estadistico import analizar,metricas
from test_kfold import _z_by_fold, RAW, K, ROOT

@pytest.mark.parametrize('p',[1,2])
def test_projection_exact_and_nested(p,tmp_path):
    out=tmp_path/'data'; prepare_kfold_streaming(RAW,out,k=K,p=p,lsh_seed=6,cols=64,max_genes=40,batch_size=7)
    folds,Z,genes=_z_by_fold(RAW,out)
    for f in range(K):
        q,b=np.flatnonzero(folds==f),np.flatnonzero(folds!=f)
        generator=E2LSH(p=p,r=1,L=64,seed=6,rerank='proj')
        A=generator.a_matrix(genes[f]).astype(np.float64)
        np.testing.assert_allclose(np.load(out/f'Y_f{f}_s6.npy'),Z[f]@A,rtol=1e-5,atol=1e-3)
        np.testing.assert_allclose(np.load(out/f'sqnorm_f{f}.npy'),(Z[f]**2).sum(axis=1),rtol=1e-6)
        if p==1: np.testing.assert_allclose(np.load(out/f'l1_f{f}.npy'),cdist(Z[f][q],Z[f][b],'cityblock'),rtol=1e-10,atol=1e-8)
        else: np.testing.assert_allclose(np.load(out/f'gram_f{f}.npy'),Z[f][q]@Z[f][b].T,rtol=1e-10,atol=1e-8)
        smaller=E2LSH(p=p,L=16,r=1,seed=6,rerank='proj'); np.testing.assert_array_equal(A[:,:16],smaller.a_matrix(genes[f]))
    exact_file=out/('l1_f0.npy' if p==1 else 'gram_f0.npy'); old=np.load(exact_file).copy()
    prepare_kfold_streaming(RAW,out,k=K,p=p,lsh_seed=7,cols=64,max_genes=40,batch_size=7,with_exact=False)
    np.testing.assert_array_equal(np.load(exact_file),old)
    # Force empty candidates to verify that they count as errors and stay in matrices.
    res=tmp_path/'res'; env={**os.environ,'PYTHONPATH':str(ROOT/'src')}
    subprocess.run([sys.executable,str(ROOT/'scripts/kfold_e2lsh_m.py'),'--p',str(p),'--data',str(out),'--out',str(res),'--seeds','6','7','--ms','32','64','--k','3','--w','1e-8'],check=True,env=env,capture_output=True,text=True)
    csv=res/'predicciones_kfold.csv'; df=pd.read_csv(csv)
    assert len(df)==60 and df.pred_lsh_m64.eq('__SIN_PREDICCION__').all()
    meta=analizar(csv,res/'stats',res/'resumen_m.json'); assert meta['columnas_matriz'][-1]=='__SIN_PREDICCION__'
    g=pd.read_csv(res/'stats/metricas_globales.csv'); assert (g.accuracy_lsh==0).all() and (g.f1_macro_lsh==0).all() and (g.cobertura_lsh==0).all()
    cm=pd.read_csv(res/'stats/matrices_confusion/lsh_s6_m64_absoluta.csv',index_col=0); assert cm.to_numpy().sum()==30 and cm['__SIN_PREDICCION__'].sum()==30
    assert len(pd.read_csv(res/'stats/mcnemar_por_clase.csv'))==12
