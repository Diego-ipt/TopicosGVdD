"""Enriquece una COPIA del CSV SimHash con techo de candidatos, sin repetir re-ranking m.
Requiere los .npy originales de data/kfold (si no existen, omitir este diagnóstico).
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from tcgaknn.algoritmos.base import topk
from tcgaknn.algoritmos.coseno.lsh import BandedLSH
from tcgaknn.algoritmos.evaluacion import knn_vote
from kfold_lsh_m import exact_topk

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,default=Path('data/kfold')); p.add_argument('--original',type=Path,default=Path('results/kfold')); p.add_argument('--out',type=Path,default=Path('results/kfold_simhash_diagnostico')); a=p.parse_args()
    if a.out.resolve()==a.original.resolve(): p.error('La salida debe ser diferente de la original')
    summary=json.loads((a.original/'resumen_m.json').read_text()); df=pd.read_csv(a.original/'predicciones_kfold.csv',dtype={'patient_id':str,'sample_id':str}); fz=np.load(a.data/'folds.npz'); folds,labels=fz['folds'],fz['labels']; L,r,k=summary['L'],summary['r'],summary['k']
    extra=[]
    for f in range(summary['folds']):
        q,b=np.flatnonzero(folds==f),np.flatnonzero(folds!=f); sq=np.load(a.data/f'sqnorm_f{f}.npy'); G=np.load(a.data/f'gram_f{f}.npy',mmap_mode='r'); truth=exact_topk(G,sq[q],sq[b],k); e=knn_vote(truth,labels[b]); pure=(labels[b][truth]==labels[q,None]).mean(axis=1)
        margins=[]
        for ns in labels[b][truth]:
            counts=sorted(np.unique(ns,return_counts=True)[1],reverse=True); margins.append((counts[0]-(counts[1] if len(counts)>1 else 0))/k)
        for seed in summary['seeds']:
            Y=np.load(a.data/f'Y_f{f}_s{seed}.npy',mmap_mode='r'); bits_b=Y[b,:L*r]>=0; bits_q=Y[q,:L*r]>=0; index=BandedLSH(L=L,r=r,seed=seed,rerank=None,fallback=False).fit_bits(bits_b)
            for s in range(0,len(q),32):
                for i,cand in enumerate(index.candidates_bits(bits_q[s:s+32]),s):
                    cand=np.unique(cand); rc=np.isin(truth[i],cand).mean(); scores=np.asarray(G[i,cand],dtype=float)/np.sqrt(sq[q[i]]*sq[b[cand]])
                    loc,_=topk(scores[None,:],k); ids=np.full_like(loc,-1); ok=loc>=0; ids[ok]=cand[loc[ok]]; vote=knn_vote(ids,labels[b],empty_label='__SIN_PREDICCION__')[0]
                    extra.append(dict(semilla=seed,patient_id=str(fz['patient_ids'][q[i]]),fold_check=f,real_check=str(labels[q[i]]),exact_check=str(e[i]),n_check=len(cand),recall_candidatos=rc,pred_candidatos_exactos=str(vote),pureza_vecinos_exactos=pure[i],margen_voto_exacto=margins[i]))
    joined=df.merge(pd.DataFrame(extra),on=['semilla','patient_id'],validate='one_to_one',how='left')
    for orig,check in [('fold','fold_check'),('tipo_real','real_check'),('pred_exacto','exact_check'),('n_candidatos','n_check')]:
        if not joined[orig].eq(joined[check]).all(): raise ValueError(f'Diagnóstico incompatible con CSV original: {orig}')
    a.out.mkdir(parents=True,exist_ok=True); joined.drop(columns=['fold_check','real_check','exact_check','n_check']).to_csv(a.out/'predicciones_kfold.csv',index=False); shutil.copy2(a.original/'resumen_m.json',a.out/'resumen_m.json'); print('OK:',a.out)
if __name__=='__main__': main()
