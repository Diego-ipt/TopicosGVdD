"""Sensibilidad E2LSH: mismo esquema CSV/JSON que kfold_lsh_m.py."""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from tcgaknn.algoritmos.base import topk
from tcgaknn.algoritmos.evaluacion import knn_vote
from tcgaknn.algoritmos.lp.e2lsh import E2LSH
from kfold_lsh_m import DEFAULT_MS, exact_topk, recall_rows

DEFAULTS = {1: (16, 2), 2: (8, 2)}
EMPTY = '__SIN_PREDICCION__'

def validation_w(path, p, L, r):
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = [x for x in csv.DictReader(f) if x['method']==f'e2lsh_p{p}']
    n = max(int(x['n']) for x in rows)
    chosen = [x for x in rows if int(x['n'])==n and float(x['L'])==L and float(x['r'])==r and float(x['w_factor'])==1.0]
    if len(chosen)!=1:
        raise ValueError('No hay una única configuración de validación; use --w explícito si corresponde')
    return float(chosen[0]['w']), chosen[0]

def stable_projection(Y, rows, m, norms, p):
    X = np.asarray(Y[rows,:m], dtype=np.float64)
    return X if p==1 else X / norms[rows,None]

def exact_neighbors(data, p, f, q, b, k):
    scores = np.load(data / f'{"l1" if p==1 else "gram"}_f{f}.npy', mmap_mode='r')
    if scores.shape != (len(q),len(b)):
        raise ValueError('Matriz exacta incompatible')
    if p==2:
        sq=np.load(data/f'sqnorm_f{f}.npy')
        ids=exact_topk(scores,sq[q],sq[b],k)
    else:
        ids=np.concatenate([topk(scores[i:i+128],k,largest=False)[0] for i in range(0,len(q),128)])
    return ids

def candidate_diagnostic(idx, Q, truth, labels, scores, norms, q, b, p, chunk=32):
    """No se incluye en el tiempo de consulta: techo y voto con re-ranking exacto."""
    n=len(q); rc=np.empty(n); nc=np.empty(n,dtype=int)
    exact_ids=np.full_like(truth,-1)
    for start in range(0,n,chunk):
        for i,raw in enumerate(idx.candidates_from_projections(Q[start:start+chunk]),start):
            cand=np.unique(raw); nc[i]=len(cand)
            rc[i]=np.isin(truth[i],cand).mean()
            if not len(cand): continue
            v=np.asarray(scores[i,cand],dtype=np.float64)
            if p==2: v=v/(norms[q[i]]*norms[b[cand]])
            loc,_=topk(v[None,:],truth.shape[1],largest=p==2)
            ok=loc[0]>=0; exact_ids[i,ok]=cand[loc[0,ok]]
    return rc,nc,knn_vote(exact_ids,labels,empty_label=EMPTY)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--p',type=int,choices=[1,2],required=True)
    ap.add_argument('--data',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[2026,2027,2028]); ap.add_argument('--ms',type=int,nargs='+',default=list(DEFAULT_MS))
    ap.add_argument('--k',type=int,default=10); ap.add_argument('--chunk',type=int,default=32)
    ap.add_argument('--validation',type=Path,default=Path('results/escalabilidad/validation.csv'))
    ap.add_argument('--w',type=float,help='Ancho explícito (solo diagnóstico/demo); por defecto se congela el w de validación')
    ap.add_argument('--simhash-csv',type=Path,help='Verifica identidad de cohorte y folds con SimHash (y exacto si p=2)')
    a=ap.parse_args(); p=a.p; L,r=DEFAULTS[p]; h=L*r; ms=sorted(set(a.ms)); seeds=sorted(set(a.seeds))
    w, validation = validation_w(a.validation,p,L,r) if a.w is None else (a.w,None)
    if not np.isfinite(w) or w<=0 or min(ms)<h or a.chunk<1 or a.k<1: ap.error('w, m, chunk o k inválido; m >= L*r')
    meta=json.loads((a.data/'metadata.json').read_text()); fz=np.load(a.data/'folds.npz',allow_pickle=False)
    folds,labels,pids,sids=(fz[x] for x in ['folds','labels','patient_ids','sample_ids']); n=len(labels); K=int(meta['k'])
    if meta.get('p')!=p or max(ms)>meta['cols'] or any(str(s) not in meta['passes'] for s in seeds):
        raise ValueError('Preparación p/columnas/semillas incompatible')
    if any(not (a.data/f'Y_f{f}_s{s}.npy').exists() for s in seeds for f in range(K)): raise FileNotFoundError('Faltan proyecciones')
    a.out.mkdir(parents=True,exist_ok=True)
    exact=np.empty(n,dtype=object); purity=np.empty(n); margin=np.empty(n); truths={}
    for f in range(K):
        q,b=np.flatnonzero(folds==f),np.flatnonzero(folds!=f)
        if len(b)<a.k: raise ValueError('Base menor que k')
        ids=exact_neighbors(a.data,p,f,q,b,a.k); truths[f]=ids
        near=labels[b][ids]; exact[q]=knn_vote(ids,labels[b]); purity[q]=(near==labels[q,None]).mean(axis=1)
        for i,v in zip(q,near):
            counts=sorted(np.unique(v,return_counts=True)[1],reverse=True); margin[i]=(counts[0]-(counts[1] if len(counts)>1 else 0))/a.k
    if a.simhash_csv:
        import pandas as pd
        ref=pd.read_csv(a.simhash_csv,dtype={'patient_id':str,'sample_id':str}); ref=ref[ref.semilla==ref.semilla.min()].set_index('patient_id').sort_index()
        cur=pd.DataFrame(dict(patient_id=pids.astype(str),sample_id=sids.astype(str),fold=folds,tipo_real=labels,pred_exacto=exact)).set_index('patient_id').sort_index()
        cols=['sample_id','fold','tipo_real']+(['pred_exacto'] if p==2 else [])
        if not ref[cols].equals(cur[cols]): raise ValueError('No coincide cohorte/folds o exacto coseno con SimHash')
    summary=dict(algorithm=f'e2lsh_p{p}',metric=meta['metric'],p=p,L=L,r=r,w=w,w_factor=1.0 if validation else None,
                 w_source='validation_frozen_numeric' if validation else 'explicit_override',validation=validation,
                 k=a.k,ms=ms,seeds=seeds,folds=K,exacto={'accuracy':float(np.mean(exact==labels))},lsh={})
    rows=[]
    for seed in seeds:
        pred={m:np.empty(n,dtype=object) for m in ms}; rec={m:np.empty(n) for m in ms}
        nc=np.empty(n,dtype=int); rc=np.empty(n); pred_c=np.empty(n,dtype=object)
        per={m:dict(seconds_query=0.,rerank_bytes_by_fold=[],index_bytes_by_fold=[]) for m in ms}
        for f in range(K):
            q,b=np.flatnonzero(folds==f),np.flatnonzero(folds!=f); norms=np.sqrt(np.load(a.data/f'sqnorm_f{f}.npy'))
            if not np.isfinite(norms).all() or np.any(norms<=1e-12): raise ValueError('Norma no válida')
            Y=np.load(a.data/f'Y_f{f}_s{seed}.npy',mmap_mode='r'); B=stable_projection(Y,b,h,norms,p); Q=stable_projection(Y,q,h,norms,p)
            scores=np.load(a.data/f'{"l1" if p==1 else "gram"}_f{f}.npy',mmap_mode='r')
            for j,m in enumerate(ms):
                idx=E2LSH(p=p,L=L,r=r,w=w,seed=seed,rerank='proj')
                idx.fit_projections(B,rerank_projections=stable_projection(Y,b,m,norms,p))
                if j==0: rc[q],nc[q],pred_c[q]=candidate_diagnostic(idx,Q,truths[f],labels[b],scores,norms,q,b,p,a.chunk)
                per[m]['rerank_bytes_by_fold'].append(int(len(b)*m*4)); per[m]['index_bytes_by_fold'].append(idx.index_bytes())
                for start in range(0,len(q),a.chunk):
                    stop=min(start+a.chunk,len(q)); sub=q[start:stop]
                    t=time.perf_counter(); ids,_,stats=idx.query_projections(Q[start:stop],a.k,rerank_query_projections=stable_projection(Y,sub,m,norms,p)); per[m]['seconds_query']+=time.perf_counter()-t
                    if not np.array_equal(stats['n_candidates'],nc[sub]): raise ValueError('Candidatos distintos entre m')
                    pred[m][sub]=knn_vote(ids,labels[b],empty_label=EMPTY); rec[m][sub]=recall_rows(ids,truths[f][start:stop])
                if np.any(rec[m][q]>rc[q]+1e-10): raise ValueError('Recall superior al techo de candidatos')
                del idx
                print(f'p={p} semilla={seed} fold={f} m={m}: listo',flush=True)
        frac=nc/(n-np.bincount(folds)[folds]); summary['lsh'][str(seed)]={}
        for m in ms:
            summary['lsh'][str(seed)][str(m)]=dict(accuracy=float(np.mean(pred[m]==labels)),recall_medio=float(rec[m].mean()),fraccion_candidatos_media=float(frac.mean()),concordancia_con_exacto=float(np.mean(pred[m]==exact)),recall_candidatos_medio=float(rc.mean()),accuracy_candidatos_exactos=float(np.mean(pred_c==labels)),**per[m])
        for i in range(n):
            row=dict(fold=int(folds[i]),semilla=seed,fila=i,patient_id=str(pids[i]),sample_id=str(sids[i]),tipo_real=str(labels[i]),pred_exacto=str(exact[i]))
            row.update({f'pred_lsh_m{m}':str(pred[m][i]) for m in ms}); row.update({f'recall_m{m}':round(float(rec[m][i]),4) for m in ms})
            row.update(n_candidatos=int(nc[i]),recall_candidatos=float(rc[i]),pred_candidatos_exactos=str(pred_c[i]),pureza_vecinos_exactos=float(purity[i]),margen_voto_exacto=float(margin[i])); rows.append(row)
    with (a.out/'predicciones_kfold.csv').open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (a.out/'resumen_m.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'OK: {len(rows)} filas; {a.out}',flush=True)
if __name__=='__main__': main()
