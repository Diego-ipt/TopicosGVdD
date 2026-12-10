"""Prepara, ejecuta y analiza p=1 y p=2; mantiene intacto el k-fold SimHash."""
import argparse,json,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def run(script,*args):
    cmd=[sys.executable,str(ROOT/'scripts'/script),*map(str,args)]; print('>>>',' '.join(cmd),flush=True); subprocess.run(cmd,check=True,cwd=ROOT)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path); p.add_argument('--p',type=int,nargs='+',choices=[1,2],default=[2,1]); p.add_argument('--data',type=Path,default=Path('data/kfold_pstable')); p.add_argument('--out',type=Path,default=Path('results/kfold_pstable'))
    p.add_argument('--batch-size',type=int,default=256); p.add_argument('--chunk',type=int,default=32); p.add_argument('--matrices',choices=['seleccion','todas','ninguna'],default='seleccion')
    p.add_argument('--solo-evaluar',action='store_true',help='Usar preparaciones existentes'); p.add_argument('--repreparar',action='store_true',help='No reutilizar pasadas completas'); p.add_argument('--sin-figuras',action='store_true'); p.add_argument('--comparar',action='store_true',help='Comparar con SimHash después de ambas variantes')
    p.add_argument('--separabilidad',type=Path,help='CSV opcional de caracterización para comparación')
    a=p.parse_args(); raw=a.raw.resolve(); data=a.data.resolve(); out=a.out.resolve(); sim=ROOT/'results/kfold'; seeds=[2026,2027,2028]; ms=[64,128,256,512,1024,2048,4096]
    for method in dict.fromkeys(a.p):
        d=data/f'p{method}'; r=out/f'p{method}'
        if not a.solo_evaluar:
            for seed in seeds:
                meta=json.loads((d/'metadata.json').read_text()) if (d/'metadata.json').exists() else {}
                exact_name='l1' if method==1 else 'gram'; exact_ready=meta.get('exact_from_seed_pass')==2026 and all((d/f'{exact_name}_f{f}.npy').exists() for f in range(5))
                complete=(meta.get('p')==method and meta.get('k')==5 and meta.get('fold_seed')==2026 and meta.get('cols')==4096 and meta.get('max_genes') is None and meta.get('cohort_total')==9227 and str(seed) in meta.get('passes',{}) and exact_ready and all((d/f'Y_f{f}_s{seed}.npy').exists() and (d/f'sqnorm_f{f}.npy').exists() for f in range(5)))
                if complete and not a.repreparar: print(f'p={method} semilla={seed}: preparación existente',flush=True); continue
                args=[raw,'--out',d,'--p',method,'--k',5,'--fold-seed',2026,'--cols',4096,'--lsh-seed',seed,'--batch-size',a.batch_size]
                if seed!=2026: args.append('--no-exact')
                run('kfold_preparar.py',*args)
        run('kfold_e2lsh_m.py','--p',method,'--data',d,'--out',r,'--seeds',*seeds,'--ms',*ms,'--k',10,'--chunk',a.chunk,'--simhash-csv',sim/'predicciones_kfold.csv')
        run('analizar_kfold.py','--predicciones',r/'predicciones_kfold.csv','--out',r/'estadisticas')
        if not a.sin_figuras: run('graficar_estadisticas.py','--data',r/'estadisticas','--matrices',a.matrices)
    if a.comparar:
        run('analizar_kfold.py','--predicciones',sim/'predicciones_kfold.csv','--out',sim/'estadisticas')
        args=['--simhash',sim,'--p2',out/'p2','--p1',out/'p1']
        if a.separabilidad: args.extend(['--separabilidad',a.separabilidad.resolve()])
        run('comparar_kfold.py',*args)
if __name__=='__main__': main()
