import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from time import perf_counter
from datetime import datetime
import json,platform,sys,argparse
from importlib.metadata import version
from download_and_audit import RESULTS,DATA,audit,dump

def environment(args,epochs):
    import psutil
    cpu=platform.processor()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    return dict(started=datetime.now().isoformat(),argv=sys.argv,os=platform.platform(),cpu=cpu,
        ram_bytes=psutil.virtual_memory().total,physical_cores=psutil.cpu_count(False),
        logical_cpus=os.cpu_count(),python=sys.version,seed=42,random_seed='42 + machine index',
        workers=args.workers,epochs=epochs,batch_size=256,stride_train=5,window=30,
        optimizer='Adam',lr=.001,threads=1,split='first floor(0.8*n) rows for model fitting',
        packages={p:version(p) for p in ('numpy','scipy','torch','scikit-learn','pandas','matplotlib','psutil')})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['smoke','full','ablation','scalability','plot'],required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    start=perf_counter()
    mode=args.mode
    if mode in ('smoke','full'):
        from experiment import run_main
        epochs=2 if mode=='smoke' else 8
        out=args.out or RESULTS/(mode+'-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
        out.mkdir(exist_ok=False,parents=True)
        print(out,flush=True)
        env=environment(args,epochs)
        dump(out/'environment.json',env)
        report=audit()
        dump(out/'data_audit.json',report)
        run_main(out,mode,args.workers,epochs,report)
        env['wall_s']=perf_counter()-start
        dump(out/'environment.json',env)
    else:
        out=args.out or sorted(RESULTS.glob('full-*'))[-1]
        assert all(json.loads((out/'sanity_checks.json').read_text()).values())
        if mode=='ablation':
            from ablation import run
            run(out,args.workers)
        if mode=='scalability':
            from benchmark import run
            run(out)
        if mode=='plot':
            from validate import verify
            verify(out)
            from plot_figures import run
            run(out)
    print(mode,'seconds',round(perf_counter()-start,2),flush=True)

if __name__=='__main__':
    main()
