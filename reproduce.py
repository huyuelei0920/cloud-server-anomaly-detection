"""Run from this project or pass --check to verify an existing result."""
from datetime import datetime
from pathlib import Path
import argparse,os,sys,subprocess

ROOT=Path(__file__).resolve().parent
def execute(*args):
    cmd=[sys.executable,'-u',*map(str,args)]
    print('>',subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,check=True,cwd=ROOT,env={**os.environ,'PYTHONUTF8':'1'})

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--check',type=Path,help='Verify saved results without retraining')
    cli.add_argument('--workers',type=int,default=4)
    args=cli.parse_args()
    execute('src/test_protocol.py','-v')
    if args.check:
        out=args.check.resolve()
        if not (out/'scores').is_dir():
            raise FileNotFoundError(out)
        execute('src/download_and_audit.py')
        execute('src/validate.py',out)
    else:
        suffix=datetime.now().strftime('%Y%m%d-%H%M%S')
        out=ROOT/'results'/('full-'+suffix)
        for mode in ('smoke','full','ablation','scalability','plot'):
            path=ROOT/'results'/('smoke-'+suffix) if mode=='smoke' else out
            execute('src/run_experiments.py','--mode',mode,'--workers',args.workers,'--out',path)
    print(out/'REPORT.html')

if __name__=='__main__':
    main()
