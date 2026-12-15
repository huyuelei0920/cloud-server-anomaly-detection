"""Pinned SMD data access and checks. All interval coordinates are [start, stop)."""
from pathlib import Path
from hashlib import sha256
import json
from zipfile import ZipFile
from urllib.request import urlretrieve
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'ServerMachineDataset'
CACHE = ROOT / 'data' / 'arrays'
RESULTS = ROOT / 'results'
COMMIT = '7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4'
URL = 'https://codeload.github.com/NetManAIOps/OmniAnomaly/zip/' + COMMIT
EXPECTED = 'c50cffbdfb053b09d8850ae53d5384e633092e61b6f3af95f4cabb42a1a63cd7'
MACHINES = [f'machine-{g}-{i}' for g,n in enumerate([8,9,11],1) for i in range(1,n+1)]
DIRS = ('train','test','test_label','interpretation_label')
FILES = sorted(f'{d}/{m}.txt' for d in DIRS for m in MACHINES)

def dump(file, obj):
    Path(file).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

def acquire():
    DATA.mkdir(parents=True,exist_ok=True)
    missing = [f for f in FILES+['LICENSE'] if not (DATA/f).exists()]
    if not missing:
        return
    path = DATA.parent/'OmniAnomaly.zip'
    if not path.exists():
        tmp = path.with_suffix('.download')
        urlretrieve(URL,tmp)
        with ZipFile(tmp) as z:
            assert z.comment.decode() == COMMIT
        tmp.replace(path)
    with ZipFile(path) as z:
        if z.comment.decode()!=COMMIT:
            raise ValueError('Unexpected source revision')
        base = z.namelist()[0].split('/')[0]+'/ServerMachineDataset/'
        for rel in missing:
            dest = DATA/rel
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(z.read(base+rel))

def intervals(y):
    return np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).tolist()

def annotations(machine):
    lines = (DATA/'interpretation_label'/f'{machine}.txt').read_text().strip().splitlines()
    for line in lines:
        span, dims = line.split(':')
        a,b = map(int,span.split('-'))
        yield a,b,sorted({int(j)-1 for j in dims.split(',')})

def load(machine, field):
    return np.load(CACHE/f'{machine}_{field}.npy',mmap_mode='r',allow_pickle=False)

def audit():
    acquire()
    CACHE.mkdir(exist_ok=True)
    for folder in DIRS:
        if sorted(x.stem for x in (DATA/folder).glob('*.txt'))!=sorted(MACHINES):
            raise ValueError(f'Wrong file list in {folder}')
    files = {p:sha256((DATA/p).read_bytes()).hexdigest() for p in FILES}
    manifest = ''.join(f'{h}  {p}\n' for p,h in files.items())
    digest = sha256(manifest.encode()).hexdigest()
    if digest!=EXPECTED:
        raise ValueError('SMD contents differ from the pinned 112-file manifest')
    machines, differences = {},{}
    for m in MACHINES:
        def parse(d):
            x = np.loadtxt(DATA/d/(m+'.txt'),delimiter=',',dtype=np.float32)
            assert np.isfinite(x).all() and x.dtype==np.float32
            if d=='test_label':
                assert x.ndim==1 and np.isin(x,[0,1]).all()
                x=x.astype(np.uint8)
            else:
                assert x.ndim==2 and x.shape[1]==38
            np.save(CACHE/f'{m}_{d}.npy',x,allow_pickle=False)
            return x
        train,test,y = map(parse,DIRS[:3])
        assert len(y)==len(test)
        events = intervals(y)
        spans = []
        for a,b,dims in annotations(m):
            assert 0<=a<b<=len(y) and dims and 0<=min(dims)<=max(dims)<38
            spans.append([a,b])
        if sorted(spans)!=events:
            differences[m]=dict(point_only=[t for t in events if t not in spans],
                                interpretation_only=[t for t in spans if t not in events])
        cut = len(train)*4//5
        machines[m] = dict(train=len(train),fit=cut,cal=len(train)-cut,test=len(test),
            train_min=float(train.min()),train_max=float(train.max()),
            test_min=float(test.min()),test_max=float(test.max()),
            constants_train=int((train.std(0,dtype='f8')<1e-8).sum()),
            constants_fit=int((train[:cut].std(0,dtype='f8')<1e-8).sum()),
            positives=int(y.sum()),rate=float(y.mean()),events=len(events),
            mean_duration=float(y.sum()/len(events)),durations=[b-a for a,b in events],
            interpretation_intervals=len(spans))
    sums = {k:sum(x[k] for x in machines.values()) for k in (
        'train','fit','cal','test','positives','events','interpretation_intervals')}
    sums.update(rows=sums['train']+sums['test'],rate=sums['positives']/sums['test'],
                dimensions=38,machines=len(machines),files=len(files))
    report = dict(source=URL,commit=COMMIT,license=(DATA/'LICENSE').read_text(),
        sha256=digest,manifest_format='sorted SHA256, two spaces, path, LF',
        totals=sums,machines=machines,interval_differences=differences,
        intervals='zero-based half-open time; one-based dimension IDs in file',
        file_sha256=files)
    dump(DATA.parent/'data_audit.json',report)
    print(sums,flush=True)
    return report

if __name__=='__main__':
    audit()
