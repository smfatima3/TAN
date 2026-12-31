"""Check CPU preflight archive against the study protocol and local runner."""
import sys,hashlib,json,zipfile
from pathlib import Path

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main(path,expected):
    if sha(Path(path).read_bytes())!=expected:
        raise ValueError('Preflight SHA mismatch')
    with zipfile.ZipFile(path) as z:
        gate=json.loads(z.read('gate.json'))
        print('Passed',gate['passed'])
        for ds,n,k,m in [('wiki',8000,500,2000),('hotpot',12000,750,3000)]:
            ready,split,report=[json.loads(z.read(f'{ds}/{name}.json')) for name in ['ready','split','pilot']]
            if gate['reports'][ds]!=report or report['split']!=sha(z.read(f'{ds}/split.json')):
                raise ValueError('Inconsistent preflight')
            if any(split['overlap'].values()) or (split['train']['questions'],split['test']['questions'],report['train'],report['valid'])!=(n,m,n-k,k):
                raise ValueError('Inconsistent cohort')
            print(ds,split['test']['types'],'Overlap',split['overlap'],'Internal shared',split['pilot_shared_title_body'])
            print('Teacher',report['teacher'],'CPU seconds',report['cpu_seconds'])
            for method,pts in report['means'].items():
                print(method,*[round(v,5) for v in pts])
            print('revised minus control pp by seed',[round(b[0]-a[0],4) for a,b in zip(report['by_seed']['control'], report['by_seed']['revised'])])
            print('Runner source mismatch',[f for f,h in ready['source'].items() if sha(Path(__file__).with_name(f).read_bytes())!=h])
            print('Evaluation IDs digest',split['test']['ids_sha256'])
if __name__=='__main__':
    main(*sys.argv[1:])
