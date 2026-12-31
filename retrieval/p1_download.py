"""Read-only download of the pinned public dataset files, no model or API requests."""
import ast, hashlib, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests
def pinned(fname):
    node=ast.parse(pathlib.Path(__file__).with_name(fname+'.py').read_bytes())
    return {o.targets[0].id:ast.literal_eval(o.value) for o in node.body if isinstance(o,ast.Assign) and isinstance(o.targets[0],ast.Name) and o.targets[0].id in ('REPO','REVISION','FILES')}
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def download(entry):
    path,url,expected=entry
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists() and sha(path)==expected: return
    for i in range(5):
        try:
            print('Downloading',path,flush=True)
            with requests.get(url+('' if i==0 else '?download=true&retry='+str(i)),stream=True,timeout=(20,120)) as r:
                if r.status_code!=200:
                    print(path,r.status_code,flush=True)
                    raise ValueError('unexpected status')
                with path.with_suffix('.part').open('wb') as f:
                    for block in r.iter_content(1<<19): f.write(block)
            if sha(path.with_suffix('.part'))!=expected: raise ValueError('Unexpected digest')
            path.with_suffix('.part').replace(path)
            print('Verified',path,path.stat().st_size,flush=True)
            return
        except Exception as ex:
            print(path,type(ex).__name__,flush=True)
            time.sleep(3+i)
    raise RuntimeError(str(path))
def main(root,ds):
    files=[]
    for k in ds:
        config=pinned('h10_data' if k=='wiki' else 'h6_hotpot')
        for f,h in config['FILES'].items():
            url='https://huggingface.co/datasets/'+config['REPO']+'/resolve/'+config['REVISION']+'/'+('distractor/' if k=='hotpot' else '')+f
            files.append((root/k/f,url,h))
    with ThreadPoolExecutor(3) as ex: list(ex.map(download,files))
if __name__=='__main__': main(pathlib.Path(sys.argv[1]),sys.argv[2:] or ['wiki','hotpot'])
