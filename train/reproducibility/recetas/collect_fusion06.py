"""Read-only selective export. Requires the existing local dataset and AWS CLI profile taller."""
import argparse, hashlib, io, json, subprocess, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
FOLDS={0:('2024061600','2024070100'),1:('2024060100','2024061600'),2:('2024051600','2024060100')}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def save_array(z,name,x):
    b=io.BytesIO();np.save(b,x,allow_pickle=False);z.writestr(name,b.getvalue())
def reduce(p,t,expected,full,sample_times):
    times=np.load(t,allow_pickle=False).astype(str)
    assert np.array_equal(times,expected),f'Timestamps differ: {t}'
    x=np.load(p,allow_pickle=False,mmap_mode='r')
    assert x.shape==(len(times),70,35,4),f'Shape mismatch {p}: {x.shape}'
    assert np.isfinite(x).all() and (x[...,0]>=0).all() and (x[...,0]<=100).all(),f'Invalid values: {p}'
    if full:
        keep=np.isin(times,sample_times)
        assert np.array_equal(np.sort(times[keep]),np.sort(sample_times)),'Missing test timestamps'
    else:
        keep=np.array([int(s[-2:])%3==0 for s in times])
    return np.asarray(x[keep]),times[keep]
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scope',choices=['all','local','aws'],default='all');a=p.parse_args()
    root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((HERE/'selection.json').read_text(encoding='utf-8'))
    with np.load(root/'data/train.npz',allow_pickle=False) as d:train=d['times'].astype(str)
    with np.load(root/'data/test.npz',allow_pickle=False) as d:test=d['times'].astype(str)
    sample=pd.read_csv(root/'data/sample_submission.csv',usecols=['id'],dtype=str)
    st=sample.id.str.split('_').str[0].unique().astype(str)
    assert len(sample)==646800 and sample.id.is_unique and len(st)==264
    print('Export only evaluation hours; original files unchanged.',flush=True)
    for group,items in plan['groups'].items():
        if a.scope!='all' and group.lower().startswith(a.scope)==False:continue
        target=out/f'FUSION06_{group}.zip';tmp=target.with_suffix('.zip.tmp')
        if target.exists():
            with zipfile.ZipFile(target) as z:
                old=json.loads(z.read('manifest.json'))
                assert old['campaign']==plan['campaign'] and [x['name'] for x in old['runs']]==[x['name'] for x in items] and z.testzip() is None, f'Existing archive invalid: {target}'
            print('EXISTS',target,flush=True);continue
        records=[]
        try:
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
                for i,item in enumerate(items,1):
                    name=item['name'];kind='test' if item['full'] else 'val';fn=kind+'_pred.npy';tn=kind+'_times.npy'
                    print(group,f'{i}/{len(items)}',name,flush=True)
                    if item['full']:expected=test
                    else:
                        lo,hi=FOLDS[item['fold']];expected=train[(train>=lo)&(train<hi)]
                    with tempfile.TemporaryDirectory(prefix='f06_') as td:
                        if item['source']=='AWS':
                            d=Path(td);uri=plan['campaign']+'/'+item['path']
                            for f in [fn,tn,'DONE']:
                                subprocess.run(['aws','--profile','taller','--region','us-east-1','s3','cp',uri+'/'+f,str(d/f),'--only-show-errors'],check=True,timeout=600)
                        else:d=root/'train/runs'/name
                        assert (d/'DONE').is_file(),f'No DONE: {name}'
                        x,t=reduce(d/fn,d/tn,expected,item['full'],st)
                        rec={**item,'original_pred_sha256':sha(d/fn),'original_times_sha256':sha(d/tn),'shape':list(x.shape),'subset':'sample times' if item['full'] else 'UTC hour divisible by 3'}
                        save_array(z,name+'/'+fn,x);save_array(z,name+'/'+tn,t)
                        z.writestr(name+'/result.json',json.dumps(item['result']));z.writestr(name+'/night08_provenance.json',json.dumps(item['provenance']));records.append(rec)
                z.writestr('manifest.json',json.dumps({'campaign':plan['campaign'],'group':group,'runs':records},indent=2))
            with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
            tmp.replace(target);print('OK',target,round(target.stat().st_size/2**20,1),'MiB',flush=True)
        except BaseException:
            tmp.unlink(missing_ok=True);raise
    print('EXPORT END',out,flush=True)
if __name__=='__main__':main()
