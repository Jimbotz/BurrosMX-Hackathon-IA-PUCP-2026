"""Numerical parity of final tail from archived FUSION41 output, not full neural inference."""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from inference_tail import FinalModel
HERE=Path(__file__).resolve().parent
COLS=['RH','T','U','V']
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replay(test,sample,base_csv,output,reference_init=None,reference_split=None):
    model=FinalModel();m=json.loads((HERE/'correctores/init53_export_manifest.json').read_text());s=json.loads((HERE/'split81_export_manifest.json').read_text());assert sha(test)==m['input_hashes']['test'] and sha(sample)==m['input_hashes']['sample'] and sha(base_csv)==m['input_hashes']['champion']
    base=pd.read_csv(base_csv,dtype={'id':str},float_precision='round_trip');sm=pd.read_csv(sample,dtype={'id':str});assert list(base)==['id']+COLS and np.array_equal(base.id,sm.id)
    tt=np.unique(base.id.str[:10]);ids=np.array([f'{t}_{i:02d}_{j:02d}' for t in tt for i in range(70) for j in range(35)]);assert len(tt)==264 and np.array_equal(ids,base.id)
    with np.load(test,allow_pickle=False) as f:X,t=f['X'],f['times'].astype(str)
    b=base[COLS].to_numpy().reshape(-1,70,35,4);p=model.apply(X,t,tt,b,'init53');q=model.apply(X,t,tt,b,'split81_tu');out=Path(output);out.mkdir(parents=True,exist_ok=True);report={}
    for name,a,ref,expected in [('submission_init53_experimental.csv',p,reference_init,m['files']['submission_init53_experimental.csv']),('submission_split81_tu_exploratory.csv',q,reference_split,s['files']['submission_split81_tu_exploratory.csv']['sha256'])]:
        assert np.isfinite(a).all() and a[...,0].min()>=0 and a[...,0].max()<=100;df=pd.DataFrame(a.reshape(-1,4),columns=COLS);df.insert(0,'id',ids);path=out/name;df.to_csv(path,index=False,float_format='%.8f',lineterminator='\r\n');item={'rows':len(df),'sha256':sha(path),'reference_sha256':expected,'byte_identical':sha(path)==expected}
        if ref is not None:
            assert sha(ref)==expected;dfref=pd.read_csv(ref,float_precision='round_trip');assert np.array_equal(dfref.id,ids);d=a.reshape(-1,4)-dfref[COLS].to_numpy();item.update(max_abs=float(np.max(abs(d))),rms=np.sqrt((d*d).mean(0)).tolist());assert item['max_abs']<2e-8
        report[name]=item
    (out/'parity_tail.json').write_text(json.dumps(report,indent=2));return report
