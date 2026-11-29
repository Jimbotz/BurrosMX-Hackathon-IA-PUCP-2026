"""Export small reproducibility metadata only. Does not copy data, predictions or weights."""
import argparse,json,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUNS=ROOT/'train/runs'
def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',default='r7_checkpoint');a=p.parse_args();assert a.tag.replace('_','').replace('-','').isalnum()
    dst=ROOT/'docs/versiones'/a.tag;dst.mkdir(parents=True,exist_ok=True)
    results={}
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or not (d/'DONE').exists():continue
        if not d.name.startswith(('n_','r2_','r3_','r4_','r5_','r6_','r7_','full_n_','full_r2_','full_r3_','full_r4_','full_r5_','full_r6_','full_r7_','corrector_r')):continue
        row={}
        for n in ('args.json','result.json','plan.json'):
            if (d/n).exists():row[n]=json.loads((d/n).read_text(encoding='utf-8'))
        results[d.name]=row
    (dst/'corridas.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    for f in sorted(RUNS.glob('*')):
        if not f.is_file():continue
        if f.name.endswith('_plan.json') or f.name in ('pesos_ronda2.json','noche_weights.json'):
            (dst/f.name).write_text(f.read_text(encoding='utf-8'),encoding='utf-8')
        elif f.name=='resumen_noche.csv' or f.name.endswith(('_report.csv','_candidates.csv')):
            with f.open(encoding='utf-8-sig',newline='') as fd: rows=list(csv.DictReader(fd))
            (dst/(f.stem+'.json')).write_text(json.dumps(rows,indent=2),encoding='utf-8')
    manifests={}
    for f in sorted(RUNS.glob('submission_*.csv')):
        h=hashlib.sha256()
        with f.open('rb') as fd:
            for chunk in iter(lambda:fd.read(1024*1024),b''):h.update(chunk)
        manifests[f.name]={'bytes':f.stat().st_size,'sha256':h.hexdigest()}
    (dst/'submission_manifest.json').write_text(json.dumps(manifests,indent=2),encoding='utf-8');print('Metadata:',dst,'corridas:',len(results))
if __name__=='__main__':main()
