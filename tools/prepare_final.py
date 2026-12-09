"""Prepare local delivery. No AWS, network, training of neural nets, or uploads."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,os,shutil,sys,zipfile
P=Path(__file__).resolve().parents[1];R=P/'train/reproducibility';sys.path.insert(0,str(R))
from fusion41_engine import sha,js,need,EXTRA,DATA_HASH,resolve_runs,ALL,freeze
N=R/'neural'
def safe_extract(path,dest,expected):
    need(sha(path)==expected,'archive hash mismatch '+str(path));dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            q=PurePosixPath(i.filename.replace('\\','/'));need(not q.is_absolute() and '..' not in q.parts and ':' not in str(q),'unsafe archive path')
            if i.is_dir():continue
            destfile=dest.joinpath(*q.parts);destfile.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as src,destfile.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
    print('EXTRACTED',path.name,flush=True)
def zip_selected(dest,root,files):
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for f in files:z.write(f,f.relative_to(root).as_posix())
def r30_sources(a,roots):
    d=N/'engines/r30';m=js(d/'source_manifest.json');pending={f:h for f,h in m.items() if not (d/f).exists() or sha(d/f)!=h}
    def accept(name,raw):
        if name in pending and hashlib.sha256(raw).hexdigest()==pending[name]:
            (d/name).write_bytes(raw);del pending[name];print('R30 SOURCE VERIFIED',name,flush=True)
    # Prefer exact original location; search only missing expected source names.
    for b in [a.ml/'RECOVERY66_R30/code',a.ml,a.aws,a.repo]:
        if not b.is_dir() or not pending:continue
        if b.name=='code':
            for name in list(pending):
                f=b/name
                if f.is_file():accept(name,f.read_bytes())
        else:
            for dp,ds,fs in os.walk(b):
                ds[:]=[x for x in ds if x not in ('.venv','node_modules','.git','__pycache__','runs','data')]
                for name in set(fs)&set(pending):accept(name,(Path(dp)/name).read_bytes())
                if not pending:break
    # The sources archive is small and already available.
    for f in [a.ml/'ENTREGA_CHECKPOINTS/SOURCES_ORIGINALS.zip',a.downloads/'SOURCES_ORIGINALS.zip']:
        if f.is_file() and pending:
            with zipfile.ZipFile(f) as z:
                for i in z.infolist():
                    n=PurePosixPath(i.filename).name
                    if n in pending and i.file_size<5*1024*1024:accept(n,z.read(i))
    need(not pending,'R30 source files missing: '+json.dumps(pending))
    zip_selected(a.out/'R30_SOURCES_VERIFIED.zip',P,[d/f for f in m]+[d/'source_manifest.json',d/'replay67_r30.py']);return m

def main(a):
    a.out.mkdir(parents=True,exist_ok=True);weights=a.out/'weights';m=js(P/'evidence/delivery_manifest.json');r17=js(P/'evidence/r17_recovery_report.json');d=a.ml/'ENTREGA_CHECKPOINTS';roots=[weights,a.ml/'train/runs',a.repo/'train/runs']
    for name,paths,h in [('FUSION41',[d/'CHECKPOINTS_FUSION41.zip',a.downloads/'CHECKPOINTS_FUSION41.zip'],m['bundles']['FUSION41']['sha256']),('R30',[d/'CHECKPOINTS_R30.zip',a.downloads/'CHECKPOINTS_R30.zip'],m['bundles']['R30']['sha256']),('R17',[a.ml/'R17_RESCUE/output/CHECKPOINTS_R17_VERIFIED.zip',a.downloads/'CHECKPOINTS_R17_VERIFIED.zip'],r17['sha256'])]:
        f=next((p for p in paths if p.is_file()),None);need(f is not None,'missing '+name+' zip');marker=weights/name/'.archive_sha256'
        if not marker.is_file() or marker.read_text()!=h:safe_extract(f,weights/name,h);marker.write_text(h)
    # Eight models absent in first delivery were found in RECOVERY62 at exact original run paths.
    extras=weights/'DATA01_DATA03';extras.mkdir(parents=True,exist_ok=True);files=[];ledger={}
    for n in EXTRA:
        candidates=[b/n for b in (a.ml/'train/runs',a.repo/'train/runs',extras)]
        hits=[]
        for c in candidates:
            if all((c/f).is_file() for f in ('args.json','stats.npz','model.pt')):
                cfg=js(c/'args.json')
                if cfg.get('name')==n and cfg.get('full') is True:hits.append((c,{f:sha(c/f) for f in ('args.json','stats.npz','model.pt')}))
        need(hits,'missing DATA01/DATA03 '+n);need(len({tuple(sorted(h.items())) for _,h in hits})==1,'conflicting DATA01/DATA03 '+n)
        src,hs=hits[0];dst=extras/n;dst.mkdir(exist_ok=True)
        for f in ('args.json','stats.npz','model.pt','result.json'):
            if (src/f).is_file():
                if (src/f).resolve()!=(dst/f).resolve():shutil.copy2(src/f,dst/f)
                files.append(dst/f)
        ledger[n]={'hashes':hs,'source':str(src),'status':'LOCAL_FULL_MATCH; historical inference verification required'}
    (extras/'manifest_extra.json').write_text(json.dumps(ledger,indent=2));files.append(extras/'manifest_extra.json');zip_selected(a.out/'CHECKPOINTS_DATA01_DATA03.zip',extras,files)
    r30_sources(a,roots)
    # Preflight uses only installed weights; no archived test predictions are copied.
    runs,issues,unverified=resolve_runs([weights]);report={'required':len(ALL),'resolved':len(runs),'issues':issues,'without_prior_checkpoint_hash':unverified,'extra':ledger};(a.out/'preflight.json').write_text(json.dumps(report,indent=2));print('PREFLIGHT',len(runs),'/',len(ALL),flush=True);need(not issues,str(issues))
    refs=a.out/'references';refs.mkdir(exist_ok=True)
    internal=next((f for f in [a.downloads/'BURROSMX_REPRO_INPUTS_INTERNAL.zip',a.ml/'ENTREGA_RELEVO/BURROSMX_REPRO_INPUTS_INTERNAL.zip',P/'BURROSMX_REPRO_INPUTS_INTERNAL.zip'] if f.is_file()),None)
    names=['submission_fusion41_experimental.csv','submission_init53_experimental.csv','submission_split81_tu_exploratory.csv']
    if internal:
        with zipfile.ZipFile(internal) as z:
            for i in z.infolist():
                n=PurePosixPath(i.filename).name
                if n in names+['proxy_oof.npz']:
                    with z.open(i) as f,(refs/n).open('wb') as out:shutil.copyfileobj(f,out)
    for name in names:
        if (refs/name).exists():continue
        candidates=[a.ml/'FUSION41_experimental'/name,a.ml/'INIT53_experimental'/name,a.downloads/name,a.ml/'campaign81'/name,a.ml/'INIT53_audit'/name]
        f=next((v for v in candidates if v.is_file()),None)
        if f:shutil.copy2(f,refs/name)
    for f in DATA_HASH:need(sha(a.ml/'data'/f)==DATA_HASH[f],'official Kaggle data hash '+f)
    freeze(a.ml/'data',a.out/'assets')
    print('INSTALL COMPLETE; checkpoint packages:',a.out/'CHECKPOINTS_DATA01_DATA03.zip',a.out/'R30_SOURCES_VERIFIED.zip',flush=True)
    print('REPLAY REFERENCE STATUS', {n:(refs/n).is_file() for n in names},flush=True)
    return weights,refs
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ml',type=Path,required=True);p.add_argument('--aws',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--downloads',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a)
