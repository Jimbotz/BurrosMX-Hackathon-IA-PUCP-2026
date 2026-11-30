"""Import private team artifacts, never overwrite existing files. Default dry-run."""
import argparse,hashlib,shutil,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]

def dest(name):
    p=PurePosixPath(name.replace('\\','/'));a=p.parts
    if p.is_absolute() or '..' in a or any(':' in x for x in a):raise ValueError(name)
    for i,x in enumerate(a):
        if x in ('pc2060_repro','pc2060_resultados'):return ROOT.joinpath(*a[i:])
        if tuple(a[i:i+2])==('train','runs') and len(a)>i+2:
            k=a[i+2]
            if k.startswith(tuple(f'r{j}_' for j in range(8,14))+tuple(f'full_r{j}_' for j in range(8,14))+('maestro',)):return ROOT.joinpath(*a[i:])
    return None

def sha(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('archives',nargs='+',type=Path);p.add_argument('--apply',action='store_true');a=p.parse_args();jobs=[];seen={};conflicts=[];skipped=[]
    for zpath in a.archives:
        with zipfile.ZipFile(zpath) as z:
            for item in z.infolist():
                if item.is_dir():continue
                d=dest(item.filename)
                if d is None:skipped.append(item.filename);continue
                if not d.resolve().is_relative_to(ROOT.resolve()):raise ValueError(str(d))
                if d.exists() or d in seen:
                    with z.open(item) as f:h=sha(f)
                    if d.exists():
                        with d.open('rb') as f:other=sha(f)
                    else:
                        zz,nn=seen[d]
                        with zipfile.ZipFile(zz) as z2,z2.open(nn) as f:other=sha(f)
                    if h!=other:conflicts.append(str(d))
                else:jobs.append((zpath,item.filename,d,item.file_size));seen[d]=(zpath,item.filename)
    print('Nuevos:',len(jobs),'GiB:',round(sum(x[3] for x in jobs)/1024**3,2),'omitidos fuera de allowlist:',len(skipped),'conflictos:',conflicts,flush=True)
    if conflicts:raise SystemExit('No se ha copiado nada: resolver conflictos primero.')
    if not a.apply:return
    if shutil.disk_usage(ROOT).free < sum(x[3] for x in jobs)+2*1024**3:raise SystemExit('Espacio insuficiente')
    for zpath,name,d,_ in jobs:
        d.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(zpath) as z,z.open(name) as f,d.open('xb') as o:shutil.copyfileobj(f,o,1024*1024)
    print('Importado sin reemplazar archivos existentes.')
if __name__=='__main__':main()
