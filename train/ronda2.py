"""Segunda ronda: amplía la cola sin alterar los scripts ni corridas de ronda 1."""
import noche

# Cada variante usa nombres nuevos para que los checkpoints de ronda 1 permanezcan intactos.
base = '--base interp --bias_days 30 --lags -3 -2 -1 0 1 2 3 --feats vap daily --loss metric --epochs 15 --swa_from 8 --width 96 --amp'.split()
ref = base + ['--ref_train','--xattn','--postnorm']
conv = base.copy(); conv[conv.index('--width')+1]='64'; conv += ['--convlstm']
recent = base.copy(); recent[recent.index('--width')+1]='64'; recent[recent.index('--bias_days')+1]='14'; recent += ['--xattn','--postnorm']

def setarg(opts, name, values):
    out=list(opts)
    if name in out:
        i=out.index(name); j=i+1
        while j<len(out) and not out[j].startswith('--'): j+=1
        out[i:j]=[name]+[str(v) for v in values]
    else: out.extend([name]+[str(v) for v in values])
    return out

def variant(opts, **kw):
    for name, values in kw.items():
        opts=setarg(opts,'--'+name,values if isinstance(values,(tuple,list)) else [values])
    return opts

GPU2={
    'r2_ref14': variant(ref,bias_days=14),
    'r2_ref60': variant(ref,bias_days=60),
    'r2_conv96': variant(conv,width=96),
    'r2_conv14': variant(conv,bias_days=14),
    'r2_convx': conv+['--xattn','--postnorm'],
    'r2_refwind': variant(ref,feats=['vap','daily','wind'])+['--static_plus'],
    'r2_refinit': ref+['--init','--hour_onehot'],
    'r2_reflong': variant(ref,lags=list(range(-6,7))),
    'r2_refdrop': variant(ref,drop=.1,lr=.001),
    'r2_ref24': variant(ref,epochs=24,swa_from=12,lr=.0015),
    'r2_recentrep': variant(recent,recent_days=30,recent_rep=2),
    'r2_recent_s2': variant(recent,seed=2),
    'r2_window14': variant(base,width=64,bias_days=14)+['--swin'],
}
# Same original boost setup but more trees/rows are global flags, so isolate by name.
CPU2={
    'r2_boost14':['--kind','boost','--components','32','--bias_days','14'],
    'r2_boost60':['--kind','boost','--components','32','--bias_days','60'],
}
if __name__=='__main__':
    import sys
    # Default selects only round 2, explicit --names can select either round (also for --mode full).
    noche.GPU.update(GPU2); noche.CPU.update(CPU2)
    if '--names' not in sys.argv:
        if '--mode' in sys.argv and sys.argv[sys.argv.index('--mode')+1]=='full':
            raise SystemExit('Para full especifica --names con los integrantes elegidos.')
        sys.argv += ['--names']+list(GPU2)+list(CPU2)
    noche.main()
