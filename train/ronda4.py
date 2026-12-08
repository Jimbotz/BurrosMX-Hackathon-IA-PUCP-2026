"""Ronda 4: reutiliza el orquestador probado R3, añade solamente nuevas configuraciones."""
import ronda3 as r
from ronda2 import variant
BASE='--base interp --bias_days 14 --lags -3 -2 -1 0 1 2 3 --feats vap daily wind --loss metric --epochs 20 --swa_from 10 --width 32 --amp --ref_train --static_plus --init --hour_onehot --lr .0015'.split()
NEW={}
def add(n,kind,opts=BASE,batch=8):
    NEW['r4_'+n]=('exp_r4.py',opts+['--arch_r4',kind],batch,[])
add('fno32','fno');add('graph32','graph');add('hybrid32','hybrid');
add('fno48','fno',variant(BASE,width=48)+['--modes_r4','10']);add('graph48','graph',variant(BASE,width=48)+['--depth_r4','6']);
add('fno_hours','fno',BASE+['--hour_heads_r4']);add('graph_hours','graph',BASE+['--hour_heads_r4']);
add('hybrid_recur','hybrid',BASE+['--convlstm','--hour_heads_r4']);
add('fno_s5','fno',variant(BASE,seed=5));add('graph_s5','graph',variant(BASE,seed=5));
add('hybrid48','hybrid',variant(BASE,width=48)+['--hour_heads_r4']);add('fno_bias30','fno',variant(BASE,bias_days=30));
r.CFG.update(NEW);r.NEW=list(NEW)
if __name__=='__main__':r.main()
