"""R5: graph dynamique, especialistas suaves por hora; nombres nuevos."""
import ronda4 as previous
from ronda2 import variant
r=previous.r
BASE=previous.BASE
NEW={}
def add(n,opts,batch=8):NEW['r5_'+n]=('exp_r5.py',opts,batch,[])
def graph(n,opts=BASE,arch='dynamic',batch=8):add(n,opts+['--arch_r4',arch],batch)
graph('dyn32');graph('dyn48',variant(BASE,width=48)+['--depth_r4','6']);graph('dyn48_s7',variant(BASE,width=48,seed=7)+['--depth_r4','6']);graph('dyn_hours',variant(BASE,width=48)+['--depth_r4','6','--hour_heads_r4']);graph('dyn_recur',BASE+['--convlstm','--hour_heads_r4']);graph('dyn_hybrid',BASE+['--hour_heads_r4'],arch='dynhybrid');graph('dyn_wind',variant(BASE,width=48,vw=[.8,.8,1.15,1.25])+['--depth_r4','6']);graph('dyn_late',variant(BASE,width=48)+['--depth_r4','6','--focus_r5','late','--focus_weight','3'])
W=r.CFG['r3_wind_bias14'][1]; I=r.CFG['r3_wind_init'][1]; C=r.CFG['r2_conv14'][1]
for n,opts,focus,weight in [('ref_zero',I,'zero',8),('ref_early',W,'early',3),('ref_late',W,'late',3),('ref_eval',W,'eval',3),('conv_late',C,'late',3),('ref_zero_s7',variant(I,seed=7),'zero',8)]:add(n,opts+['--focus_r5',focus,'--focus_weight',str(weight)],8)
r.CFG.update(NEW);r.NEW=list(NEW)
if __name__=='__main__':r.main()
