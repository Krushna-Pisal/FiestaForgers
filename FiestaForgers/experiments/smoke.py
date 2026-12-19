import sys, time; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
import numpy as np
from medfed.data import *
from medfed.model import MLP
from medfed.fl import *
from medfed.privacy import *
from medfed.analytics import *
from medfed.attacks import *
hs=make_network(4,0); m=MLP(); raw,Xc,yc=make_common_test(0)
print([ (h.name,h.n,round(h.prevalence,2)) for h in hs])
cc=ClientConfig()
t=time.time()
loc=[train_local_only(h,m,20,cc) for h in hs]
for h,th in zip(hs,loc): print('local',h.name, round(metrics_at(m.predict_proba(th,Xc),yc)['auc'],3), round(metrics_at(m.predict_proba(th,Xc),yc)['f1'],3))
r=run_federation(hs,m,20,cc,eval_set=(Xc,yc)); print('fedavg',r['history'][-1]['f1'],r['history'][-1]['auc'],round(time.time()-t,1),'s')
r2=run_federation(hs,m,20,cc,aggregator='fedprox',eval_set=(Xc,yc)); print('fedprox',r2['history'][-1]['auc'])
led=PrivacyLedger()
r3=run_federation(hs,m,20,cc,dp=DPConfig(1.1,1.0),ledger=led,eval_set=(Xc,yc)); print('dp',r3['history'][-1]['auc'],[round(led.epsilon(h.hid),2) for h in hs])
r4=run_federation(hs,m,10,cc,secure=True,eval_set=(Xc,yc)); r5=run_federation(hs,m,10,cc,eval_set=(Xc,yc))
print('secure vs plain max diff',np.abs(r4['theta']-r5['theta']).max())
for agg in ['fedavg','median','trimmed_mean','clip_fedavg','trust']:
    a=AttackSpec('poison',(3,),5.0)
    rr=run_federation(hs,m,20,cc,aggregator=agg,attack=a,eval_set=(Xc,yc)); print('poison',agg,round(rr['history'][-1]['auc'],3))
tr=rr['trust']; print({k:(round(v['score'],2),v['action']) for k,v in tr.history[-1].items()})
