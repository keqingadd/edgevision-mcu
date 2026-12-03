import sys, json, numpy as np, torch
sys.path.insert(0,'.')
from pathlib import Path
from sklearn.metrics import roc_auc_score
from model.nets import TinyNet
from model.train_tiny_cnn import collect, GoodDefect
from model.reference import forward as ref_forward
torch.set_num_threads(8)
DATA=Path('D:/求职资料/default-workspace/mvtec-defect-detection/data/mvtec')
out={}
for cat in ['bottle','hazelnut','screw','carpet','metal_nut','transistor']:
    tr,ev,_=collect(DATA,[cat])
    q=dict(np.load(f'model/artifacts/quant_{cat}.npz'))
    m=TinyNet(); m.load_state_dict(torch.load(f'model/artifacts/cls_{cat}.pt')); m.eval()
    ds=GoodDefect(ev); f_scores=[]; q_scores=[]; ys=[]
    with torch.no_grad():
        for i,(p,y) in enumerate(ev):
            x,_=ds[i]
            logits=m(x[None])[0]
            f_scores.append(float(logits[1]-logits[0]))
            img8=np.clip(np.round(x[0].numpy()*127.0),-128,127).astype(np.int8)
            _,ql=ref_forward(q,img8)
            q_scores.append(int(ql[1]-ql[0]))
            ys.append(y)
    fa=round(float(roc_auc_score(ys,f_scores)),4); qa=round(float(roc_auc_score(ys,q_scores)),4)
    out[cat]={'float_auroc':fa,'int8_auroc':qa,'n_eval':len(ys),'n_defect':int(sum(ys))}
    print(cat,fa,qa,len(ys),flush=True)
Path('reports/float_vs_quant.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('MEAN',round(np.mean([v['float_auroc'] for v in out.values()]),4),round(np.mean([v['int8_auroc'] for v in out.values()]),4))
