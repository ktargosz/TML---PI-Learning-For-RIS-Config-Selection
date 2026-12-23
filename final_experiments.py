from pathlib import Path
import argparse, csv, random, copy
from datetime import datetime
import numpy as np

SEEDS = [42,123,456,789,2026]
HERE = Path(__file__).resolve().parent
FOLDERS = {'8x8':'20261216_014945_707054_UTC','4x16':'20261216_014939_145504_UTC'}
LABEL = {'8x8':r'$8\times8$','4x16':r'$4\times16$'}
METHODS = ['Hard','Soft','LS']

def load_data(path,panel):
    with np.load(path,allow_pickle=False) as f:
        d={k:f[k] for k in ['codebook_powers','spatial_groups','source_ids','positions']+
           [prefix+split for prefix in ('X_','idx_','y_') for split in ('train','val','test')]}
    d['spatial_groups']=d['spatial_groups'].reshape(1000)
    d['source_ids']=d['source_ids'].reshape(1000)
    assert len(np.unique(d['source_ids']))==1000
    p=d['codebook_powers'].astype(float)
    assert p.shape==(1000,64) and np.isfinite(p).all() and (p>=0).all() and (p.max(1)>0).all()
    hist=np.bincount(p.argmax(1),minlength=64)
    assert (np.count_nonzero(hist),hist.argmax(),hist.max())=={'8x8':(14,57,732),'4x16':(12,49,552)}[panel], 'Check dataset and array ordering'
    groups=set()
    for split,n in zip(['train','val','test'],[694,118,188]):
        idx=d['idx_'+split]
        assert idx.shape==(n,) and idx.min()>=0 and idx.max()<1000
        assert np.isfinite(d["X_"+split]).all()
        assert len(np.unique(idx))==n and d['X_'+split].shape==(n,128)
        assert np.array_equal(d['y_'+split],p[idx].argmax(1))
        blocks=set(d['spatial_groups'][idx].reshape(-1))
        assert not groups.intersection(blocks)
        groups.update(blocks)
    d['r']=p/p.max(1,keepdims=True)
    return d

def train_or_load(d,method,seed,path,out,panel):
    import torch
    from src.models import RISMLP
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    def loader(k):
        return DataLoader(TensorDataset(torch.tensor(d['X_'+k],dtype=torch.float32),
            torch.tensor(d['y_'+k],dtype=torch.long),
            torch.tensor(d['r'][d['idx_'+k]],dtype=torch.float32)),batch_size=32,shuffle=k=='train')
    train,val,test=map(loader,['train','val','test'])
    model=RISMLP().cpu()
    if path is not None:
        state=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(state)
    else:
        assert method=="LS"
        history=[]
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        best=-1
        for epoch in range(200):
            model.train()
            for x,y,r in train:
                opt.zero_grad()
                logits=model(x)
                loss=F.cross_entropy(logits,y,label_smoothing=0.1)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                # Match the extra shuffled evaluation pass in src.train.
                for x,_,_ in train: model(x)
                score=sum(r.gather(1,model(x).argmax(1,keepdim=True)).sum().item() for x,y,r in val)
                history.append([epoch+1,score/len(val.dataset)])
                if score>best:
                    chosen=epoch+1
                    best=score
                    state=copy.deepcopy(model.state_dict())
        model.load_state_dict(state)
        stem=out/f'{panel}_LS_seed{seed}'
        torch.save(state,stem.with_suffix('.pt'))
        save(stem.with_suffix('.csv'),'epoch validation_power',history)
        print(f'{panel} LS seed {seed}: epoch {chosen}, validation power {best/len(val.dataset):.2%}',flush=True)
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x).argmax(1) for x,y,r in test]).numpy()

def scores(pred,y,r):
    return np.stack([(pred==y)*100.,100*r[np.arange(len(y)),pred]],axis=-1)

def ci(diff,blocks):
    # diff has shape (seed, location, metric). Keep models and seeds paired.
    x=diff.mean(0)
    _,idx=np.unique(blocks.reshape(-1),return_inverse=True)
    n=np.bincount(idx)
    sums=np.zeros((len(n),x.shape[1]))
    np.add.at(sums,idx,x)
    rng=np.random.default_rng(2026)
    b=rng.integers(len(n),size=(10000,len(n)))
    samples=sums[b].sum(1)/n[b].sum(1)[:,None]
    return np.percentile(samples,[2.5,97.5],axis=0).T

def table(caption,head,rows):
    return (r'\begin{table}[tb]\centering\caption{'+caption+r'}\footnotesize\setlength{\tabcolsep}{2.6pt}'+
            r'\begin{tabular}{@{}ll'+'r'*(len(head)-2)+r'@{}}\toprule'+'\n'+
            ' & '.join(head)+r'\\\midrule'+'\n'+
            ''.join(' & '.join(row)+r'\\'+'\n' for row in rows)+
            r'\bottomrule\end{tabular}\end{table}'+'\n')


def save(path,header,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

def verify(v,row):
    wrong=v[:,0]==0
    if wrong.sum()!=int(row['incorrect_count']):
        raise ValueError('Error count mismatch: '+str(row))
    actual=[v[:,0].mean(),v[:,1].mean(),100-v[:,1].mean(),v[wrong,1].mean()]
    expected=[100*float(row[k]) for k in ('test_accuracy','test_power','test_regret','incorrect_power')]
    np.testing.assert_allclose(actual,expected,atol=.0002,rtol=0,err_msg=str(row))

def analyze(data,results,out):
    summary=[]; paired=[]; intervals=[]; gaps=[]; runs=[]; controls=[]; contrasts=[]
    for g,d in data.items():
        t=d['idx_test']; y=d['y_test']; r=d['r'][t]; blocks=d['spatial_groups'][t]
        tag=LABEL[g]
        majority=int(np.bincount(d['y_train'],minlength=64).argmax())
        fixed=scores(np.full(len(y),majority),y,r).mean(0)
        for name,acc,power in [('Random',100/64,100*r.mean()),('Majority',*fixed)]:
            summary.append([g,name,acc,'',power,'','','',majority if name=='Majority' else ''])
            controls.append([tag,name,f'{acc:.2f}',f'{power:.2f}'])
        gap=100*(1-np.partition(r,-2,axis=1)[:,-2])
        gaps.append([g,len(y),len(np.unique(blocks)),gap.mean(),*np.percentile(gap,[25,50,75]),100*(gap<=5).mean()])
        for m,v in results[g].items():
            means=v.mean(1)
            a,p=means.mean(0)
            sa,sp=means.std(0,ddof=1)
            bad=v[:,:,0]==0
            summary.append([g,m,a,sa,p,sp,int(bad.sum()),100-v[:,:,1][bad].mean() if bad.any() else '',''])
            controls.append([tag,m,*[r'$%.2f\pm%.2f$'%(val,sd) for val,sd in [(a,sa),(p,sp)]]])
            for j,seed in enumerate(SEEDS):
                err=bad[j]
                runs.append([g,m,seed,*means[j],int(err.sum()),100-v[j,err,1].mean() if err.any() else ''])
        for base in ('Hard','LS'):
            if base not in results[g]:
                continue
            soft=results[g]['Soft']; other=results[g][base]
            diff=soft-other
            delta=diff.mean(1)
            for j,seed in enumerate(SEEDS):
                paired.append([g,seed,'Soft-'+base,*soft[j].mean(0),*other[j].mean(0),*delta[j]])
            for k,(lo,hi) in enumerate(ci(diff,blocks)):
                avg=delta[:,k].mean()
                metric=['Accuracy','Power'][k]
                intervals.append([g,'Soft-'+base,metric,avg,lo,hi,int((delta[:,k]>1e-9).sum()),int((abs(delta[:,k])<=1e-9).sum())])
                if k==1:
                    contrasts.append([tag,'Soft $-$ '+base,'$%+.2f$'%avg,'$[%+.2f,%+.2f]$'%(lo,hi)])
                    print(f'{g} Soft - {base}: {avg:+.2f} pp power, 95% block interval [{lo:+.2f}, {hi:+.2f}]')
    save(out/'summary.csv','geometry method accuracy_pct accuracy_sd_pp power_pct power_sd_pp errors loss_on_errors_pct majority_index',summary)
    save(out/'per_seed.csv','geometry method seed accuracy_pct power_pct errors loss_on_errors_pct',runs)
    save(out/'paired.csv','geometry seed comparison soft_accuracy_pct soft_power_pct baseline_accuracy_pct baseline_power_pct accuracy_delta_pp power_delta_pp',paired)
    save(out/'intervals.csv','geometry comparison metric mean_pp low_pp high_pp wins ties',intervals)
    save(out/'power_gaps.csv','geometry locations blocks mean_pct q1_pct median_pct q3_pct share_at_most_5_pct',gaps)
    for g,m,a,_,p,*rest in summary:
        print(f'{g:5s} {m:10s} accuracy {a:6.2f}%  power {p:6.2f}%')
    if 'LS' in results['8x8']:
        tex=r"""\subsection{Held-Out Test Performance}
We evaluated all methods on the same 188 test locations. We computed the exact expectation for uniform random selection and chose the majority codeword using training labels alone. For uniform label smoothing (LS), we fixed $\epsilon=0.10$ and repeated the original training and validation procedure for each panel and seed. The ten additional runs bring the total to 30.

"""
        tex+=table(r'Test accuracy and normalized power (\%). Learned methods show the mean $\pm$ sample standard deviation over five seeds.\label{tab:test}', ['Panel','Method','Accuracy','Power'],controls)
        tex+=r"""
We averaged paired power differences over seeds at each location, then resampled occupied test blocks with replacement 10,000 times. Each draw retained all receivers in each sampled block. The 95\% percentile intervals describe spatial uncertainty conditional on the fitted models. Nearby blocks may remain correlated.

"""
        tex+=table(r'Paired differences in normalized test power in percentage points with 95\% spatial block bootstrap intervals.\label{tab:contrasts}', ['Panel','Contrast','Mean','Interval'],contrasts)
        (out/'test_section.tex').write_text(tex,encoding='utf-8')

def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable dataset checks.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--verify-only',action='store_true',help='Evaluate existing checkpoints only')
    args=parser.parse_args()
    root=args.root.resolve()
    import sys
    sys.path.insert(0,str(root))
    res=root/'results'
    with (res/'planar_test_results.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    ref={(r['geometry'],r['loss'],int(r['seed'])):r for r in rows}
    assert len(ref)==len(rows),'Duplicate CSV entries'
    data={g:load_data(root/'data'/'processed_deepmimo_pilot'/folder/'deepmimo_ris_pilot.npz',g)
          for g,folder in FOLDERS.items()}
    for key in ('source_ids','positions','idx_train','idx_val','idx_test','spatial_groups'):
        assert np.array_equal(data['8x8'][key],data['4x16'][key]),key
    paths={}
    for g in FOLDERS:
        for m,code,beta in [('Hard','ce','0.80'),('Soft','zecchin_l1','1.00')]:
            for seed in SEEDS:
                file=res/g/'models'/f'{code}_lambda0.90_temp0.050_beta{beta}_seed{seed}_controlled.pt'
                if not file.is_file():
                    raise FileNotFoundError(file)
                paths[g,m,seed]=(file,ref[g,code,seed])
    out=res/'final_experiments'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    print('Output:',out,flush=True)
    results={g:{} for g in data}
    records=[]
    # Process both original objectives for both panels before any new training.
    for m in METHODS:
        if m=='LS':
            print('All 20 checkpoints verified against the original CSV.',flush=True)
            if args.verify_only:
                break
            print('Training ten label-smoothing models on CPU.',flush=True)
        for g,d in data.items():
            t=d['idx_test']
            runs=[]
            for seed in SEEDS:
                path,row=paths.get((g,m,seed),(None,None))
                pred=train_or_load(d,m,seed,path,out,g)
                v=scores(pred,d['y_test'],d['r'][t])
                if m!='LS':
                    verify(v,row)
                runs.append(v)
                for j,i in enumerate(t):
                    records.append([g,seed,m,i,d['source_ids'][i],d['spatial_groups'][i],d['y_test'][j],pred[j],*v[j]])
            results[g][m]=np.stack(runs)
    save(out/'locations.csv','geometry seed method row receiver block target prediction accurate_pct power_pct',records)
    analyze(data,results,out)
    print('Finished:',out)

if __name__=='__main__':
    main()
