"""Exploratory paired-loss ablation with the same splits, model, preprocessing and optimizer."""
from study import SEEDS,CACHE,fit,split,predict,binned,metrics,load_checkpoint
from summarize import values,combine,report,write,read
import numpy as np

def evaluate(label,from_checkpoints=False):
    import torch
    from safetensors.torch import save_file
    with np.load(CACHE/f'{label}.npz') as d:
        fp=d['fp']
        x=torch.from_numpy(binned(d,'t'))
        y=torch.from_numpy(fp.astype('f'))
        q=torch.from_numpy(binned(d,'q'))
        donors=d['donors']
    by_seed=[]
    for seed in SEEDS:
        outcomes=[]
        bases=[]
        masks=split(len(donors),seed)[:2]
        for j,mask in enumerate(masks):
            name=f'pair_{label}_{seed}_{j}'
            if from_checkpoints:
                model=load_checkpoint(name)
            else:
                model=fit(x,y,mask,seed,pairwise=True)
                save_file(model.state_dict(),str(CACHE/f'{name}.safetensors'))
            outcomes.append(metrics(predict(model,q),fp,donors))
            bases.append(read(CACHE/f'{label}_{seed}_{j}.npz'))
            print(label,seed,j,flush=True)
        which=~masks[0][::2]
        record=values(combine(*outcomes,which))
        base=values(combine(*bases,which))
        for k in ('raw','corrected','order','change'):
            record['contrast_'+k]=record[k]-base[k]
        by_seed.append(record)
    means={k:np.mean([row[k] for row in by_seed],axis=0) for k in by_seed[0]}
    out=[]
    report(out,label,'pairwise',means)
    write(label+'_pairwise',out)

if __name__=='__main__':
    import argparse, torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-checkpoints',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    for s in 'AB':evaluate(s,args.from_checkpoints)
