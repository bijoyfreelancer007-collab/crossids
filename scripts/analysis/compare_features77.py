import pandas as pd, numpy as np, sys
from scipy.stats import wilcoxon
U='/mnt/user-data/uploads/CrossIDS/results/'
rows=[]
for d in ['cic2017_to_cse2018','cse2018_to_cic2017']:
    a=pd.read_csv(U+f'robust77/robust77_{d}/overall_by_seed.csv'); b=pd.read_csv(U+f'robust82_summ/robust_{d}/overall_by_seed.csv')
    if d==sys.argv[1] if len(sys.argv)>1 else False: print(b.condition.unique())
    for cond in ['source','fewshot_1000','source_thr_1000']:
      for ev in ['all']:
        for m in ['random_forest','xgboost','lightgbm','pooled']:
            A=a[(a.condition==cond)&(a.eval_days==ev)]; B=b[(b.condition==cond)&(b.eval_days==ev)]
            if m!='pooled': A=A[A.model==m]; B=B[B.model==m]
            j=A.merge(B,on=['model','seed'],suffixes=('77','82'))
            for met in ['mcc','roc_auc']:
                dd=(j[met+'77']-j[met+'82']).values
                rng=np.random.default_rng(0); bs=[rng.choice(dd,len(dd)).mean() for _ in range(5000)]
                p=wilcoxon(dd).pvalue if np.any(dd!=0) else 1
                rows.append(dict(dir=d,cond=cond,model=m,metric=met,n=len(dd),m77=j[met+'77'].mean(),m82=j[met+'82'].mean(),diff=dd.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),p=p,better77=(dd>0).sum()))
r=pd.DataFrame(rows); pd.set_option('display.width',250); print(r.round(4).to_string())
r.round(5).to_csv('table_features77_vs_82.csv',index=False)
