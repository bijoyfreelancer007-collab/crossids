import pandas as pd, numpy as np, json, sys
from scipy.stats import wilcoxon
import sys; U=sys.argv[1] if len(sys.argv)>1 else "results/followup/"
rng=np.random.default_rng(0)
def ci(v):
    bs=rng.choice(v,size=(2000,len(v))).mean(1); return np.percentile(bs,[2.5,97.5])
rows=[];tests=[]
for d,lab in [("followup_cse2018_to_cic2017","2018->2017"),("followup_cic2017_to_cse2018","2017->2018")]:
    o=pd.read_csv(U+d+"/overall_by_seed.csv")
    cuts=sorted({int(e.split("_c")[1]) for e in o.eval_days if e.startswith("late")})
    for k in cuts:
        ev=f"late_c{k}"; g=o[o.eval_days==ev]
        def M(c,m="mcc"): return g[g.condition==c].set_index(["model","seed"])[m]
        r={"dir":lab,"cut":k}
        for c,n in [("source","src"),(f"fewshot_c{k}","early"),(f"fewshot_cm{k}","cm"),("fewshot_rand","rand"),(f"target_c{k}","tonly"),(f"source_thr_c{k}","thr"),("selftrain","st")]:
            r[n]=M(c).mean(); r[n+"_lgbm"]=M(c).xs("lightgbm").mean()
        rows.append(r)
        for a,b,name in [(f"fewshot_c{k}",f"fewshot_cm{k}","time"),(f"fewshot_cm{k}","fewshot_rand","coverage"),(f"fewshot_c{k}","fewshot_rand","early-rand"),(f"fewshot_c{k}",f"target_c{k}","src-on-top"),(f"fewshot_c{k}","source","early-none"),("selftrain","source","st")]:
            v=(M(a)-M(b)).dropna().to_numpy(); lo,hi=ci(v)
            tests.append({"dir":lab,"cut":k,"test":name,"d":v.mean(),"lo":lo,"hi":hi,"p":wilcoxon(v).pvalue,"better":int((v>0).sum()),"n":len(v)})
    g=o[o.eval_days=="all"]
    for c in ["source","selftrain"]:
        x=g[(g.condition==c)&(g.model=="lightgbm")]["mcc"].to_numpy(); print(lab,c,"LGBM all",x.mean().round(3),ci(x).round(3), "AUC",g[(g.condition==c)].groupby("model").roc_auc.mean().round(3).to_dict())
    v=(g[g.condition=="selftrain"].set_index(["model","seed"]).mcc-g[g.condition=="source"].set_index(["model","seed"]).mcc).to_numpy()
    print(lab,"selftrain-source all pooled",v.mean().round(4),ci(v).round(3),wilcoxon(v).pvalue, (v>0).sum())
    print(json.load(open(U+d.replace('overall','')+"/../"+d+"/days.json")) if False else "")
R=pd.DataFrame(rows); T=pd.DataFrame(tests)
fam=T[T.test.isin(["time","coverage"])].copy()
# Holm over the 12 time/coverage tests
o=np.argsort(fam.p.values); m=len(o); adj=np.empty(m); run=0
for i,j in enumerate(o):
    run=max(run,(m-i)*fam.p.values[j]); adj[j]=min(1,run)
fam["p_holm"]=adj
pd.set_option("display.width",250)
print(R.round(3).to_string(index=False)); print(T.round(4).to_string(index=False)); print(fam.round(4).to_string(index=False))
R.to_csv("cuts_summary.csv",index=False); T.to_csv("cuts_tests.csv",index=False); fam.to_csv("cuts_holm.csv",index=False)
