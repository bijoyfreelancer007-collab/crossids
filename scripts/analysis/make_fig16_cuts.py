import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; U=sys.argv[1] if len(sys.argv)>1 else "results/followup/"
conds=[("source","Source only","#9e9e9e"),("target_c","Early labels only","#c49a6c"),("fewshot_c","Source + early labels","#2b6cb0"),
       ("fewshot_cm","Source + class-matched labels","#7fb3e6"),("fewshot_rand","Source + random labels","#2f855a")]
fig,axes=plt.subplots(1,2,figsize=(11,3.9),sharey=True)
rng=np.random.default_rng(0)
for ax,(d,title,ndays) in zip(axes,[("followup_cse2018_to_cic2017","CSE-CIC-IDS2018 → CIC-IDS2017",5),("followup_cic2017_to_cse2018","CIC-IDS2017 → CSE-CIC-IDS2018",10)]):
    o=pd.read_csv(U+d+"/overall_by_seed.csv")
    cuts=sorted({int(e.split("_c")[1]) for e in o.eval_days if e.startswith("late")})
    w=0.16
    for i,(c,lab,col) in enumerate(conds):
        m=[];lo=[];hi=[]
        for k in cuts:
            name=c+str(k) if c.endswith(("_c","_cm")) else c
            v=o[(o.eval_days==f"late_c{k}")&(o.condition==name)]["mcc"].to_numpy()
            bs=rng.choice(v,size=(2000,len(v))).mean(1); m.append(v.mean()); lo.append(v.mean()-np.percentile(bs,2.5)); hi.append(np.percentile(bs,97.5)-v.mean())
        x=np.arange(len(cuts))+(i-2)*w
        ax.bar(x,m,w,color=col,label=lab,yerr=[lo,hi],capsize=2,error_kw={"lw":0.8})
    ax.set_xticks(range(len(cuts))); ax.set_xticklabels([f"labels: first {k} of {ndays} days" for k in cuts],fontsize=8)
    ax.set_title(title,fontsize=10); ax.axhline(0,color="k",lw=0.5); ax.grid(axis="y",alpha=0.3)
axes[0].set_ylabel("MCC on the later days"); axes[0].set_ylim(-0.05,1.05)
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,fontsize=8,loc="lower center",ncol=5,frameon=False)
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig("fig16_temporal_cuts.png",dpi=200)
