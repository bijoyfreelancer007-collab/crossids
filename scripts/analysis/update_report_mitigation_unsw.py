"""Insert mitigation + CIC-UNSW-NB15 sections into crossids-report.html."""
import json, sys
from pathlib import Path
import pandas as pd

D, OUT, SRC, DST = map(Path, sys.argv[1:5])
html = SRC.read_text(encoding="utf-8")
assert "8. Files" not in html, "already updated"

VARIANTS = ["all", "no_cwr_ece", "no_stack", "no_timing", "ks_select", "quantile", "combined", "fewshot_1000", "fewshot_10000"]
DIRS = [("mitigate_cic2017_to_cse2018", "2017 → 2018"), ("mitigate_cse2018_to_cic2017", "2018 → 2017")]


def summ(p):
    df = pd.read_csv(p, header=[0, 1], index_col=[0, 1]); df.columns = [f"{a}_{b}" for a, b in df.columns]; return df


d2 = {"mit": {}, "mitpl": {}, "mat": [], "uov": [], "upc": []}
for d, lab in DIRS:
    s = summ(D / "m" / d / "overall_summary.csv"); g = pd.read_csv(D / "m" / d / "gain_vs_all.csv").set_index(["variant", "model"])
    d2["mit"][lab] = [{"v": v, "m": m, "mcc": round(s.loc[(v, m), "mcc_mean"], 4), "sd": round(s.loc[(v, m), "mcc_std"], 4),
                       "rec": round(s.loc[(v, m), "recall_mean"], 4), "prec": round(s.loc[(v, m), "precision_mean"], 4),
                       "fpr": round(s.loc[(v, m), "fpr_mean"], 5), "gain": round(g.loc[(v, m), "mean"], 4),
                       "gmin": round(g.loc[(v, m), "min"], 4), "gmax": round(g.loc[(v, m), "max"], 4)}
                      for v in VARIANTS for m in ["lightgbm", "random_forest", "xgboost"]]
    t = pd.read_csv(OUT / "tables" / f"table_{d}_per_label_lgbm.csv")
    d2["mitpl"][lab] = [{"Label": r.Label, "flows": int(r.flows), **{v: r[v] for v in VARIANTS}} for r in t.itertuples(index=False) for _ in [0]] if False else \
        [dict(Label=r["Label"], flows=int(r["flows"]), **{v: float(r[v]) for v in VARIANTS}) for _, r in t.iterrows()]
d2["mat"] = pd.read_csv(OUT / "tables" / "table_three_dataset_mcc.csv").to_dict("records")
d2["uov"] = pd.read_csv(OUT / "tables" / "table_unsw_overall.csv").to_dict("records")
d2["upc"] = pd.read_csv(OUT / "tables" / "table_unsw_per_class.csv").to_dict("records")

CSS = """
.mx{border-collapse:separate;border-spacing:3px;width:auto;margin:0 auto}
.mx td,.mx th{border:0;text-align:center;padding:8px 10px;border-radius:5px;min-width:92px}
.mx th{font-size:12px}
.mx td.rl{text-align:right;color:var(--muted);font-size:12.5px;background:none}
:root{--n1:#f9e0dc;--n2:#efb3a9}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--n1:#3a2220;--n2:#5e2b25}}
:root[data-theme="dark"]{--n1:#3a2220;--n2:#5e2b25}
</style>"""
html = html.replace("</style>", CSS, 1)

html = html.replace('3 seeds per configuration.</p>',
    '3 seeds per configuration. Updated 28 Nov 2026 with a shift-mitigation experiment (Section 6) and a third dataset, CIC-UNSW-NB15 (Section 7).</p>', 1)

BN_ADD = """<li><b>মিটিগেশন পরীক্ষা (৫৪ রান):</b> লেবেল ছাড়া কোনো কৌশল ঘাটতি পূরণ করতে পারেনি। CWR/ECE ফিচার বাদ দিলে ২০১৮ → ২০১৭ দিকে MCC ০.৬৯ থেকে ০.৭৯ হয় এবং DDoS শনাক্তকরণ ০% থেকে ৯৮%-এ ওঠে, যা প্রমাণ করে এই দুটি ফিচার ডেটাসেটের কৃত্রিম চিহ্ন। Quantile normalisation উল্টো ক্ষতি করে (MCC প্রায় ০)। কিন্তু টার্গেট ডেটাসেটের মাত্র ১,০০০টি লেবেলযুক্ত ফ্লো যোগ করলেই MCC ০.৯৫–০.৯৯ হয়।</li>
<li><b>তৃতীয় ডেটাসেট CIC-UNSW-NB15:</b> নিজের মধ্যে MCC ০.৮৮–০.৮৯ (CIC ডেটাসেটের চেয়ে কঠিন)। CIC-IDS2017 থেকে UNSW-তে MCC ০.১৪–০.২৪, CSE-CIC-IDS2018 থেকে প্রায় ০। UNSW-তে ট্রেইন করে CIC-তে টেস্ট করলে MCC ঋণাত্মক এবং ভুল সতর্কতা ১১–৩২%। Analysis ক্লাস কোনো ক্রস মডেলই ধরতে পারেনি।</li>
</ul>
</section>"""
html = html.replace("</ul>\n</section>", BN_ADD, 1)

html = html.replace("""<div><b>≥ 0.998</b><span>Domain-classifier AUC separating 2017 from 2018 flows of the same label</span></div>
</div>""", """<div><b>≥ 0.998</b><span>Domain-classifier AUC separating 2017 from 2018 flows of the same label</span></div>
<div><b>0.95–0.99</b><span>MCC after adding 1,000 labelled target flows; no label-free fix gets close</span></div>
<div><b>≤ 0.24</b><span>Best cross-dataset MCC into CIC-UNSW-NB15 (third dataset)</span></div>
</div>""", 1)

html = html.replace("a robustness run without these two features is a natural follow-up.</p>",
    "a robustness run without these two features is a natural follow-up. Section 6 runs it: dropping them lifts 2018 → 2017 DDoS detection from 0% to 98% (LightGBM).</p>", 1)

NEW = """<h2>6. Can the shift be mitigated?</h2>
<p>We tested seven label-free mitigations and two supervised references in both directions (9 variants × 3 models × 3 seeds = 81 model fits per direction, 54 runs). The target dataset is split by a hash of the connection key into a 5% <em>adaptation pool</em> and a disjoint test set; every variant is scored on exactly the same test flows (for 2017 → 2018, a fixed 20% hash sample of the 2018 test connections). The baseline here reproduces Section 2 (LightGBM MCC 0.248 vs. 0.248 and 0.693 vs. 0.693).</p>
<ul>
<li><b>Feature removal</b> (uses no target data): drop CWR/ECE flag counts; additionally drop the TCP-stack features <code>FWD/Bwd Init Win Bytes</code> and <code>Fwd Seg Size Min</code> ("−Stack"); or drop all 30 timing/rate features ("−Timing").</li>
<li><b>Transductive</b> (uses unlabelled target flows from the pool, marked *): KS feature selection (drop features with KS &gt; 0.3 between source and unlabelled target), per-dataset quantile normalisation, and both combined with −Stack.</li>
<li><b>Few-shot</b> (marked †): add 1,000 or 10,000 randomly drawn <em>labelled</em> pool flows to the source training set. This is a supervised reference point, not a domain-adaptation method.</li>
</ul>
<figure><div class="tabs" id="tabs8" role="group" aria-label="Choose direction"></div><div class="legend" id="lg8"></div><div class="sc"><svg id="f8" role="img" aria-label="Grouped bar chart of MCC by mitigation variant and model"></svg></div>
<figcaption><b>Figure 7.</b> MCC per mitigation variant (mean ± s.d., 3 seeds). Dashed line: LightGBM baseline. * uses unlabelled target flows; † uses labelled target flows (shaded).</figcaption></figure>
<div class="sc"><table id="t8"></table></div>
<p class="meta">Table 4. Change in MCC versus the all-features baseline (mean over 3 seeds, paired by seed; range in brackets).</p>
<p><b>No label-free method closes the gap.</b> The best label-free gains are modest and model-dependent: −Stack adds +0.07 to +0.19 MCC for 2017 → 2018 (best: LightGBM 0.326, XGBoost 0.307), and −CWR/ECE adds +0.05 to +0.10 for 2018 → 2017 (best: LightGBM 0.792). The same removal can hurt in the other direction (−Stack: −0.14 for LightGBM 2018 → 2017). KS selection at threshold 0.3 removed only one feature (<code>Flow IAT Min</code>) and changed little.</p>
<p><b>Marginal alignment backfires.</b> Quantile normalisation drives MCC to about 0 in both directions (−0.13 to −0.70). It aligns each feature's <em>overall</em> distribution, but the attack share differs between the two pools (about 5% of 2018 test flows vs. 24% of 2017), so the mapping moves benign flows onto attack regions: FPR rises to 3.6–7.3% for 2017 → 2018 while recall stays near zero.</p>
<p><b>A few labels fix almost everything.</b> Adding 1,000 random labelled target flows (in expectation about 50 attack flows for 2018 and 240 for 2017) raises MCC to 0.945–0.986 (2017 → 2018) and 0.978–0.986 (2018 → 2017); 10,000 flows give 0.989–0.997. DoS Hulk and DDoS-HOIC, which no label-free variant detects at all, go to 98–100%.</p>
<figure><div class="tabs" id="tabs9" role="group" aria-label="Choose direction"></div><div class="sc"><svg id="f9" role="img" aria-label="Heatmap of per-label detection rate by mitigation variant"></svg></div>
<figcaption id="cap9"></figcaption></figure>
<p class="note">Removing CWR/ECE moves 2018 → 2017 DDoS detection from 0% to 98% and Botnet from 22% to 80% (LightGBM). In CSE-CIC-IDS2018 these flags are always 1 for DDoS-LOIC-HTTP and Botnet Ares flows and always 0 in CIC-IDS2017, so the 2018 model had learned "CWR = 1 ⇒ attack". This is direct evidence that part of the cross-dataset loss comes from testbed artefacts rather than attack behaviour.</p>

<h2>7. A third dataset: CIC-UNSW-NB15</h2>
<p>CIC-UNSW-NB15 is the UNSW-NB15 testbed traffic re-extracted with CICFlowMeter by UNB CIC (3,544,241 flows, of which 93,583 attacks in nine families; captured 22 Jan and 17–18 Feb 2015). Its feature set lacks five of our 82 columns (Fwd/Bwd RST Flags, ICMP Code/Type, Total TCP Flow Time), so all runs in this section use the 77 shared features. Only two families have rough counterparts in the CIC datasets (DoS and Reconnaissance/port scans); Exploits, Fuzzers, Generic, Shellcode, Backdoor, Analysis and Worms do not.</p>
<figure><div class="sc"><table class="mx" id="t10"></table></div>
<figcaption><b>Figure 8.</b> MCC (mean ± s.d., 3 seeds) for every train/test pair across the three datasets. Diagonal = within-dataset. Cells involving CIC-UNSW-NB15 use the 77 shared features; the 2017/2018 cells come from Section 2 (82 features). Red = worse than chance.</figcaption></figure>
<div class="sc"><table id="t11"></table></div>
<p class="meta">Table 5. Overall metrics for the CIC-UNSW-NB15 runs. FPR in percent.</p>
<p><b>Within CIC-UNSW-NB15 is harder than the CIC datasets.</b> MCC is 0.88–0.89 with a 2.1–2.2% false-positive rate, against ≥ 0.999 and ≤ 0.03% within CIC-IDS2017 and CSE-CIC-IDS2018. Per-class recall is 0.91–0.99 except Analysis (0.58).</p>
<p><b>Transfer into UNSW fails.</b> Models trained on CIC-IDS2017 reach MCC 0.14–0.24 (recall 6–12%); models trained on CSE-CIC-IDS2018 detect essentially nothing (recall ≤ 0.01%, MCC ≈ 0). <b>Transfer out of UNSW is worse than chance</b>: on CIC-IDS2017 the UNSW-trained models flag 25–32% of benign flows while finding 6–13% of attacks (MCC −0.14 to −0.25), and on CSE-CIC-IDS2018 they flag 11–12% of benign flows and almost no attacks. The pattern matches Sections 2 and 5: the 2017 → 2018 asymmetry repeats, and the dataset whose benign traffic looks most different from the others yields the largest false-alarm storm.</p>
<figure><div class="sc"><svg id="f11" role="img" aria-label="Heatmap of per-class detection on CIC-UNSW-NB15"></svg></div>
<figcaption><b>Figure 9.</b> Share of CIC-UNSW-NB15 flows flagged as attack (%, mean of 3 seeds), within-dataset (LightGBM) and by models trained on each CIC dataset. For BENIGN this is the false-positive rate.</figcaption></figure>
<p>Even the two families with a counterpart transfer poorly: DoS is detected at 5–6% and Reconnaissance at 1–29% (best: Random Forest from 2017). Analysis is never detected by any cross-dataset model, and Backdoor only by 2017-trained LightGBM (2.7%). From 2018, every class is below 0.1%.</p>

"""
html = html.replace("<h2>6. Threats to validity</h2>", NEW + "<h2>8. Threats to validity</h2>", 1)
html = html.replace("<h2>7. Files</h2>", "<h2>9. Files</h2>", 1)

THREATS_ADD = """<li><b>Transductive mitigations.</b> KS selection and quantile normalisation see unlabelled target flows (from a pool disjoint from the test set). They are therefore an optimistic test of label-free adaptation; they still failed.</li>
<li><b>Few-shot sampling.</b> Few-shot flows are drawn uniformly from the target pool, so their class mix follows the target's. A stratified or target-only training baseline was not run; the gain is attributed to target labels in general, not to a specific adaptation method.</li>
<li><b>Feature set for CIC-UNSW-NB15.</b> UNSW runs use 77 shared features and an older CICFlowMeter release than the "improved" CIC datasets, so part of that gap may come from the extractor; this is itself a realistic deployment condition.</li>
</ul>

<h2>9. Files</h2>"""
html = html.replace("</ul>\n\n<h2>9. Files</h2>", THREATS_ADD, 1)
html = html.replace("An extra figure, <code>fig2_cross_recall_precision_fpr.png</code>, shows recall, precision and FPR for the two cross-dataset directions.</p>",
    "An extra figure, <code>fig2_cross_recall_precision_fpr.png</code>, shows recall, precision and FPR for the two cross-dataset directions. New in this update: Figure 7 = <code>fig8_mitigation_mcc.png</code>; mitigation per-label heat map = <code>fig9_mitigation_per_label.png</code>; Figure 8 = <code>fig10_three_dataset_mcc.png</code>; Figure 9 = <code>fig11_unsw_per_class.png</code>; tables <code>table_mitigation_overall.csv</code>, <code>table_three_dataset_mcc.csv</code>, <code>table_unsw_overall.csv</code>, <code>table_unsw_per_class.csv</code>. The paper draft is in <code>paper/</code>.</p>", 1)

JS = r"""
// ---------- Mitigation ----------
const D2=__D2__;
const VN={all:'Baseline',no_cwr_ece:'−CWR/ECE',no_stack:'−Stack',no_timing:'−Timing',ks_select:'KS select*',quantile:'Quantile*',combined:'Combined*',fewshot_1000:'+1k labels†',fewshot_10000:'+10k labels†'};
const VAR=Object.keys(VN);
(function(){
 const dirs=Object.keys(D2.mit),tabs=document.getElementById('tabs8');
 function show(di){[...tabs.children].forEach((b,k)=>b.setAttribute('aria-pressed',k===di));const R=D2.mit[dirs[di]];
  const W=820,H=320,L=48,B=34,T=16,svg=document.getElementById('f8');svg.innerHTML='';svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.style.minWidth='640px';svg.style.width='100%';
  const lo=-0.3,hi=1.05,y=v=>T+(H-T-B)*(hi-v)/(hi-lo);const gw=(W-L-8)/VAR.length,bw=gw/3.6;
  el('rect',{x:L+gw*7,y:T,width:gw*2,height:H-T-B,fill:'var(--tint)'},svg);
  for(let g=-1;g<=5;g++){const v=g*.2;el('line',{x1:L,x2:W-8,y1:y(v),y2:y(v),stroke:g===0?'var(--axis)':'var(--grid)'},svg);txt(svg,L-8,y(v)+4,v.toFixed(1),{'text-anchor':'end','font-size':11,class:'mut'})}
  txt(svg,12,T+(H-T-B)/2,'MCC',{transform:`rotate(-90 12 ${T+(H-T-B)/2})`,'font-size':11,class:'mut','text-anchor':'middle'});
  const base=R.find(r=>r.v==='all'&&r.m==='lightgbm').mcc;el('line',{x1:L,x2:W-8,y1:y(base),y2:y(base),stroke:'var(--s1)','stroke-dasharray':'4 3'},svg);
  VAR.forEach((v,gi)=>{const cx=L+gw*gi+gw/2;txt(svg,cx,H-B+18,VN[v],{'text-anchor':'middle','font-size':11,class:'mut'});
   MODELS.forEach(([m,mn,c],i)=>{const r=R.find(o=>o.v===v&&o.m===m);const x=cx+(i-1.5)*bw+2;const g=el('g',{},svg);
    const y0=y(0),y1=y(r.mcc);el('rect',{x,y:Math.min(y0,y1),width:bw-3,height:Math.max(1,Math.abs(y0-y1)),rx:2,fill:`var(${c})`},g);
    el('line',{x1:x+(bw-3)/2,x2:x+(bw-3)/2,y1:y(r.mcc-r.sd),y2:y(r.mcc+r.sd),stroke:'var(--fg)','stroke-width':1},g);
    el('rect',{x:x-1,y:T,width:bw,height:H-T-B,fill:'transparent'},g);
    hov(g,`<b>${mn}</b> · ${VN[v]}<br>MCC ${f(r.mcc,3)} ± ${f(r.sd,3)} (Δ ${r.gain>=0?'+':''}${f(r.gain,3)})<br>Recall ${f(r.rec,3)} · Precision ${f(r.prec,3)} · FPR ${f(r.fpr*100,2)}%`)})});
  let h='<tr><th class="l">Variant</th>'+MODELS.map(m=>`<th>${m[1]}</th>`).join('')+'</tr>';
  VAR.filter(v=>v!=='all').forEach(v=>{h+=`<tr><td>${VN[v]}</td>`+MODELS.map(([m])=>{const r=R.find(o=>o.v===v&&o.m===m);return `<td>${r.gain>=0?'+':''}${f(r.gain,3)} <span class="meta">[${f(r.gmin,2)}, ${f(r.gmax,2)}]</span></td>`}).join('')+'</tr>'});
  document.getElementById('t8').innerHTML=h;try{localStorage.setItem('cx-tab8',di)}catch(e){}}
 dirs.forEach((d,i)=>{const b=document.createElement('button');b.textContent='Train '+d.replace('→','→ test');b.onclick=()=>show(i);tabs.appendChild(b)});
 legend('lg8',MODELS.map(m=>[m[1],m[2]]));let i0=0;try{i0=+(localStorage.getItem('cx-tab8')||0)}catch(e){};show(i0===1?1:0);
})();
(function(){
 const dirs=Object.keys(D2.mitpl),tabs=document.getElementById('tabs9');
 function show(di){[...tabs.children].forEach((b,k)=>b.setAttribute('aria-pressed',k===di));
  const rows=D2.mitpl[dirs[di]].map(r=>Object.assign({},r,{label:`${r.Label} (n=${r.flows.toLocaleString('en')})`}));
  heat(document.getElementById('f9'),rows,VAR.map(v=>({label:VN[v].replace(' ','\n'),get:r=>r[v]*100})),{L:270,cw:62,T:44,minW:640});
  document.getElementById('cap9').innerHTML=`<b>Figure 7b.</b> Share of test flows flagged as attack per label and mitigation variant (%, LightGBM, mean of 3 seeds), train ${dirs[di]}. BENIGN = false-positive rate. Labels with ≥ 100 test flows.`}
 dirs.forEach((d,i)=>{const b=document.createElement('button');b.textContent='Train '+d.replace('→','→ test');b.onclick=()=>show(i);tabs.appendChild(b)});show(0);
})();
// ---------- Three-dataset matrix ----------
(function(){
 const DS=['CIC-IDS2017','CSE-CIC-IDS2018','CIC-UNSW-NB15'];
 let h='<tr><th></th><th></th><th colspan="3">Test dataset</th></tr><tr><th></th><th class="l">Train ↓</th>'+DS.map(d=>`<th>${d}</th>`).join('')+'</tr>';
 MODELS.forEach(([m,mn])=>{DS.forEach((tr,i)=>{h+=`<tr>${i===0?`<td class="rl" rowspan="3"><b>${mn}</b></td>`:''}<td class="rl">${tr}</td>`;
  DS.forEach(te=>{const r=D2.mat.find(o=>o.train===tr&&o.test===te&&o.model===mn);const v=r.mcc_mean;
   let bg,fg='var(--hl)';if(v<0){bg=v<-0.1?'var(--n2)':'var(--n1)'}else{[bg,fg]=hc(v*100)}
   h+=`<td style="background:${bg};color:${fg}">${tr===te?'<b>':''}${f(v,2)}${tr===te?'</b>':''}<br><span style="font-size:11px;opacity:.8">± ${f(r.mcc_std,2)}</span></td>`});h+='</tr>'})});
 document.getElementById('t10').innerHTML=h;
 const S=['Within CIC-UNSW-NB15 (70/30)','CIC-IDS2017 → CIC-UNSW-NB15','CSE-CIC-IDS2018 → CIC-UNSW-NB15','CIC-UNSW-NB15 → CIC-IDS2017','CIC-UNSW-NB15 → CSE-CIC-IDS2018'];
 let t='<tr><th class="l">Model</th><th>MCC</th><th>Recall</th><th>Precision</th><th>FPR (%)</th></tr>';
 S.forEach(s=>{t+=`<tr class="grp"><td colspan="5">${s}</td></tr>`;D2.uov.filter(o=>o.setting===s).forEach(o=>{t+=`<tr><td>${o.model}</td><td>${f(o.mcc_mean,3)} ± ${f(o.mcc_std,3)}</td><td>${f(o.recall_mean,3)}</td><td>${f(o.precision_mean,3)}</td><td>${f(o.fpr_mean*100,2)}</td></tr>`})});
 document.getElementById('t11').innerHTML=t;
 const rows=D2.upc.map(r=>Object.assign({},r,{label:`${r.Label} (n=${r.flows.toLocaleString('en')})`}));
 const cols=[['within_unsw_lgbm','Within UNSW\nLightGBM'],['from_cic2017_lgbm','From 2017\nLightGBM'],['from_cic2017_rf','From 2017\nRand. Forest'],['from_cse2018_lgbm','From 2018\nLightGBM'],['from_cse2018_rf','From 2018\nRand. Forest']];
 heat(document.getElementById('f11'),rows,cols.map(([k,l])=>({label:l,get:r=>r[k]*100})),{L:230,cw:96,T:44,minW:600});
})();
</script>"""
JS = JS.replace("__D2__", json.dumps(d2, ensure_ascii=False, separators=(",", ":")))
idx = html.rfind("</script>")
html = html[:idx] + JS[1:] + html[idx + len("</script>"):]
DST.write_text(html, encoding="utf-8")
print("ok", len(html))
