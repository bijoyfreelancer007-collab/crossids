"""Add the robustness section (Section 8) to the CrossIDS report HTML. Usage: python update_report_robust.py <data dir> <html>"""
import json
import sys
from pathlib import Path
import pandas as pd

D = Path(sys.argv[1]); H = Path(sys.argv[2]); t = H.read_text()
DIRS = [("robust_cic2017_to_cse2018", "2017 → 2018"), ("robust_cse2018_to_cic2017", "2018 → 2017")]
COND = ["source", "source_thr_1000", "no_cwr_ece", "fewshot_1000", "target_1000", "source_thr_t1000",
        "fewshot_t1000", "target_t1000"]
d3 = {"sum": {}, "lc": {}, "pt": {}}
for d, k in DIRS:
    s = pd.read_csv(D / d / "summary.csv")
    q = s[s.condition.isin(COND)]
    d3["sum"][k] = [{"c": r.condition, "e": r.eval_days, "m": r.model, "n": int(r.seeds), "mcc": r.mcc_mean,
                     "lo": r.mcc_ci_lo, "hi": r.mcc_ci_hi, "auc": r.roc_auc_mean, "pr": r.pr_auc_mean,
                     "rec": r.recall_mean, "fpr": r.fpr_mean} for r in q.itertuples()]
    lc = s[(s.eval_days == "all") & (s.model == "lightgbm")]
    d3["lc"][k] = [{"c": r.condition, "mcc": r.mcc_mean, "lo": r.mcc_ci_lo, "hi": r.mcc_ci_hi, "n": int(r.seeds)}
                   for r in lc.itertuples() if r.condition.split("_")[-1] in ("100", "250", "500", "1000") or r.condition == "source"]
    p = pd.read_csv(D / d / "paired_tests.csv")
    p = p[p.model == "pooled"]
    d3["pt"][k] = [{"cmp": r.comparison, "e": r.eval_days, "met": r.metric, "n": int(r.n_pairs), "d": r.mean_diff,
                    "lo": r.ci_lo, "hi": r.ci_hi, "p": None if pd.isna(r.wilcoxon_p) else float(r.wilcoxon_p),
                    "b": int(r.a_better_in)} for r in p.itertuples()]
js_data = "const D3=" + json.dumps(d3, separators=(",", ":"), allow_nan=False).replace("NaN", "null") + ";\n"


def rep(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:70])
    t = t.replace(old, new)


# ---- Bangla summary + key figures ----
rep("""<li><b>তৃতীয় ডেটাসেট CIC-UNSW-NB15:</b>""",
    """<li><b>রোবাস্টনেস পরীক্ষা (১০ সিড, CI ও Wilcoxon টেস্ট):</b> থ্রেশহোল্ড-মুক্ত মেট্রিক দেখায় দুই দিকের ব্যর্থতা আলাদা ধরনের। ২০১৮ → ২০১৭ মডেল ফ্লো-গুলো ঠিকঠাক সাজায় (ROC-AUC ০.৯৮), শুধু থ্রেশহোল্ড ভুল; ১,০০০ লেবেল দিয়ে কেবল থ্রেশহোল্ড ঠিক করলেই MCC ০.৬১ থেকে ০.৮৯ হয়। ২০১৭ → ২০১৮ মডেলের স্কোর প্রায় এলোমেলো (ROC-AUC ০.৫২), থ্রেশহোল্ড ঠিক করে লাভ সামান্য।</li>
<li><b>টার্গেট-অনলি ও সময়ভিত্তিক লেবেল:</b> র‍্যান্ডম ১,০০০ লেবেল দিলে সোর্স ডেটা ছাড়াই (শুধু ওই লেবেলে ট্রেইন করে) একই MCC (≈০.৯৮) পাওয়া যায়। কিন্তু লেবেল যদি আগের দিনগুলো থেকে আসে (বাস্তব পরিস্থিতি), পরের দিনে MCC ~০.২২ কমে যায়; তখন শুধু-টার্গেট মডেল ভেঙে পড়ে (০.০০–০.৪২), আর সোর্স + লেবেল মডেল ০.৬৯–০.৭৭ ধরে রাখে। অর্থাৎ বাস্তবে সোর্স ডেটা দরকারি। CWR/ECE ফলাফল ১০ সিডেও টেকে (+০.০৬৬ MCC, p &lt; ১০⁻⁵), তবে ৩-সিডের অনুমানের চেয়ে ছোট।</li>
<li><b>তৃতীয় ডেটাসেট CIC-UNSW-NB15:</b>""")
rep("""<div><b>≤ 0.24</b><span>Best cross-dataset MCC into CIC-UNSW-NB15 (third dataset)</span></div>""",
    """<div><b>≤ 0.24</b><span>Best cross-dataset MCC into CIC-UNSW-NB15 (third dataset)</span></div>
<div><b>0.52 vs 0.98</b><span>Source-model ROC-AUC, 2017 → 2018 vs 2018 → 2017: uninformative scores vs a wrong threshold</span></div>
<div><b>−0.22</b><span>MCC lost when the 1,000 labels come from earlier days instead of a random draw (10 seeds, p &lt; 10⁻⁵)</span></div>""")
rep("""<div><b>0.95–0.99</b><span>MCC after adding 1,000 labelled target flows; no label-free fix gets close</span></div>""",
    """<div><b>0.95–0.99</b><span>MCC after adding 1,000 random labelled target flows; no label-free fix gets close (but see Section 8)</span></div>""")

# ---- mitigation note: 10-seed check ----
rep("""This is direct evidence that part of the cross-dataset loss comes from testbed artefacts rather than attack behaviour.</p>""",
    """This is direct evidence that part of the cross-dataset loss comes from testbed artefacts rather than attack behaviour. With 10 seeds (Section 8) the effect holds but is smaller: LightGBM 0.614 → 0.708, pooled +0.066 MCC [0.046, 0.087], better in 26 of 30 model/seed pairs (Wilcoxon p &lt; 10⁻⁵); ROC-AUC is unchanged. The 3-seed baseline (0.693) sat at the upper end of the 10-seed range [0.555, 0.668].</p>""")

# ---- new section 8 ----
SEC = """<h2>8. Robustness: thresholds, label budgets, time and seeds</h2>
<p>A second run on the same pool/test split (Section 6) answers three questions a reviewer will ask about the few-shot result: is it only a threshold correction, does the source data help at all, and does it hold when labels come from an earlier period? Every run stores the score of each test flow as a 2,000-bin histogram on the logit scale, so ROC-AUC, PR-AUC and MCC at any threshold can be computed. Conditions:</p>
<ul>
<li><b>Source</b>: the source model at threshold 0.5 (the baseline), and <b>−CWR/ECE</b>.</li>
<li><b>Source, threshold re-tuned</b>: the same model, threshold chosen to maximise MCC on the 1,000 labelled target flows. No retraining.</li>
<li><b>Source + 1k</b> (few-shot) and <b>1k only</b> (target-only, no source data), with the same 1,000 random labelled pool flows; a learning curve at 100, 250, 500 and 1,000 labels.</li>
<li><b>Early-day labels</b>: the 1,000 labels come only from the first half of the target days (CIC-IDS2017 Mon–Wed; CSE-CIC-IDS2018 14–21 Feb), and every condition is scored on the later days only.</li>
</ul>
<p>Seeds 1–10 for the 1,000-label and source conditions (5 seeds for the 100–500 budgets); mean with a 95% bootstrap CI over seeds; paired Wilcoxon signed-rank tests pooled over the three models (30 pairs). The 2017 → 2018 test set is a fixed 10% hash sample (5.97 M flows, 336,014 attacks); 2018 → 2017 uses all 1.99 M test flows.</p>
<figure><div class="tabs" id="tabs12" role="group" aria-label="Choose direction and view"></div><div class="legend" id="lg12"></div><div class="sc"><svg id="f12" role="img" aria-label="Grouped bar chart of MCC with 95% confidence intervals and ROC-AUC markers per condition"></svg></div>
<figcaption><b>Figure 10.</b> MCC (bars, mean and 95% CI over seeds) and ROC-AUC (◆) per condition. Hover a bar for PR-AUC, recall and FPR. The “later days” views score every condition on the second half of the target days only.</figcaption></figure>
<p><b>The two directions fail for different reasons.</b> For 2018 → 2017 the source models already rank flows well (ROC-AUC 0.93–0.99): re-tuning only the threshold on 1,000 labels adds +0.255 MCC [0.224, 0.288] (30/30 pairs), to 0.89 for LightGBM and XGBoost, at a higher false-positive rate (5.0% instead of 1.0% for LightGBM; 16.5% for Random Forest). For 2017 → 2018 the scores carry almost no information (ROC-AUC 0.51–0.63) and re-tuning adds only +0.119. Training on the labels adds a further +0.159 and +0.689 beyond the re-tuned threshold and lifts ROC-AUC to 0.999. Recalibration therefore explains about 60% of the few-shot gain for 2018 → 2017 and 15% for 2017 → 2018; the rest is genuinely new information from the labels.</p>
<p><b>With random labels the source data are not needed.</b> Training on the 1,000 target flows alone matches source + 1,000 (difference −0.002, p = 0.24, and −0.007, p = 0.04, both slightly favouring target-only). At 100 labels target-only is ahead (Figure 11). Source data still help rare classes that a random 1,000-flow draw rarely contains: for 2018 → 2017, source + 1k detects 47% of Infiltration, 59% of SQL injection and 28% of XSS against 0–3% for target-only; for 2017 → 2018, XSS 100% vs 0% and the NMAP-scan infiltration 86% vs 30% (classes with few test flows, so noisy).</p>
<figure><div class="tabs" id="tabs13" role="group" aria-label="Choose direction"></div><div class="legend" id="lg13"></div><div class="sc"><svg id="f13" role="img" aria-label="Learning curve of MCC versus number of labelled target flows"></svg></div>
<figcaption><b>Figure 11.</b> LightGBM MCC versus labelled target flows (mean and 95% CI; 5 seeds at 100–500, 10 at 1,000). Dotted line: source model at threshold 0.5.</figcaption></figure>
<p><b>Labels from an earlier period are worth much less, and then the source data matter.</b> With early-day labels, scored on the later days, source + 1k loses 0.218 [0.202, 0.233] (2018 → 2017) and 0.226 [0.164, 0.292] (2017 → 2018) MCC compared with random labels on the same flows. The later days contain attack families the early days lack (web attacks, infiltration, botnet; port scans and DDoS in CIC-IDS2017), which is exactly what an operator labelling last week's traffic faces. Here the target-only model collapses (LightGBM 0.42 and −0.003; for 2017 → 2018 it finds 0.02% of later-day attacks), while source + early labels reaches 0.75–0.77 (2018 → 2017) and 0.69/0.80 for LightGBM/XGBoost (2017 → 2018; Random Forest 0.48), +0.19 MCC over the source model in both directions. Re-tuning the source threshold on early-day labels does not reliably help on later days.</p>
<div class="sc"><table id="t12"></table></div>
<p class="meta">Table 6. Paired comparisons, pooled over 3 models × 10 seeds (30 pairs): mean difference in MCC and ROC-AUC with 95% bootstrap CI, Wilcoxon signed-rank p-value, and the number of pairs in which the first condition is better.</p>
<p class="note">What changes in the paper: the few-shot claim is now qualified (random-draw labels are optimistic; target-only matches them), a threshold-re-tuning baseline and ROC-AUC/PR-AUC are reported, and every headline number has a 10-seed confidence interval. These address weaknesses 2, 3 and 5 of the review.</p>

<h2>9. Threats to validity</h2>"""
rep("<h2>8. Threats to validity</h2>", SEC)
rep("<h2>9. Files</h2>", "<h2>10. Files</h2>")
rep("""<li><b>Few-shot sampling.</b> Few-shot flows are drawn uniformly from the target pool, so their class mix follows the target's. A stratified or target-only training baseline was not run; the gain is attributed to target labels in general, not to a specific adaptation method.</li>""",
    """<li><b>Few-shot sampling.</b> Random few-shot flows follow the target's class mix and include every frequent test-period attack, which Section 8 shows is optimistic. The time-ordered split uses a single cut (half of the days) per direction.</li>
<li><b>Seeds and tests.</b> Section 8 uses 10 seeds; the mitigation variants of Section 6 use 3, so their smaller differences (e.g. −Stack) are indicative only. Pooled Wilcoxon tests treat the three models of a seed as separate pairs although they share a training sample; per-model tests (in the CSV) agree.</li>
<li><b>Threshold re-tuning.</b> The re-tuned threshold maximises MCC on the labelled flows themselves, so it is an upper bound on what recalibration with that budget achieves.</li>""")

# ---- files paragraph ----
i = t.index("<h2>10. Files</h2>"); j = t.index("</p>", i)
t = t[:j] + """ Section 8: <code>fig12_threshold_vs_auc.png</code>, <code>fig13_learning_curve.png</code>, <code>fig14_temporal_labels.png</code>; tables <code>table_robust_summary.csv</code>, <code>table_robust_paired_tests.csv</code>, <code>table_robust_per_class_lgbm.csv</code>.""" + t[j:]

# ---- JS ----
JS = js_data + r"""
const CN={source:'Source (0.5)',source_thr_1000:'Source, re-tuned thr.',no_cwr_ece:'−CWR/ECE',fewshot_1000:'Source + 1k',target_1000:'1k only',source_thr_t1000:'Source, thr. from early',fewshot_t1000:'Source + 1k early',target_t1000:'1k early only'};
(function(){
 const views=[['2017 → 2018','all'],['2018 → 2017','all'],['2017 → 2018','late'],['2018 → 2017','late']];
 const CS={all:['source','source_thr_1000','no_cwr_ece','fewshot_1000','target_1000'],late:['source','source_thr_t1000','fewshot_1000','fewshot_t1000','target_1000','target_t1000']};
 const tabs=document.getElementById('tabs12');
 function show(vi){[...tabs.children].forEach((b,k)=>b.setAttribute('aria-pressed',k===vi));const [dk,ev]=views[vi];const R=D3.sum[dk].filter(r=>r.e===ev);const C=CS[ev];
  const W=820,H=330,L=48,B=34,T=16,svg=document.getElementById('f12');svg.innerHTML='';svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.style.minWidth='640px';svg.style.width='100%';
  const lo=-0.05,hi=1.05,y=v=>T+(H-T-B)*(hi-v)/(hi-lo);const gw=(W-L-8)/C.length,bw=gw/3.6;
  for(let g=0;g<=5;g++){const v=g*.2;el('line',{x1:L,x2:W-8,y1:y(v),y2:y(v),stroke:g===0?'var(--axis)':'var(--grid)'},svg);txt(svg,L-8,y(v)+4,v.toFixed(1),{'text-anchor':'end','font-size':11,class:'mut'})}
  txt(svg,12,T+(H-T-B)/2,'MCC / ROC-AUC',{transform:`rotate(-90 12 ${T+(H-T-B)/2})`,'font-size':11,class:'mut','text-anchor':'middle'});
  C.forEach((c,gi)=>{const cx=L+gw*gi+gw/2;txt(svg,cx,H-B+18,CN[c],{'text-anchor':'middle','font-size':11,class:'mut'});
   MODELS.forEach(([m,mn,col],i)=>{const r=R.find(o=>o.c===c&&o.m===m);if(!r)return;const x=cx+(i-1.5)*bw+2;const g=el('g',{},svg);
    const y0=y(0),y1=y(r.mcc);el('rect',{x,y:Math.min(y0,y1),width:bw-3,height:Math.max(1,Math.abs(y0-y1)),rx:2,fill:`var(${col})`},g);
    if(r.lo!=null)el('line',{x1:x+(bw-3)/2,x2:x+(bw-3)/2,y1:y(r.lo),y2:y(r.hi),stroke:'var(--fg)','stroke-width':1},g);
    const ya=y(r.auc),xa=x+(bw-3)/2;el('path',{d:`M${xa},${ya-5}l5,5l-5,5l-5,-5Z`,fill:'var(--fg)',stroke:'var(--bg)','stroke-width':1},g);
    el('rect',{x:x-1,y:T,width:bw,height:H-T-B,fill:'transparent'},g);
    hov(g,`<b>${mn}</b> · ${CN[c]}<br>MCC ${f(r.mcc,3)} [${f(r.lo,3)}, ${f(r.hi,3)}] · ${r.n} seeds<br>ROC-AUC ${f(r.auc,3)} · PR-AUC ${f(r.pr,3)}<br>Recall ${f(r.rec,3)} · FPR ${f(r.fpr*100,2)}%`)})});
  try{localStorage.setItem('cx-tab12',vi)}catch(e){}}
 views.forEach(([d,ev],i)=>{const b=document.createElement('button');b.textContent=`Train ${d.replace('→','→ test')} · ${ev==='all'?'all days':'later days'}`;b.onclick=()=>show(i);tabs.appendChild(b)});
 document.getElementById('lg12').innerHTML=MODELS.map(m=>`<span><i style="background:var(${m[2]})"></i>${m[1]}</span>`).join('')+'<span>◆ ROC-AUC</span>';
 let i0=0;try{i0=+(localStorage.getItem('cx-tab12')||0)}catch(e){};show(i0>=0&&i0<4?i0:0);
})();
(function(){
 const dirs=Object.keys(D3.lc),tabs=document.getElementById('tabs13');const K=[['fewshot','Source + labels','--s1'],['target','Labels only','--s2'],['source_thr','Source, re-tuned threshold','--muted']];const Bs=[100,250,500,1000];
 function show(di){[...tabs.children].forEach((b,k)=>b.setAttribute('aria-pressed',k===di));const R=D3.lc[dirs[di]];
  const W=820,H=300,L=48,B=36,T=14,R0=20,svg=document.getElementById('f13');svg.innerHTML='';svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.style.minWidth='560px';svg.style.width='100%';
  const y=v=>T+(H-T-B)*(1.03-v)/1.03,lx=Math.log(100),ux=Math.log(1000),x=b=>L+30+(W-L-30-R0-30)*(Math.log(b)-lx)/(ux-lx);
  for(let g=0;g<=5;g++){const v=g*.2;el('line',{x1:L,x2:W-R0,y1:y(v),y2:y(v),stroke:g===0?'var(--axis)':'var(--grid)'},svg);txt(svg,L-8,y(v)+4,v.toFixed(1),{'text-anchor':'end','font-size':11,class:'mut'})}
  Bs.forEach(b=>txt(svg,x(b),H-B+18,b.toLocaleString('en'),{'text-anchor':'middle','font-size':11,class:'mut'}));
  txt(svg,(L+W)/2,H-4,'Labelled target flows',{'text-anchor':'middle','font-size':11,class:'mut'});
  txt(svg,12,T+(H-T-B)/2,'MCC (LightGBM)',{transform:`rotate(-90 12 ${T+(H-T-B)/2})`,'font-size':11,class:'mut','text-anchor':'middle'});
  const s0=R.find(r=>r.c==='source').mcc;el('line',{x1:L,x2:W-R0,y1:y(s0),y2:y(s0),stroke:'var(--muted)','stroke-dasharray':'2 3'},svg);txt(svg,W-R0,y(s0)-5,`source, thr. 0.5: ${s0.toFixed(2)}`,{'text-anchor':'end','font-size':10.5,class:'mut'});
  K.forEach(([k,lab,c])=>{const P=Bs.map(b=>R.find(r=>r.c===`${k}_${b}`));
   el('path',{d:P.map((r,i)=>`${i?'L':'M'}${x(Bs[i])},${y(r.hi)}`).join('')+[...P].reverse().map((r,i)=>`L${x(Bs[3-i])},${y(r.lo)}`).join('')+'Z',fill:`var(${c})`,opacity:.15},svg);
   el('path',{d:P.map((r,i)=>`${i?'L':'M'}${x(Bs[i])},${y(r.mcc)}`).join(''),fill:'none',stroke:`var(${c})`,'stroke-width':2,'stroke-dasharray':k==='source_thr'?'5 3':'none'},svg);
   P.forEach((r,i)=>{const g=el('g',{},svg);el('circle',{cx:x(Bs[i]),cy:y(r.mcc),r:4,fill:`var(${c})`,stroke:'var(--surface)','stroke-width':1.5},g);el('circle',{cx:x(Bs[i]),cy:y(r.mcc),r:12,fill:'transparent'},g);
    hov(g,`<b>${lab}</b> · ${Bs[i].toLocaleString('en')} labels<br>MCC ${f(r.mcc,3)} [${f(r.lo,3)}, ${f(r.hi,3)}] · ${r.n} seeds`)})});
  try{localStorage.setItem('cx-tab13',di)}catch(e){}}
 dirs.forEach((d,i)=>{const b=document.createElement('button');b.textContent='Train '+d.replace('→','→ test');b.onclick=()=>show(i);tabs.appendChild(b)});
 legend('lg13',K.map(k=>[k[1],k[2]]));let i0=0;try{i0=+(localStorage.getItem('cx-tab13')||0)}catch(e){};show(i0===1?1:0);
})();
(function(){
 const PN={'source_thr_1000 - source':'Re-tuned threshold − source','fewshot_1000 - source_thr_1000':'Source + 1k − re-tuned threshold','fewshot_1000 - target_1000':'Source + 1k − 1k only','fewshot_1000 - source':'Source + 1k − source','no_cwr_ece - source':'−CWR/ECE − source','fewshot_t1000 - fewshot_1000':'Early labels − random labels (later days)','target_t1000 - target_1000':'1k early only − 1k only (later days)','fewshot_t1000 - source':'Source + 1k early − source (later days)'};
 const pf=p=>p==null?'–':p<1e-5?'&lt;10⁻⁵':p<0.001?p.toExponential(1):p.toFixed(3);const sg=v=>(v>=0?'+':'')+v.toFixed(3);
 let h='<tr><th class="l">Comparison</th><th>Direction</th><th>Δ MCC [95% CI]</th><th>p</th><th>better</th><th>Δ ROC-AUC</th></tr>';
 Object.keys(PN).forEach(k=>{Object.keys(D3.pt).forEach((d,di)=>{const m=D3.pt[d].find(r=>r.cmp===k&&r.met==='mcc'),a=D3.pt[d].find(r=>r.cmp===k&&r.met==='roc_auc');if(!m)return;
  h+=`<tr><td class="l">${di===0?PN[k]:''}</td><td>${d}</td><td>${sg(m.d)} <span class="meta">[${sg(m.lo)}, ${sg(m.hi)}]</span></td><td>${pf(m.p)}</td><td>${m.b}/${m.n}</td><td>${sg(a.d)}</td></tr>`})});
 document.getElementById('t12').innerHTML=h;
})();
</script>"""
assert t.count("</script>") == 1
t = t.replace("</script>", JS)
H.write_text(t)
print("ok", len(t))
