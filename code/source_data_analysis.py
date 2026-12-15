"""Export adopted results, recompute available group tests, and redraw numeric panels.

The submitted Source Data are authoritative and read-only. All newly calculated
results go to outputs and are distinguished from the adopted saved results.
"""
import json
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path
import numpy as np
from scipy import stats
from common import read_workbook, table_for, csv_write, finite, condition, output_path, shared_args
from core.anova import anova
from core.statistics import signflip_mean, percentile_ci
from common import CONFIG, model_name


def normalized_tables(tables):
    return {name:[dict(row,model=model_name(row["model"])) if "model" in row else dict(row)
                  for row in rows] for name,rows in tables.items()}


def holm(values):
    p=np.asarray(values,dtype=float)
    order=np.argsort(p,kind="stable")
    result=np.empty_like(p)
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return result


def bh(values):
    p=np.asarray(values,dtype=float)
    order=np.argsort(p,kind="stable")
    result=np.empty_like(p)
    result[order]=np.minimum(1,np.minimum.accumulate(
        (p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return result


def bootstrap(values, rng, n_boot):
    means=[]
    for start in range(0,n_boot,250):
        index=rng.integers(0,len(values),size=(min(250,n_boot-start),len(values)))
        means.extend(np.mean(values[index],axis=1))
    return np.percentile(means,[2.5,97.5])


def paired(values, base):
    vals=np.asarray(values,float)
    vals=vals[np.isfinite(vals)]
    if len(vals)<2:
        raise ValueError("Fewer than two valid paired observations: "+str(base))
    test=stats.ttest_1samp(vals,0)
    p=float(test.pvalue)
    return dict(base,n=len(vals),mean_difference=float(vals.mean()),t=float(test.statistic),df=len(vals)-1,
                p_raw=None if p==0 else p,p_float_underflow=p==0)


def group_tests(number,tables,out,n_boot):
    tables=normalized_tables(tables)
    results=[]
    if number in (1,2):
        keys=("user_id","model","condition") if number==1 else ("sub","model","condition")
        rows=table_for(tables,*keys)
        idcol=keys[0]
        metrics=["nDCG@5","MAP","AUC"] if number==1 else ["pearson_r","mae"]
        model_order=list(dict.fromkeys(row["model"] for row in rows if row["condition"]!="baseline"))
        for model in model_order:
            model_rows=[row for row in rows if row["model"]==model]
            index={(row[idcol],condition(row["condition"])):row for row in model_rows}
            ids=sorted({row[idcol] for row in model_rows})
            for metric in metrics:
                for comparator in ["AO","SH"]:
                    values=[]
                    for sub in ids:
                        a=index.get((sub,"TH"),{}).get(metric)
                        b=index.get((sub,comparator),{}).get(metric)
                        if a is not None and b is not None and np.isfinite([a,b]).all():
                            values.append((b-a) if metric=="mae" else (a-b))
                    result=paired(values,{"model":model,"metric":metric,"contrast":"TH-"+comparator})
                    if n_boot:
                        lo,hi=bootstrap(np.asarray(values),np.random.default_rng(
                            20261117 if number==1 else 20261015),n_boot)
                        result.update(ci_low=float(lo),ci_high=float(hi))
                    results.append(result)
        # Never treat a floating-point underflow as an exact zero probability.
        expected=CONFIG["test_families"]["MIND" if number==1 else "W2R"]
        if len(results)!=expected:
            raise ValueError(f"Expected complete {expected}-comparison family, got {len(results)}")
        p=holm([r["p_raw"] if r["p_raw"] is not None else 0 for r in results])
        for row,adjusted in zip(results,p):
            row.update(p_holm=None if row["p_float_underflow"] else float(adjusted),
                       family_size=len(results))
    elif number==3:
        roi=table_for(tables,"sub","roi","activation_behavior_r")
        for name in sorted({r["roi"] for r in roi}):
            values=finite([r["activation_behavior_r"] for r in roi if r["roi"]==name])
            values=values[np.isfinite(values)]
            z=np.arctanh(np.clip(values,-1+1e-15,1-1e-15))
            test=stats.ttest_1samp(z,0)
            results.append(dict(roi=name,n=len(values),mean_r=float(values.mean()),
                                sem_r=float(stats.sem(values)),t=float(test.statistic),
                                df=len(values)-1,p_raw=float(test.pvalue)))
        for row,p in zip(results,bh([r["p_raw"] for r in results])):
            row["q_BH9"]=float(p)
        people=table_for(tables,"sub","pearson_r")
        vals=finite([r["pearson_r"] for r in people]);vals=vals[np.isfinite(vals)]
        test=stats.ttest_1samp(np.arctanh(np.clip(vals,-1+1e-15,1-1e-15)),0)
        csv_write(out/"recomputed_decoding_group.csv",[dict(
            n=len(vals),mean_r=float(vals.mean()),t=float(test.statistic),df=len(vals)-1,p_raw=float(test.pvalue))])
    elif number in (5,"S1"):
        rows=table_for(tables,"analysis","sub","layer","condition","rho")
        groups=sorted({r["analysis"] for r in rows})
        for analysis in groups:
            local=[r for r in rows if r["analysis"]==analysis]
            subjects=sorted({r["sub"] for r in local})
            layers=sorted({int(r["layer"]) for r in local})
            lookup={(r["sub"],condition(r["condition"]),int(r["layer"])):float(r["rho"]) for r in local}
            tensor=np.asarray([[[lookup[(sub,c,layer)] for layer in layers]
                                 for c in ["AO","SH","TH"]] for sub in subjects])
            results.extend(anova(tensor,analysis))
            end=[]
            for first,second in [("TH","AO"),("TH","SH")]:
                diff=tensor[:,["AO","SH","TH"].index(first),-1]-tensor[:,["AO","SH","TH"].index(second),-1]
                end.append(paired(diff,{"analysis":analysis,"layer":layers[-1],"contrast":first+"-"+second}))
            for row,p in zip(end,holm([r["p_raw"] or 0 for r in end])):
                row.update(p_holm2=float(p),family_size=2)
            csv_write(out/(analysis+"_recomputed_final_layer.csv"),end)
        if len(results) != 6:
            raise ValueError("Each model needs both outcomes and all six ANOVA effects")
        for row,p in zip(results,holm([r["p_GG"] for r in results])):
            row.update(p_GG_Holm6=float(p), family_size=6)
    elif number==4:
        rows=table_for(tables,"sub","article_only","shuffled","true_history")
        for comparison,col in [("AO","article_only"),("SH","shuffled")]:
            results.append(paired([r["true_history"]-r[col] for r in rows],
                                  {"analysis":"model_behavior","contrast":"TH-"+comparison}))
        for row,p in zip(results,holm([r["p_raw"] or 0 for r in results])):
            row["p_Holm2"]=float(p)
        # Current manuscript specifies one six-test family for the three focal ROIs.
        brain = table_for(tables, "sub", "roi", "condition", "rho_mean")
        rois = sorted({r["roi"] for r in brain})
        if len(rois) != 3:
            raise ValueError("Figure 4 requires exactly three focal ROIs")
        subjects = sorted({r["sub"] for r in brain})
        lookup = {(r["sub"],r["roi"],condition(r["condition"])):float(r["rho_mean"]) for r in brain}
        metadata, columns = [], []
        for roi in rois:
            for comparator in ["AO","SH"]:
                columns.append([lookup[(sub,roi,"TH")]-lookup[(sub,roi,comparator)] for sub in subjects])
                metadata.append(dict(roi=roi,contrast="TH-"+comparator,n=len(subjects),
                                     statistic="absolute mean paired difference"))
        delta = np.asarray(columns).T
        flips = int(CONFIG["roi_signflips"])
        p_raw = signflip_mean(delta,n_flips=flips,seed=CONFIG["random_seed"])
        intervals = percentile_ci(delta,n_boot or CONFIG["bootstrap_resamples"],CONFIG["random_seed"])
        focal = []
        for i,(base,p,adjusted) in enumerate(zip(metadata,p_raw,holm(p_raw))):
            focal.append(dict(base,mean_delta=float(delta[:,i].mean()),p_raw=float(p),
                              p_holm6=float(adjusted),family_size=6,signflips=flips,
                              ci_low=float(intervals[0,i]),ci_high=float(intervals[1,i])))
        csv_write(out/"recomputed_model_brain_signflip.csv",focal)
    if results:
        csv_write(out/"recomputed_statistics.csv",results)


def draw(number,tables,out):
    tables=normalized_tables(tables)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"AO":"#7B818A","SH":"#B68132","TH":"#256B95","baseline":"#B22222"}
    fig,axes=plt.subplots(1,2 if number in (2,5,"S1") else 3 if number in (1,4) else 1,
                          figsize=(12,4),squeeze=False)
    axes=axes.ravel()
    if number==1:
        rows=table_for(tables,"user_id","model","condition")
        models=list(dict.fromkeys(r["model"] for r in rows if r["condition"]!="baseline"))
        for ax,metric in zip(axes,["nDCG@5","MAP","AUC"]):
            values=[];labels=[]
            for model in models:
                for c in ["AO","SH","TH"]:
                    values.append([r[metric] for r in rows if r["model"]==model and condition(r["condition"])==c])
                    labels.append(model+"\n"+c)
            boxes=ax.boxplot(values,showfliers=False,patch_artist=True)
            for box,c in zip(boxes["boxes"],["AO","SH","TH"]*len(models)):box.set_facecolor(colors[c])
            baseline=[r[metric] for r in rows if r["condition"]=="baseline"]
            if baseline:ax.axhline(np.mean(baseline),color=colors["baseline"],ls="--")
            ax.set_xticks(range(1,len(labels)+1),labels,rotation=30,ha="right",fontsize=7)
            ax.set_title(metric)
    elif number==2:
        rows=table_for(tables,"model","condition","metric","mean")
        models=list(dict.fromkeys(r["model"] for r in rows if r["condition"]!="baseline"))
        for ax,metric in zip(axes,["pearson_r","mae"]):
            for offset,c in enumerate(["AO","SH","TH"]):
                local=[next(r for r in rows if r["model"]==model and condition(r["condition"])==c and r["metric"]==metric) for model in models]
                y=np.array([r["mean"] for r in local]);lo=np.array([r["ci_low"] for r in local]);hi=np.array([r["ci_high"] for r in local])
                ax.errorbar(np.arange(len(models))+(offset-1)*.2,y,yerr=[y-lo,hi-y],fmt="o",label=c,color=colors[c],capsize=2)
            ax.set_xticks(range(len(models)),models,rotation=45,ha="right",fontsize=7)
            ax.set_title(metric);ax.legend()
    elif number==3:
        rows=table_for(tables,"roi","activation_behavior_r_mean","activation_behavior_r_sem")
        ax=axes[0];ax.barh([r["roi"] for r in rows],[r["activation_behavior_r_mean"] for r in rows],
                         xerr=[r["activation_behavior_r_sem"] for r in rows],color="#A26F4A")
        ax.set_xlabel("Mean Pearson r ± SEM")
    elif number==4:
        brain=table_for(tables,"roi","n_subjects","mean")
        # Current package may contain other mean tables; select by sheet name
        # when the schema is shared.
        axes[0].barh([r["roi"] for r in brain],[r["mean"] for r in brain],color="#A26F4A")
        for ax,keys in [(axes[1],("model","behavior")),(axes[2],("model","brain"))]:
            candidates=[(name,rows) for name,rows in tables.items()
                        if all(k in name.lower() for k in keys) and rows and "mean" in rows[0] and "endpoint" in rows[0]]
            if not candidates:continue
            rows=candidates[0][1]
            rois=list(dict.fromkeys(r.get("roi","all") for r in rows))
            for c in ["AO","SH","TH"]:
                local=[next(r for r in rows if r.get("roi","all")==roi and condition(r["endpoint"])==c) for roi in rois]
                ax.plot(rois,[r["mean"] for r in local],"o-",color=colors[c],label=c)
            ax.legend();ax.tick_params(axis="x",rotation=25)
    else:
        rows=table_for(tables,"analysis","layer","condition","mean")
        for ax,analysis in zip(axes,["model_behavior","model_brain"]):
            for c in ["AO","SH","TH"]:
                local=sorted([r for r in rows if r["analysis"]==analysis and condition(r["condition"])==c],key=lambda r:r["layer"])
                x=[r["layer"] for r in local];y=[r["mean"] for r in local]
                ax.plot(x,y,color=colors[c],label=c)
                ax.fill_between(x,[r["ci_low"] for r in local],[r["ci_high"] for r in local],color=colors[c],alpha=.18)
            ax.set_title(analysis);ax.set_xlabel("Layer");ax.legend()
    fig.tight_layout()
    fig.savefig(out/"numeric_panels.png",dpi=180)
    fig.savefig(out/"numeric_panels.pdf")
    plt.close(fig)


def main():
    parser=shared_args(__doc__)
    parser.add_argument("--figure",choices=["1","2","3","4","5","S1","all"],default="all")
    parser.add_argument("--bootstrap",type=int,default=0,
                        help="Optional recomputed paired percentile intervals; saved adopted intervals are always exported.")
    parser.add_argument("--plot",action="store_true")
    args=parser.parse_args()
    numbers=[1,2,3,4,5,"S1"] if args.figure=="all" else [args.figure if args.figure=="S1" else int(args.figure)]
    for number in numbers:
        path=args.source_data/f"Figure_{number}_Source_Data.xlsx"
        tables=read_workbook(path);out=output_path(args.out)/f"figure_{number}"
        for name,rows in tables.items():
            csv_write(out/"adopted_tables"/(name+".csv"),rows)
        group_tests(number,tables,out,args.bootstrap)
        if args.plot:draw(number,tables,out)
        print(f"Figure {number}: adopted tables exported; available group tests recalculated"+("; numeric redraw generated" if args.plot else ""),flush=True)
    (output_path(args.out)/"SCOPE.txt").write_text(
        "adopted_tables are literal exports of the author's final Source Data. recomputed files are new calculations and never overwrite those tables. "
        "Numeric redraws do not replicate manual PowerPoint schematics or exact artwork. "
        "Current manuscript corrections: each model ANOVA Holm6; final layer Holm2; focal ROI signflip Holm6. "
        "Brain-map rendering is supplied separately. No model inference is run by this command.\n",encoding="utf-8")


if __name__=="__main__":
    main()
