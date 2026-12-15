"""Portable analyses of archived compact neural/model inputs.

These are upstream re-executions, not silent replacements for adopted results.
Start with --subject first or a single named participant.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy import sparse, stats
from common import shared_args, output_path, csv_write
from common import CONFIG, condition
from core.statistics import bh, percentile_ci


def matched_reference_rsa(brain, reference_distances, model_distances):
    """Restrict every RDM to common available pairs BEFORE reranking."""
    brain=np.asarray(brain,float)
    reference_distances=np.asarray(reference_distances,float)
    models=np.asarray(model_distances,float)
    available=np.isfinite(reference_distances)
    if available.sum()<3:raise ValueError("Fewer than three shared reference article pairs")
    if models.shape[-1]!=len(brain):raise ValueError("Article-pair dimensions do not match")
    b=ranked(brain[available])
    ref=float(b@ranked(reference_distances[available]))
    model_rho=ranked(models[...,available])@b
    return ref,model_rho,int(available.sum())


def participants(data, selection):
    subjects=json.loads((data/"neural/participants.json").read_text(encoding="utf-8"))
    if selection=="all":return subjects
    if selection=="first":return subjects[:1]
    if selection not in subjects:raise ValueError("Unknown participant")
    return [selection]


def ranked(x):
    x=np.asarray(x,float)
    if not np.isfinite(x).all():raise ValueError("Nonfinite RDM")
    rank=stats.rankdata(x,axis=-1,method="average")
    rank-=rank.mean(axis=-1,keepdims=True)
    norm=np.linalg.norm(rank,axis=-1,keepdims=True)
    return np.divide(rank,norm,out=np.full_like(rank,np.nan),where=norm>0)


def rsa(data,out,subjects,model,rdm_root=None):
    records=[]; brain_behavior=[]
    for sub in subjects:
        with np.load((Path(rdm_root) if rdm_root else data/"model_rdms")/model/(sub+".npz"),allow_pickle=False) as md, \
             np.load(data/f"neural/rdms/{sub}.npz",allow_pickle=False) as brain:
            np.testing.assert_array_equal(md["article_ids"],brain["article_ids"])
            models=ranked(md["distance"])
            targets=ranked(np.vstack([brain["behavior_rdm"][None],brain["brain_rdm"]]))
            for ri,roi in enumerate(brain["roi_names"].astype(str),1):
                brain_behavior.append(dict(sub=sub,roi=roi,rho=float(targets[ri]@targets[0])))
            correlations=np.einsum("lcp,rp->lcr",models,targets)
            names=["behavior"]+list(brain["roi_names"].astype(str))
            for li,layer in enumerate(md["layers"]):
                for ci,c in enumerate(md["conditions"].astype(str)):
                    for ri,roi in enumerate(names):
                        records.append(dict(model=model,sub=sub,layer=int(layer),condition=c,
                                            target=roi,rho=float(correlations[li,ci,ri])))
        print(f"RSA {model}/{sub}",flush=True)
    csv_write(out/f"archived_input_RSA_{model}.csv",records)
    csv_write(out/"brain_behavior_RSA.csv",brain_behavior)
    layer_groups=defaultdict(list)
    for r in records:
        layer_groups[(r["sub"],r["layer"],condition(r["condition"]),r["target"])].append(r["rho"])
    collapsed=[]
    for (sub,layer,c,target),values in layer_groups.items():
        if len(values)!=(10 if c=="SH" else 1):
            raise ValueError("Incomplete RSA condition/draw coverage")
        collapsed.append(dict(sub=sub,layer=layer,condition=c,target=target,rho=float(np.mean(values))))
    by_layer=defaultdict(list)
    for r in collapsed:
        if r["target"]=="behavior":
            by_layer[("model_behavior",r["sub"],r["layer"],r["condition"])].append(r["rho"])
        elif r["target"] in CONFIG["focal_rois"]:
            by_layer[("model_brain",r["sub"],r["layer"],r["condition"])].append(r["rho"])
    summary=[]
    for (analysis,sub,layer,c),values in by_layer.items():
        if len(values)!=(3 if analysis=="model_brain" else 1):
            raise ValueError("Model-brain summary requires exactly three focal ROIs")
        summary.append(dict(model=model,analysis=analysis,sub=sub,layer=layer,condition=c,
                            rho=float(np.mean(values))))
    csv_write(out/f"participant_layer_RSA_{model}.csv",summary)


def decode(data,out,subjects):
    from core.decoding import ridge_loocv_predictions
    results,trials=[],[]
    for sub in subjects:
        with np.load(data/f"neural/trials/{sub}.npz",allow_pickle=False) as arrays:
            y=arrays["ratings"]
            result=ridge_loocv_predictions(arrays["betas"],y)
            estimate=result["predictions"]
            results.append(dict(sub=sub,n_trials=len(y),pearson_r=float(stats.pearsonr(y,estimate).statistic),
                                mae=float(np.mean(np.abs(y-estimate))),mean_alpha=float(result["mean_alpha"])))
            trials.extend(dict(sub=sub,article_id=str(article),actual=float(actual),prediction=float(pred))
                          for article,actual,pred in zip(arrays["article_ids"],y,estimate))
            np.savez_compressed(out/(sub+"_decoder.npz"),
                                mean_coefficient=result["mean_coef"],finite=arrays["finite"],
                                predictions=estimate,selected_alphas=result["selected_alphas"])
        print("Decoded "+sub,flush=True)
    csv_write(out/"archived_input_decoding_participants.csv",results)
    csv_write(out/"archived_input_decoding_trials.csv",trials)


def roi_activity(data,out,subjects):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    analysis=nib.load(data/"neural/analysis_mask.nii.gz")
    mask=analysis.get_fdata()>.5
    masks={}
    for path in sorted((data/"neural/rois_original_2mm").glob("*.nii.gz")):
        aligned=resample_from_to(nib.load(path),(analysis.shape,analysis.affine),order=0)
        masks[path.name.removesuffix(".nii.gz")]=(aligned.get_fdata()>.5)[mask]
    records=[]
    for sub in subjects:
        with np.load(data/f"neural/trials/{sub}.npz",allow_pickle=False) as a:
            for name,roi in masks.items():
                selected=roi[a["finite"]]
                if not selected.any():raise ValueError("ROI contains no finite analysis voxel")
                activity=a["betas"][:,selected].mean(1)
                correlation=stats.pearsonr(activity,a["ratings"])
                records.append(dict(sub=sub,roi=name,n_voxels=int(selected.sum()),
                                    activation_behavior_r=float(correlation.statistic)))
    csv_write(out/"archived_input_roi_activity_correlations.csv",records)


def reference(data,out,subjects,model,rdm_root=None):
    loaded={}
    for sub in subjects:
        with np.load(data/f"neural/rdms/{sub}.npz",allow_pickle=False) as a:
            articles=a["article_ids"].astype(str)
            ij=np.triu_indices(len(articles),1)
            keys=[tuple(sorted((articles[i],articles[j]))) for i,j in zip(*ij)]
            loaded[sub]={"pairs":keys,"brain":a["brain_rdm"].copy(),"rois":a["roi_names"].astype(str).tolist(),
                         "articles":articles}
    records=[]; matched=[]
    # Exclude target participant before averaging each article-pair distance.
    for sub,target in loaded.items():
        for ri,roi in enumerate(target["rois"]):
            if roi not in CONFIG["focal_rois"]:continue
            pool=defaultdict(list)
            for donor,d in loaded.items():
                if donor==sub:continue
                donor_index=d["rois"].index(roi)
                for pair,dist in zip(d["pairs"],d["brain"][donor_index]):
                    pool[pair].append(float(dist))
            ref=np.array([np.mean(pool[pair]) if pool[pair] else np.nan for pair in target["pairs"]])
            with np.load((Path(rdm_root) if rdm_root else data/"model_rdms")/model/(sub+".npz"),allow_pickle=False) as md:
                np.testing.assert_array_equal(md["article_ids"],target["articles"])
                corr,rhos,count=matched_reference_rsa(target["brain"][ri],ref,md["distance"])
                for ci,c in enumerate(md["conditions"].astype(str)):
                    matched.append(dict(sub=sub,roi=roi,model=model,condition=c,n_pairs=count,
                                        rho=float(rhos[:,ci].mean())))
            records.append(dict(sub=sub,roi=roi,n_pairs=count,reference_rho=corr))
    csv_write(out/"archived_input_neural_reference.csv",records)
    csv_write(out/f"reference_matched_model_RSA_{model}.csv",matched)


def searchlight(data,out,subjects,model,limit,rdm_root=None):
    with np.load(data/"neural/searchlight_geometry.npz",allow_pickle=False) as g:
        common=g["common_mask_vector"]
        neighbors=g["neighbor_indices"];indptr=g["neighbor_indptr"]
        centers=g["center_indices"]
        if limit:centers=centers[:limit];indptr=indptr[:len(centers)+1]
        w=sparse.csr_matrix((np.ones(indptr[-1]),neighbors[:indptr[-1]],indptr),
                           shape=(len(centers),int(common.sum())))
    size=np.diff(w.indptr)
    for sub in subjects:
        with np.load(data/f"neural/trials/{sub}.npz",allow_pickle=False) as n, \
              np.load((Path(rdm_root) if rdm_root else data/"model_rdms")/model/(sub+".npz"),allow_pickle=False) as md:
            np.testing.assert_array_equal(n["article_ids"],md["article_ids"])
            x=n["betas"].astype(float)[:,common[n["finite"]]]
            pairs=np.triu_indices(len(x),1)
            sums=w@x.T
            energy=w@(x*x).T-sums*sums/size[:,None]
            cross=w@(x[pairs[0]]*x[pairs[1]]).T
            covariance=cross-sums[:,pairs[0]]*sums[:,pairs[1]]/size[:,None]
            distance=1-np.clip(covariance/np.sqrt(energy[:,pairs[0]]*energy[:,pairs[1]]),-1,1)
            model_rank=ranked(md["distance"])
            # Average Spearman correlations, equivalent to averaging normalized
            # ranks only after every layer/draw rank vector has been constructed.
            weights=np.stack([model_rank[:,0].mean(0),model_rank[:,1:11].mean((0,1)),model_rank[:,-1].mean(0)])
            rho=weights@ranked(distance).T
            np.savez_compressed(out/(sub+"_"+model+"_searchlight.npz"),
                                rho=rho,conditions=np.array(["AO","SH","TH"]),center_indices=centers)
        print(f"Searchlight {sub}: {len(centers)} centers",flush=True)


def max_t(data,out,model,nflips,searchlight_results=None):
    with np.load(data/"neural/searchlight_geometry.npz",allow_pickle=False) as g:
        center_ids=g["center_indices"].copy()
    if searchlight_results:
        subjects=participants(data,"all")
        rows=[]
        for sub in subjects:
            with np.load(Path(searchlight_results)/(sub+"_"+model+"_searchlight.npz"),allow_pickle=False) as a:
                np.testing.assert_array_equal(a["center_indices"],center_ids)
                cs=a["conditions"].astype(str).tolist()
                rows.append(a["rho"][cs.index("TH")]-a["rho"][cs.index("SH")])
        diff=np.asarray(rows,float)
    else:
        diff=np.load(data/f"spatial/paired_differences/{model}.npy",mmap_mode="r").astype(float)
    signs=np.load(data/"spatial/signflip_signs.npy",mmap_mode="r")
    n=len(diff)
    if signs.shape[1]!=n or diff.shape[1]!=len(center_ids):raise ValueError("Participant/center axes mismatch")
    if not np.isfinite(diff).all():raise ValueError("Nonfinite spatial differences")
    if nflips>len(signs):raise ValueError("Requested more sign vectors than archived")
    signs=np.asarray(signs[:nflips] if nflips else signs,dtype=float)
    mean=diff.mean(0);ss=np.sum(diff*diff,axis=0)
    variance=(ss-n*mean*mean)/(n-1)
    t=mean/np.sqrt(variance/n)
    maximum=[]
    for start in range(0,len(signs),100):
        m=signs[start:start+100]@diff/n
        var=(ss[None,:]-n*m*m)/(n-1)
        maximum.extend(np.max(np.abs(m/np.sqrt(np.maximum(var,0)/n)),axis=1))
    maximum=np.asarray(maximum)
    # Sorted max-statistic distribution avoids allocating flips x centers.
    p=(1+len(maximum)-np.searchsorted(np.sort(maximum),np.abs(t),side="left"))/(len(maximum)+1)
    csv_write(out/("archived_input_"+model+"_FWER.csv"),[
        dict(center_row=i,center_index=int(center_ids[i]),mean_delta=float(mean[i]),
             t=float(t[i]),p_FWER=float(p[i]),signflips=len(signs))
        for i in range(diff.shape[1])])
    np.save(out/(model+"_max_abs_t.npy"),maximum)


def group_weights(data,out,decoder_dir):
    """Group tests on standardized coefficients; preserve missing voxel identities."""
    subjects=participants(data,"all")
    coefficients=[]
    for sub in subjects:
        with np.load(Path(decoder_dir)/(sub+"_decoder.npz"),allow_pickle=False) as a:
            mask=a["finite"]
            if mask.shape!=(61825,) or len(a["mean_coefficient"])!=int(mask.sum()):
                raise ValueError("Decoder coefficient-to-voxel identity mismatch")
            row=np.full(61825,np.nan)
            row[mask]=a["mean_coefficient"]
            coefficients.append(row)
    coefficients=np.asarray(coefficients)
    count=np.isfinite(coefficients).sum(0)
    if np.any(count<2):
        raise ValueError("Some analysis voxels lack two finite participant coefficients")
    test=stats.ttest_1samp(coefficients,0,axis=0,nan_policy="omit")
    if not np.isfinite(test.pvalue).all():
        raise ValueError("Nonfinite voxelwise P values; inspect constant/missing coefficients")
    q=bh(test.pvalue)
    csv_write(out/"decoding_weight_group_BH61825.csv",[
        dict(voxel_index=i,n=int(count[i]),mean_weight=float(np.nanmean(coefficients[:,i])),
             t=float(test.statistic[i]),p_raw=float(test.pvalue[i]),q_BH=float(q[i]),
             significant_q05=bool(q[i]<.05)) for i in range(61825)])
    import nibabel as nib
    image=nib.load(data/"neural/analysis_mask.nii.gz");mask=image.get_fdata()>.5
    if int(mask.sum())!=61825:raise ValueError("Analysis mask is not the 61,825-voxel family")
    for name,values in [("t",test.statistic),("q",q),("significant_q05",q<.05)]:
        volume=np.zeros(mask.shape);volume[mask]=values
        nib.save(nib.Nifti1Image(volume,image.affine),out/f"decoding_weights_{name}.nii.gz")


def main():
    parser=shared_args(__doc__)
    parser.add_argument("analysis",choices=["rsa","decoding","roi","reference","searchlight","fwer","weights"])
    parser.add_argument("--subject",default="first",help="first, all, or a participant ID")
    parser.add_argument("--model",choices=["qwen25_7b","deepseek_r1_8b"],default="qwen25_7b")
    parser.add_argument("--centers",type=int,default=0,help="Smoke-test limit; 0 means all centers")
    parser.add_argument("--signflips",type=int,default=0,help="Smoke-test limit; 0 uses all archived signs")
    parser.add_argument("--searchlight-results",type=Path,help="External newly computed searchlight files for ALL participants")
    parser.add_argument("--decoder-dir",type=Path,help="External decoder outputs for all participants")
    parser.add_argument("--model-rdms",type=Path,help="External new RDM root with model/sub.npz; default archived model_rdms")
    args=parser.parse_args();out=output_path(args.out)/"upstream";out.mkdir(exist_ok=True)
    subs=participants(args.data,args.subject)
    if args.analysis=="rsa":rsa(args.data,out,subs,args.model,args.model_rdms)
    elif args.analysis=="decoding":decode(args.data,out,subs)
    elif args.analysis=="roi":roi_activity(args.data,out,subs)
    elif args.analysis=="reference":
        if len(subs)<2:raise ValueError("Use --subject all for a cross-participant reference")
        reference(args.data,out,subs,args.model,args.model_rdms)
    elif args.analysis=="searchlight":searchlight(args.data,out,subs,args.model,args.centers,args.model_rdms)
    elif args.analysis=="weights":
        if not args.decoder_dir:parser.error("weights requires --decoder-dir")
        group_weights(args.data,out,args.decoder_dir)
    else:max_t(args.data,out,args.model,args.signflips,args.searchlight_results)


if __name__=="__main__":
    main()
