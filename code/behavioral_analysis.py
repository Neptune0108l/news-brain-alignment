"""Recompute metrics from narrow archived prediction exports, without inference."""
import csv
import gzip
import itertools
from collections import defaultdict
import numpy as np
from scipy import stats
from common import shared_args, output_path, csv_write, condition
from core.metrics import ranking_metrics
from core.baselines import profile_cosine_scores
from common import CONFIG
import re
from pathlib import Path


def condition_draw(value):
    normalized = condition(value)
    if normalized == "SH":
        match = re.search(r"(?:draw_|/draw_)(\d+)$", str(value))
        if not match:
            raise ValueError("Each SH prediction must identify its shuffle number")
        draw = int(match.group(1))
        if not 1 <= draw <= CONFIG["shuffles"]:
            raise ValueError("Shuffle ID is outside 1..10")
        return normalized, draw
    return normalized, 0


def summarize_w2r_rows(rows):
    """Score each draw, then equally average ten SH metrics within participant."""
    groups = defaultdict(dict)
    truths = {}
    for row in rows:
        c, draw = condition_draw(row["condition"])
        key = (row["model"], row["sub"], c, draw)
        article = str(row["article_id"])
        if article in groups[key]:
            raise ValueError("Duplicate model/participant/condition/draw/article")
        y, prediction = float(row["actual_rating"]), float(row["predicted_rating"])
        if y not in [1,2,3,4] or prediction not in [1,2,3,4]:
            raise ValueError("W2R observations and predictions must be integer ratings 1..4")
        identity = (row["sub"], article)
        if identity in truths and truths[identity] != y:
            raise ValueError("Observed rating differs between model conditions")
        truths[identity] = y
        groups[key][article] = (y, prediction)
    by_draw, people = [], []
    for model,sub in sorted({key[:2] for key in groups}):
        expected = {("AO",0), ("TH",0)} | {("SH",i) for i in range(1,11)}
        available = {(c,d) for m,s,c,d in groups if (m,s)==(model,sub)}
        if available != expected:
            raise ValueError(f"Incomplete AO/TH/10-shuffle coverage for {model}/{sub}")
        target_ids = set(groups[(model,sub,"AO",0)])
        local = []
        for c, draw in sorted(expected):
            records = groups[(model,sub,c,draw)]
            if set(records) != target_ids:
                raise ValueError("Conditions/shuffles do not use identical target articles")
            y,p = np.asarray([records[k] for k in sorted(target_ids)]).T
            r = float(stats.pearsonr(y,p).statistic) if len(y)>2 and np.ptp(y)>0 and np.ptp(p)>0 else np.nan
            row = dict(model=model,sub=sub,condition=c,draw=draw,n_trials=len(y),
                       pearson_r=r,mae=float(np.mean(abs(y-p))))
            by_draw.append(row);local.append(row)
        for c in ["AO","SH","TH"]:
            selected = [r for r in local if r["condition"]==c]
            people.append(dict(model=model,sub=sub,condition=c,n_trials=len(target_ids),
                               n_draws=len(selected),
                               n_valid_r_draws=sum(np.isfinite(r["pearson_r"]) for r in selected),
                               pearson_r=float(np.mean([r["pearson_r"] for r in selected])),
                               mae=float(np.mean([r["mae"] for r in selected]))))
    return by_draw, people


def summarize_mind_rows(rows):
    """Average three impressions per draw, then ten SH draws, within each user."""
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        c = condition(row["condition"]); draw = int(row["draw"]) if c=="SH" else 0
        identity = (row["user_id"],c,draw,row["source_split"],str(row["imp_id"]))
        if identity in seen:
            raise ValueError("Duplicate user/condition/draw/impression")
        seen.add(identity)
        groups[(row["user_id"],c,draw)].append(row)
    output = []
    for user in sorted({k[0] for k in groups}):
        expected = {("AO",0),("TH",0)} | {("SH",i) for i in range(1,11)}
        if {(c,d) for u,c,d in groups if u==user} != expected:
            raise ValueError("Expected AO, TH and all ten SH draws for "+user)
        targets = {(r["source_split"],r["imp_id"]) for r in groups[(user,"AO",0)]}
        if len(targets) != 3:
            raise ValueError("The manuscript requires three target impressions per user")
        for c in ["AO","SH","TH"]:
            draws = range(1,11) if c=="SH" else [0]
            values = []
            for draw in draws:
                local = groups[(user,c,draw)]
                if {(r["source_split"],r["imp_id"]) for r in local} != targets:
                    raise ValueError("MIND target impression sets differ between conditions")
                values.append([np.mean([r[metric] for r in local])
                               for metric in ["ndcg_at_5","map","auc"]])
            means = np.mean(values,axis=0)
            output.append(dict(user_id=user,condition=c,n_impressions=3,n_draws=len(values),
                               **dict(zip(["nDCG@5","MAP","AUC"],map(float,means)))))
    return output


def w2r(data,out,predictions=None):
    path = Path(predictions) if predictions else data/"w2r/local_model_trial_predictions_archived.csv.gz"
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8",newline="") as stream:
        by_draw,people=summarize_w2r_rows(csv.DictReader(stream))
    csv_write(out/"w2r_metrics_by_draw.csv",by_draw)
    csv_write(out/"w2r_participant_metrics.csv",people)


def mind(data,out,model,limit,predictions=None):
    source=Path(predictions) if predictions else data/f"mind/predictions_{model}_archived.csv.gz"
    # The export is not required to be grouped by impression. Load one cohort
    # at a time and group explicitly to preserve candidate order and pairing.
    groups=defaultdict(list);results=[];cohort=None;processed=0
    def flush():
        nonlocal processed
        for key,records in groups.items():
            from scipy.special import expit
            score=expit(np.array([float(r["logit_1"])-float(r["logit_0"]) for r in records]))
            labels=np.array([int(r["click"]) for r in records])
            if len(records)<5:
                raise ValueError("MIND target impressions require at least five articles")
            m=ranking_metrics(labels,score)
            results.append(dict(zip(["cohort","user_id","source_split","imp_id","condition","draw"],key),
                                n_candidates=len(records),**m))
            processed+=1
            if limit and processed>=limit:return False
        groups.clear()
        return True
    opener=gzip.open if source.suffix==".gz" else open
    with opener(source,"rt",encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            if cohort is not None and row["cohort"]!=cohort:
                if not flush():break
            cohort=row["cohort"]
            key=tuple(row[k] for k in ["cohort","user_id","source_split","imp_id","condition","draw"])
            if limit and key not in groups and len(groups)>=max(0,limit-processed):
                continue
            groups[key].append(row)
        else:flush()
    csv_write(out/(model+"_archived_impression_metrics.csv"),results)
    if not limit:
        users=summarize_mind_rows(results)
        for row in users:row["model"]=model
        csv_write(out/(model+"_user_metrics.csv"),users)


def baseline(source,out):
    # Input is explicitly supplied embeddings/ratings, not guessed selection of
    # records. Embed title+summary with the declared all-MiniLM-L6-v2 model.
    with np.load(source,allow_pickle=False) as a:
        h,c=a["history_embeddings"],a["target_embeddings"]
        if "ratings" in a.files:
            if len(c)!=1:raise ValueError("W2R baseline input has one target")
            if h.ndim!=2 or c.ndim!=2 or h.shape[1]!=c.shape[1] or len(h)==0:
                raise ValueError("Invalid history/target embedding dimensions")
            if not np.isfinite(h).all() or not np.isfinite(c).all():
                raise ValueError("Nonfinite embedding")
            if np.any(np.linalg.norm(h,axis=1)<=0) or np.any(np.linalg.norm(c,axis=1)<=0):
                raise ValueError("Zero-length article embedding")
            if a["ratings"].shape!=(len(h),) or not np.isin(a["ratings"],[1,2,3,4]).all():
                raise ValueError("Each history embedding requires a rating in 1..4")
            norms=np.linalg.norm(h,axis=1);hn=h/norms[:,None]
            cn=c/np.linalg.norm(c,axis=1,keepdims=True)
            w=np.maximum(hn@cn[0],0)
            # Preserve fallback as explicit input rather than inventing a rule.
            if w.sum()==0:
                if "zero_weight_fallback" not in a.files:raise ValueError("Explicit zero-weight fallback required")
                estimate=float(a["zero_weight_fallback"])
            else:estimate=float(w@a["ratings"]/w.sum())
            csv_write(out/"w2r_content_similarity.csv",[dict(prediction=estimate)])
        else:
            scores=profile_cosine_scores(h,c)
            csv_write(out/"mind_content_similarity.csv",[dict(target_index=i,score=float(s)) for i,s in enumerate(scores)])


def main():
    p=shared_args(__doc__)
    p.add_argument("analysis",choices=["w2r","mind","baseline"])
    p.add_argument("--model",choices=["qwen25_7b","deepseek_r1_8b"],default="qwen25_7b")
    p.add_argument("--limit-impressions",type=int,default=0)
    p.add_argument("--embedding-input",type=str)
    p.add_argument("--predictions",type=str,help="External CSV(.gz) in the documented trial/candidate schema")
    a=p.parse_args();out=output_path(a.out)/"upstream";out.mkdir(exist_ok=True)
    if a.analysis=="w2r":w2r(a.data,out,a.predictions)
    elif a.analysis=="mind":mind(a.data,out,a.model,a.limit_impressions,a.predictions)
    else:
        if not a.embedding_input:p.error("--embedding-input is required")
        baseline(a.embedding_input,out)


if __name__=="__main__":
    main()
