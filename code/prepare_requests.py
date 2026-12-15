"""Construct prompts using the final Supplementary Methods templates.

Requires an explicit context-index table. It does not invent or resample the
author's selected twenty context records.
"""
from pathlib import Path
import csv
import json
from collections import defaultdict
from common import shared_args, condition, output_path
from collections import Counter
from common import CONFIG
from common import normalize_prompt
from datetime import datetime


def select_mind_user(records):
    """Select three latest eligible impressions and one frozen 20-record context."""
    impressions = defaultdict(list)
    timestamps={}
    for row in records:
        if int(row["click"]) not in [0,1]:
            raise ValueError("Click labels must be binary")
        raw=row.get("timestamp",row.get("impression_timestamp"))
        if not raw:
            raise ValueError("An impression timestamp is required; IDs do not define chronology")
        try:
            time=datetime.fromisoformat(str(raw).replace("Z","+00:00"))
        except ValueError:
            try:time=datetime.strptime(str(raw),"%m/%d/%Y %I:%M:%S %p")
            except ValueError as error:
                raise ValueError("Use ISO 8601 or MIND month/day/year timestamps") from error
        key=str(row["imp_id"])
        if key in timestamps and timestamps[key]!=time:
            raise ValueError("Records in the same impression must share a timestamp")
        timestamps[key]=time
        impressions[key].append(row)
    if len(impressions) < 6:
        raise ValueError("At least six impressions are required")
    try:
        chronological=sorted(impressions,key=lambda key:(timestamps[key],key))
    except TypeError as error:
        raise ValueError("Impression timestamps must use consistent timezone information") from error
    eligible = [key for key in chronological
                if len(impressions[key])>=5
                and {int(r["click"]) for r in impressions[key]}=={0,1}]
    if len(eligible)<3:
        raise ValueError("Three eligible target impressions are required")
    selected = eligible[-3:]
    history = []
    earliest=timestamps[selected[0]]
    for key in chronological:
        if timestamps[key] < earliest:
            history.extend(sorted(impressions[key],key=lambda r:int(r["candidate_order"])))
    if len(history)<=20 or {int(r["click"]) for r in history}!={0,1}:
        raise ValueError("Frozen pre-target history pool must exceed twenty mixed-label exposures")
    targets=[r for key in selected for r in sorted(impressions[key],key=lambda r:int(r["candidate_order"]))]
    return targets, history[-20:]


def validate_context(task, row, context):
    if len(context)!=20:
        raise ValueError("Exactly twenty explicit context entries are required")
    if sorted(int(r["position"]) for r in context)!=list(range(1,21)):
        raise ValueError("Context positions must be exactly 1..20")
    if task=="w2r":
        ids=[r["article_id"] for r in context]
        if len(set(ids))!=20 or row["article_id"] in ids:
            raise ValueError("W2R context must contain twenty distinct non-target articles")
    labels={0,1} if task=="mind" else {1,2,3,4}
    for record in context:
        if float(record["response"]) not in labels:
            raise ValueError("Context responses violate the task's integer label scale")
    c=condition(row["condition"]);draw=int(row.get("draw",0))
    if (c=="SH" and not 1<=draw<=10) or (c!="SH" and draw!=0):
        raise ValueError("AO/TH use draw 0; SH uses draws 1..10")


def validate_pairings(task, targets, contexts):
    """Validate paired contexts and label multisets before writing any requests."""
    groups=defaultdict(dict); frozen={}
    if len({r["request_id"] for r in targets})!=len(targets):
        raise ValueError("Duplicate request ID")
    for row in targets:
        context=sorted(contexts[row["request_id"]],key=lambda r:int(r["position"]))
        validate_context(task,row,context)
        key=(row["user_id"],row.get("target_id",row["article_id"]))
        slot=(condition(row["condition"]),int(row.get("draw",0)))
        if slot in groups[key]:raise ValueError("Duplicate target/condition/draw")
        groups[key][slot]=context
        if task=="mind":
            signature=[(r["article_id"],r["response"]) for r in context]
            if slot[0] in ["AO","TH"]:
                if row["user_id"] in frozen and signature!=frozen[row["user_id"]]:
                    raise ValueError("MIND history must remain frozen across all targets")
                frozen[row["user_id"]]=signature
    expected={("AO",0),("TH",0)}|{("SH",i) for i in range(1,11)}
    for slots in groups.values():
        if set(slots)!=expected:raise ValueError("Each target requires AO/TH and ten SH requests")
        truth=slots[("TH",0)]
        articles=[r["article_id"] for r in truth]
        responses=Counter(float(r["response"]) for r in truth)
        for slot,records in slots.items():
            if [r["article_id"] for r in records]!=articles:
                raise ValueError("Context article order differs across paired conditions")
            if Counter(float(r["response"]) for r in records)!=responses:
                raise ValueError("SH must permute, not change, the response values")
            if slot[0]=="AO" and [float(r["response"]) for r in records]!=[float(r["response"]) for r in truth]:
                raise ValueError("AO metadata must preserve true labels before omission")


def main():
    parser=shared_args(__doc__)
    parser.add_argument("--task",choices=["mind","w2r"],required=True)
    parser.add_argument("--articles",type=Path,required=True,
                        help="CSV article_id,title,abstract obtained through original dataset access.")
    parser.add_argument("--targets",type=Path,required=True,
                        help="CSV request_id,user_id,article_id,condition,draw. No target response is read.")
    parser.add_argument("--contexts",type=Path,required=True,
                        help="CSV request_id,position,article_id,response for the exact selected context.")
    args=parser.parse_args()
    with args.articles.open(encoding="utf-8-sig",newline="") as stream:
        articles={r["article_id"]:r for r in csv.DictReader(stream)}
    contexts=defaultdict(list)
    with args.contexts.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):contexts[row["request_id"]].append(row)
    with args.targets.open(encoding="utf-8-sig",newline="") as stream:
        targets=list(csv.DictReader(stream))
    validate_pairings(args.task,targets,contexts)
    out=output_path(args.out)/f"{args.task}_requests.jsonl"
    with out.open("x",encoding="utf-8") as dest:
        for row in targets:
            c=condition(row["condition"])
            context=sorted(contexts[row["request_id"]],key=lambda r:int(r["position"]))
            if len(context)!=20:raise ValueError("Exactly twenty explicit context entries are required")
            if args.task=="w2r" and any(r["article_id"]==row["article_id"] for r in context):
                raise ValueError("Target W2R article included in its own context")
            lines=[]
            for index,record in enumerate(context,1):
                article=articles[record["article_id"]]
                label="" if c=="AO" else " / "+str(int(float(record["response"])))
                lines.append(f"{index}. {article['title']} / {article['abstract']}{label}")
            template=(Path(__file__).resolve().parent/f"prompts/{args.task}_{'AO' if c=='AO' else 'TH'}.txt").read_text(encoding="utf-8")
            article=articles[row["article_id"]]
            prompt=normalize_prompt(template.format(
                history_news="\n".join(lines),title=article["title"],abstract=article["abstract"]))
            dest.write(json.dumps({
                "request_id":row["request_id"],"task":args.task,"user_id":row["user_id"],
                "article_id":row["article_id"],"condition":c,"draw":row.get("draw","0"),
                "target_id":row.get("target_id",row["article_id"]),"prompt":prompt,
            },ensure_ascii=False)+"\n")
    print(out)


if __name__=="__main__":
    main()
