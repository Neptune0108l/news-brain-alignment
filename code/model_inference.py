"""Explicit, optional re-execution from final English Label: prompts.

This entry point is not used to overwrite archived results. Local checkpoint
weights/API credentials are supplied by the reader, never bundled.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
from urllib.request import Request,urlopen
import numpy as np
from common import ROOT, normalize_prompt


def softmax(values):
    x=np.asarray(values,float)
    p=np.exp(x-x.max())
    return p/p.sum()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--backend",choices=["local","openai-compatible"],default="local")
    parser.add_argument("--model",required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--api-url",help="Exact Chat Completions endpoint, supplied explicitly")
    parser.add_argument("--api-key-env",default="MODEL_API_KEY")
    parser.add_argument("--hidden-dir",type=Path,help="Optional last-input-token hidden states, local only")
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--temperature",type=float,default=0)
    parser.add_argument("--max-output-tokens",type=int,default=16)
    args=parser.parse_args()
    for path in [args.output,args.hidden_dir]:
        if path is not None and path.resolve().is_relative_to(ROOT):
            parser.error("Predictions and hidden states must be saved outside the code directory")
    if args.output.exists():raise FileExistsError("Choose a new output file")
    if args.backend=="local":
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
        model.to(args.device);model.eval()
    elif not args.api_url:parser.error("--api-url is required for API inference")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.requests.open(encoding="utf-8") as stream,args.output.open("x",encoding="utf-8") as output:
        for index,line in enumerate(stream):
            if args.limit and index>=args.limit:break
            r=json.loads(line);prompt=normalize_prompt(r["prompt"])
            if args.backend!="local" and r["task"]=="mind":
                raise ValueError("MIND ranking requires 0/1 logits; the text-only API backend cannot supply them")
            labels="01" if r["task"]=="mind" else "1234"
            result={k:r[k] for k in ["request_id","task","user_id","article_id","condition","draw"]}
            result["target_id"]=r.get("target_id",r["article_id"])
            result.update(model=args.model,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            if args.backend=="local":
                if not prompt.rstrip().endswith("Label:"):raise ValueError("Missing Label: suffix")
                encoded=tokenizer(prompt,return_tensors="pt").to(args.device)
                choices=[tokenizer.encode(label,add_special_tokens=False) for label in labels]
                if any(len(c)!=1 for c in choices):raise ValueError("Choice label is not a single token")
                with torch.inference_mode():
                    forward=model(**encoded,output_hidden_states=bool(args.hidden_dir),use_cache=False)
                logits=forward.logits[0,-1,[c[0] for c in choices]].float().cpu().numpy()
                probability=softmax(logits)
                result.update(logits=logits.tolist(),probabilities=probability.tolist(),
                              predicted_label=int(labels[int(probability.argmax())]),status="ok")
                if r["task"]=="mind":result["click_probability"]=float(probability[1])
                if args.hidden_dir:
                    args.hidden_dir.mkdir(parents=True,exist_ok=True)
                    hidden=np.stack([layer[0,-1].float().cpu().numpy() for layer in forward.hidden_states[1:]])
                    filename=hashlib.sha256(r["request_id"].encode()).hexdigest()+".npz"
                    np.savez_compressed(args.hidden_dir/filename,hidden=hidden)
                    result["hidden_file"]=filename
            else:
                key=os.environ[args.api_key_env]
                body={"model":args.model,"messages":[{"role":"user","content":prompt}],
                      "temperature":args.temperature,"max_tokens":args.max_output_tokens}
                request=Request(args.api_url,data=json.dumps(body).encode(),headers={
                    "Authorization":"Bearer "+key,"Content-Type":"application/json"})
                with urlopen(request,timeout=180) as response:answer=json.load(response)
                text=answer["choices"][0]["message"]["content"].strip()
                result.update(response=text,status="ok" if text in labels and len(text)==1 else "invalid_output",
                              predicted_label=int(text) if text in labels and len(text)==1 else None)
                # API text output cannot be substituted for 0/1 logits.
            output.write(json.dumps(result,ensure_ascii=False)+"\n")
            output.flush()


if __name__=="__main__":
    main()
