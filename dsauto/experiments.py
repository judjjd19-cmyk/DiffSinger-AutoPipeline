"""Bounded experiment controller using official toolkit runs and measured holdout audio."""
import copy
import math
from pathlib import Path
from urllib.parse import quote
import requests
from .core import work, read, write, digest, file_hash
from .mvt import Toolkit

def candidates(spec,learning_rate,factors):
    if spec.get("kind") not in ("diffsinger_acoustic","diffsinger_variance"):
        raise ValueError("Expected prepared official DiffSinger run spec")
    cfg=spec["config"]
    datasets=cfg.get("datasets",[])
    if not datasets or any(not d.get("test_prefixes") for d in datasets):
        raise ValueError("Freeze recording-disjoint test_prefixes in every dataset before tuning")
    if not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError("A positive learning rate from the resolved upstream overlay is required")
    if cfg.get("finetune"):
        raise ValueError("Fine-tune trials require separately reviewed checkpoint compatibility")
    out=[]
    for factor in factors:
        f=float(factor)
        if not math.isfinite(f) or not 0.1<=f<=10:
            raise ValueError("Learning rate multiplier out of range")
        item=copy.deepcopy(spec)
        item["config"].setdefault("overrides",{}).setdefault("optimizer_args",{})["lr"]=learning_rate*f
        out.append(item)
    return out

def evaluate_pair(reference,generated):
    import librosa
    import numpy as np
    # Use a fixed reference timeline, not DTW which can hide timing errors.
    sr=22050
    a,_=librosa.load(reference,sr=sr,mono=True)
    b,_=librosa.load(generated,sr=sr,mono=True)
    if min(len(a),len(b))<2048 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid evaluation audio")
    duration_error=abs(len(a)-len(b))/len(a)
    n=min(len(a),len(b))
    a,b=a[:n],b[:n]
    def mel(y):
        return librosa.power_to_db(librosa.feature.melspectrogram(y=y,sr=sr,n_fft=1024,hop_length=256,n_mels=80),ref=1.0)
    spectral=float(np.mean(np.abs(mel(a)-mel(b))))
    def pitch(y):
        f,flag,_=librosa.pyin(y,fmin=55,fmax=1500,sr=sr,frame_length=2048,hop_length=256)
        return f,flag
    fa,va=pitch(a);fb,vb=pitch(b)
    mask=va&vb&np.isfinite(fa)&np.isfinite(fb)
    cents=float(np.mean(np.abs(1200*np.log2(fb[mask]/fa[mask])))) if mask.any() else None
    return {"duration_error":float(duration_error),"mel_db_mae":spectral,"pitch_cents_mae":cents,
            "voicing_error":float(np.mean(va!=vb)),"reference_voiced_frames":int(va.sum()),
            "matched_voiced_frames":int(mask.sum()),"generated_clip_fraction":float(np.mean(np.abs(b)>=0.999))}

def assess(run,step):
    """Pair current predictions with the corresponding immutable validation reference.
    Native DiffSinger logs gt_i only once per trainer, not at every validation.
    """
    import re
    samples=run.get("samples",{})
    if not isinstance(samples,dict):
        return []
    refs={}; predictions={}
    def paths(files):
        items=list(files.values()) if isinstance(files,dict) else files
        for item in items if isinstance(items,list) else []:
            if isinstance(item,dict):
                item=item.get("path")
            if not isinstance(item,str):
                continue
            p=Path(item)
            if not p.is_absolute():
                p=Path(run["dir"])/p
            match=re.fullmatch(r"(gt|diff)_(\d+)\.wav",p.name)
            if match:
                yield match[1],match[2],p
    history=[]
    for k,files in samples.items():
        try: n=int(k)
        except (ValueError,TypeError): continue
        if n<=int(step):
            history.append((n,files))
    for n,files in sorted(history,key=lambda x:x[0]):
        for kind,ident,p in paths(files):
            if kind=="gt" and p.is_file():
                refs[ident]=p
            elif kind=="diff" and n==int(step):
                predictions[ident]=p
    # Native validation metadata identifies the original recording, independently
    # of randomness in the vocoder-generated ground-truth waveform.
    meta_path=Path(run["dir"])/"binary"/"valid.meta"
    meta=None
    if meta_path.is_file():
        import pickle
        # This file is produced by the native binarizer in this managed run folder.
        with meta_path.open("rb") as stream:
            meta=pickle.load(stream)
    metrics=[]
    for ident,p in sorted(predictions.items(),key=lambda x:int(x[0])):
        if meta is not None:
            index=int(ident)
            name=meta["names"][index]; speaker=meta["spk_names"][index]
            candidates=[Path(d["raw_data_dir"])/"wavs"/(name+ext)
                        for d in run["spec"]["config"]["datasets"] if d["speaker"]==speaker
                        for ext in (".wav",".flac")]
            matches=list(dict.fromkeys(x for x in candidates if x.is_file()))
            if len(matches)!=1:
                raise ValueError("Cannot identify original validation audio: "+name)
            ref=matches[0]
        else:
            if ident not in refs:
                raise ValueError("Missing native ground truth for validation sample "+ident)
            ref=refs[ident]
        metrics.append({"sample":ident,"reference_path":str(ref),"generated_path":str(p),
                        "reference_hash":file_hash(ref),**evaluate_pair(ref,p)})
    return metrics

def choose(rows,kind):
    valid=[r for r in rows if r.get("status")=="done" and isinstance(r.get("val_loss"),(float,int)) and math.isfinite(r["val_loss"])]
    if not valid:
        return {"action":"inspect_failure","reason":"No successful trial with finite validation loss"}
    if kind=="diffsinger_acoustic":
        # Require the same actual holdout reference audio across candidates.
        eligible=[r for r in valid if r.get("audio")]
        if len(eligible)!=len(valid):
            return {"action":"collect_evaluation","reason":"Missing generated/ground-truth audio for at least one trial"}
        signatures={tuple(x["reference_hash"] for x in r["audio"]) for r in eligible}
        if len(signatures)!=1:
            return {"action":"collect_evaluation","reason":"Holdout audio differs between trials"}
        def means(r):
            a=r["audio"]
            pitch=[x["pitch_cents_mae"] for x in a if x["pitch_cents_mae"] is not None]
            # No voiced overlap is a failed pitch estimate, not a perfect score.
            missing=any(x["reference_voiced_frames"]>0 and x["matched_voiced_frames"]==0 for x in a)
            return [r["val_loss"],sum(x["mel_db_mae"] for x in a)/len(a),
                1200.0 if missing else sum(pitch)/len(pitch) if pitch else 0.0,
                sum(x["voicing_error"] for x in a)/len(a),sum(x["duration_error"] for x in a)/len(a),
                sum(x["generated_clip_fraction"] for x in a)/len(a)]
        # Relative ranks avoid adding incomparable units. Equal weights are explicit policy.
        vectors=[means(r) for r in eligible]
        def rank(i):
            return sum(sum(v[j]<vectors[i][j] for v in vectors) for j in range(len(vectors[i])))
        best=min(range(len(eligible)),key=lambda i:(rank(i),vectors[i][0],eligible[i]["index"]))
        return {"action":"select_candidate","index":eligible[best]["index"],"metrics":vectors[best],
                "objective":["validation_loss","mel_mae_db","pitch_mae_cents","voicing_error","duration_error","clip_fraction"],
                "policy":"Equal-weight ordinal ranks on identical holdout audio; not perceptual preference or target-style accuracy"}
    best=min(valid,key=lambda r:(r["val_loss"],r["index"]))
    return {"action":"select_candidate","index":best["index"],"validation_loss":best["val_loss"],
            "policy":"Same frozen validation split, native variance validation loss only"}

def tune(cfg,start=False):
    opts=cfg.get("tuning",{})
    root=work(cfg)
    spec=read(Path(opts["spec"]).expanduser().resolve())
    client=Toolkit(cfg)
    overlay=client.post("/training/overlay",spec)
    write(root/"tuning-overlay.json",overlay)
    # Explicit LR baseline must come from the inspected overlay or known config, not an LLM guess.
    lr=float(opts["baseline_lr"])
    steps=int(opts.get("steps",1000))
    factors=opts.get("lr_factors",[0.5,1.0,2.0])
    if not 1<=len(factors)<=8 or len(set(factors))!=len(factors) or not 10<=steps<=100000:
        raise ValueError("Invalid experiment budget")
    variants=candidates(spec,lr,factors)
    identity=digest({"spec":spec,"steps":steps,"factors":factors,"lr":lr})
    trial_root=root/"trials"/identity
    trial_root.mkdir(parents=True,exist_ok=True)
    for i,variant in enumerate(variants):
        variant["dir"]=str(trial_root/str(i))
        variant["name"]="trial-"+str(i)
        overrides=variant["config"]["overrides"]
        overrides["max_updates"]=steps
        overrides["val_check_interval"]=steps
        # Compare at the same step; early stopping would produce unequal budgets.
        variant["config"].pop("early_stopping",None)
    if not start:
        result={"status":"planned","variants":variants,"identity":identity}
        write(trial_root/"plan.json",result)
        return result
    if client.get("/training/features").get("recoverable_run_registration") is not True:
        raise RuntimeError("Toolkit strict recoverable registration is required")
    rows=[]
    for i,variant in enumerate(variants):
        key=digest(variant)
        uri="/training/registrations/"+key
        try:
            run=client.get(uri)
        except requests.HTTPError as e:
            if e.response.status_code!=404:
                raise
            write(trial_root/("submission-"+str(i)+".json"),{"key":key,"request":variant})
            run=client.post("/training/runs/register",variant,{"Idempotency-Key":key})
        row={"index":i,"id":run.get("id"),"status":run.get("status"),"step":run.get("step"),
             "val_loss":run.get("val_loss"),"error":run.get("error"),"error_kind":run.get("error_kind")}
        if row["status"]=="done":
            if row["step"]!=steps:
                row["status"]="unequal_budget"
            elif spec["kind"]=="diffsinger_acoustic":
                try:
                    row["audio"]=assess(run,steps)
                except Exception as e:
                    row["audio_error"]=str(e)
        rows.append(row)
        # At most one unfinished trial submitted at a time. Repeat command to advance.
        if row["status"] not in ("done","failed","stopped","unequal_budget"):
            break
    result={"trials":rows,"identity":identity}
    result["decision"]=choose(rows,spec["kind"]) if len(rows)==len(variants) and all(r["status"] in ("done","failed","stopped","unequal_budget") for r in rows) else {"action":"wait_for_active_trial"}
    if result["decision"]["action"]=="select_candidate":
        result["chosen_spec"]=variants[result["decision"]["index"]]
    write(trial_root/"result.json",result)
    return result

def decide(cfg,role,run):
    """Deterministic decision from actual failure, coverage, and measured training evidence."""
    selected=read(work(cfg)/"selection.json")["roles"][role]
    status=run.get("status")
    error_kind=str(run.get("error_kind") or "").lower()
    error=str(run.get("error") or "").lower()
    if status=="failed":
        if "oom" in error_kind or "out of memory" in error:
            return {"action":"reduce_batch_resume","reason":"Measured OOM; use native resource retry or reviewed smaller batch on compatible checkpoint"}
        if any(s in error for s in ("phoneme","dictionary","alignment","empty dataset","transcriptions")):
            return {"action":"repair_data","reason":"Dataset/label error reported by upstream","error":run.get("error")}
        if any(s in error for s in ("nan","nonfinite","non-finite","inf loss")):
            return {"action":"tune_learning_rate","reason":"Nonfinite training values; investigate data and precision before retry"}
        return {"action":"inspect_failure","error":run.get("error")}
    if status in ("queued","preparing","training","stopping"):
        return {"action":"continue_observing"}
    if status=="stopped":
        return {"action":"resume_existing","reason":"Run stopped; checkpoint continuity preferred"}
    if status!="done":
        return {"action":"inspect_status","status":status}
    gaps=[g for g in selected["coverage"] if g["missing_seconds"]>0]
    observed=selected.get("measured_coverage",{})
    phone_gaps=[g for g in observed.get("features",[]) if ":phone:" in g["feature"] and g["deficit"]>0]
    if gaps or phone_gaps:
        return {"action":"rebalance_data","style_deficits":gaps,"phoneme_deficits":phone_gaps}
    if not isinstance(run.get("val_loss"),(float,int)) or not math.isfinite(run["val_loss"]):
        return {"action":"collect_evaluation","reason":"No finite validation loss"}
    return {"action":"compare_trials","reason":"Coverage targets met; compare actual held-out loss/audio before choosing further training"}

def act(cfg,role,run,start=False):
    """Execute bounded safe actions; never restart failed training blindly."""
    decision=decide(cfg,role,run)
    if not start:
        return decision
    action=decision["action"]
    if action=="resume_existing":
        ident=run.get("id")
        if not ident:
            raise ValueError("Missing upstream run identity")
        # User explicitly authorized the action via --start.
        decision["result"]=Toolkit(cfg).post("/training/runs/"+quote(ident,safe="")+"/resume",{})
    elif action=="rebalance_data":
        from .select import select
        from .feedback import search_gaps
        decision["selection"]=select(cfg)["roles"][role]
        decision["discovery"]=search_gaps(cfg)
        decision["next"]="A changed corpus requires a new reviewed training run; do not resume incompatible binaries."
    elif action in ("compare_trials","tune_learning_rate") and cfg.get("tuning",{}).get("spec"):
        # Tuning creates fresh bounded trials, not arbitrary changes to an existing optimizer.
        decision["experiment"]=tune(cfg,True)
    elif action=="reduce_batch_resume":
        decision["next"]="Native resources.oom_retries handles batch reduction during a registered run. Exhausted retries require review; no unchanged blind retry."
    return decision
