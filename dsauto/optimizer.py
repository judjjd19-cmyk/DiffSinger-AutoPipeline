"""Persistent sequential optimizer: native runs -> evaluation -> full training -> export."""
import copy
import math
import time
from pathlib import Path
from urllib.parse import quote
import requests
from .core import digest, file_hash, read, work, write
from .mvt import Toolkit
from .searchspace import propose, apply, final_spec, nested
from .experiments import assess
from .evaluation import evaluate_variance, style_features, style_distance

ACTIVE={"queued","preparing","training","stopping"}
HEADS=("dur","pitch","energy","breathiness","voicing","tension")

def get_retry(client,uri):
    for attempt in range(3):
        try:
            return client.get(uri)
        except (requests.ConnectionError,requests.Timeout):
            if attempt==2: raise
        except requests.HTTPError as exc:
            if exc.response.status_code not in (429,502,503,504) or attempt==2: raise
        time.sleep(2**attempt)

def register(client,spec,path):
    key=digest(spec)
    uri="/training/registrations/"+key
    try:
        return get_retry(client,uri)
    except requests.HTTPError as exc:
        if exc.response.status_code!=404: raise
    # Upstream provides idempotency for this exact immutable spec.
    if not path.exists():
        write(path,{"key":key,"request":spec})
    elif read(path)!={"key":key,"request":spec}:
        raise ValueError("Registration journal does not match request")
    return client.post("/training/runs/register",spec,{"Idempotency-Key":key})

def job(client,path,endpoint,body):
    # Render/export jobs are NOT covered by upstream run idempotency.
    if path.exists():
        state=read(path)
        if state["request"]!=body or state["endpoint"]!=endpoint:
            raise ValueError("Job request differs from journal")
        if state.get("terminal"):
            return state["terminal"]
        if not state.get("id"):
            # A lost reply may have queued the operation. Do not blindly duplicate it.
            return {"status":"uncertain","reason":"Inspect upstream job history and record its ID in the journal"}
        result=get_retry(client,"/jobs/"+quote(state["id"],safe=""))
    else:
        write(path,{"endpoint":endpoint,"request":body})
        result=client.post(endpoint,body)
        ident=result.get("id")
        if not ident:
            raise RuntimeError("No upstream job ID; submission retained as uncertain")
        write(path,{"endpoint":endpoint,"request":body,"id":ident})
    if result.get("status") in ("done","failed","cancelled"):
        state=read(path)
        state["terminal"]=result
        write(path,state)
    return result

def validate_spec(spec):
    if spec.get("kind") not in ("diffsinger_acoustic","diffsinger_variance"):
        raise ValueError("A prepared official DiffSinger acoustic/variance run spec is required")
    cfg=spec["config"]
    if cfg.get("finetune") or cfg.get("overrides",{}).get("finetune_enabled"):
        raise ValueError("Fresh training only; checkpoint compatibility needs separate review")
    datasets=cfg.get("datasets",[])
    if not datasets or any(not d.get("test_prefixes") for d in datasets):
        raise ValueError("Every dataset needs frozen recording-disjoint test_prefixes")

def corpus_signature(spec,cache_path):
    # Freeze actual prepared corpus bytes and dictionaries once per invocation.
    # Check on subsequent invocations before reusing trials or training.
    files=[]
    cached=read(cache_path) if cache_path.exists() else {}
    fresh={}
    def add(path):
        p=Path(path).resolve(); st=p.stat(); name=str(p)
        stamp=[st.st_size,st.st_mtime_ns,st.st_ctime_ns]
        old=cached.get(name,{})
        h=old["hash"] if old.get("stamp")==stamp else file_hash(p)
        fresh[name]={"stamp":stamp,"hash":h};files.append((name,h))
    for d in spec["config"]["datasets"]:
        root=Path(d["raw_data_dir"]).resolve()
        if not root.is_dir(): raise ValueError("Missing prepared dataset "+str(root))
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".wav",".flac",".csv",".lab",".ds",".txt",".json",".textgrid"):
                add(p)
    for p in spec["config"].get("dictionaries",{}).values():
        p=Path(p).resolve()
        if not p.is_file(): raise ValueError("Missing dictionary "+str(p))
        add(p)
    if not files: raise ValueError("Empty corpus")
    if fresh!=cached: write(cache_path,fresh)
    return digest(files)

def variance_case(opts,overlay):
    case=opts.get("variance_holdout")
    if not case:
        return None
    heads=case.get("heads") or [h for h in HEADS if overlay.get("predict_"+h)]
    if not heads or any(h not in HEADS or not overlay.get("predict_"+h) for h in heads):
        raise ValueError("Requested variance heads must be enabled in official config")
    ref=Path(case["reference_ds"]).resolve()
    inp=Path(case["input_ds"]).resolve()
    a,b=read(ref),read(inp)
    if not isinstance(a,list) or not isinstance(b,list) or len(a)!=len(b) or not a:
        raise ValueError("Holdout DS segment mismatch")
    # Predicted tracks must not be supplied as inference inputs.
    for x,y in zip(a,b):
        if x.get("ph_seq")!=y.get("ph_seq"):
            raise ValueError("Holdout phonemes differ")
        for h in heads:
            k={"dur":"ph_dur","pitch":"f0_seq"}.get(h,h)
            if k not in x or (k in y and y[k] not in ("",[],None)):
                raise ValueError("Provide reference "+k+" and omit it from prediction input")
    return {"reference":str(ref),"input":str(inp),"reference_hash":file_hash(ref),"input_hash":file_hash(inp),
            "heads":heads,"speaker":case.get("speaker"),"language":case.get("language")}

def rank(rows):
    if not rows: return []
    # Every candidate must have the same metric keys, including actual held-out evidence.
    keys=set(rows[0]["metrics"])
    if not keys or any(set(r["metrics"])!=keys for r in rows):
        raise ValueError("Candidate metric sets are not comparable")
    if any(not math.isfinite(v) for r in rows for v in r["metrics"].values()):
        raise ValueError("Nonfinite candidate metric")
    def score(r):
        return sum(sum(other["metrics"][k]<r["metrics"][k] for other in rows) for k in keys)
    return sorted(rows,key=lambda r:(score(r),r["metrics"]["val_loss"],r["index"]))

def acoustic_metrics(run,steps):
    data=assess(run,steps)
    if not data: raise ValueError("No native gt/diff validation WAV pairs at comparison step")
    mean=lambda k:sum(x[k] for x in data)/len(data)
    # Silence or poor pitch in a generated sample is a poor result, not an API
    # failure. Use the existing one-octave engineering penalty for missing overlap.
    pitch=[x["pitch_cents_mae"] if x["pitch_cents_mae"] is not None else 1200.0
           for x in data if x["reference_voiced_frames"]>0]
    metrics={"mel_db":mean("mel_db_mae"),"voicing":mean("voicing_error"),"length":mean("duration_error"),
             "clipping":mean("generated_clip_fraction")}
    if pitch: metrics["pitch_cents"]=sum(pitch)/len(pitch)
    # Style resemblance is measured on the same reference audio and generated validation WAVs.
    style=[style_distance(style_features(x["reference_path"]),style_features(x["generated_path"]))["distance"] for x in data]
    if all(v is not None for v in style):
        metrics["reference_style_distance"]=sum(style)/len(style)
    return metrics,[x["reference_hash"] for x in data]

def failure(run):
    msg=(str(run.get("error_kind") or "")+" "+str(run.get("error") or "")).lower()
    if any(x in msg for x in ("modulenotfounderror","importerror:","not a valid value for backend","undefined symbol","dll load failed")): return "runtime"
    if any(x in msg for x in ("out of memory","oom","cuda memory")): return "oom"
    if any(x in msg for x in ("nan","nonfinite","non-finite","inf loss")): return "nonfinite"
    if any(x in msg for x in ("phoneme","dictionary","alignment","transcriptions","empty dataset")): return "data"
    if any(x in msg for x in ("no space left","disk full","enospc")): return "disk"
    if any(x in msg for x in ("connection","timed out","download","temporary","502","503")): return "transient"
    return "unknown"

def recovery_spec(spec,reason,attempt,folder):
    # Never overwrite or resume incompatible binaries with changed settings.
    req=copy.deepcopy(spec)
    req["dir"]=str(folder);req["name"]=spec["name"]+"-recovery-"+str(attempt)
    cfg=req["config"];over=cfg.setdefault("overrides",{})
    cfg["binary_data_dir"]=str(folder/"binary")
    over.pop("binary_data_dir",None)
    if reason=="oom":
        for k,floor in (("max_batch_frames",1000),("max_batch_size",1)):
            base=over.get(k)
            if isinstance(base,int) and base>floor:
                over[k]=max(floor,base//2)
        resources=cfg.setdefault("resources",{})
        resources["auto_batch"]=True
        resources["memory_fraction"]=max(0.2,float(resources.get("memory_fraction",0.7))*0.75)
        resources["oom_retries"]=max(1,int(resources.get("oom_retries",3)))
    elif reason=="nonfinite":
        lr=nested(over,"optimizer_args.lr")
        if not isinstance(lr,(int,float)) or lr<=0: raise ValueError("Cannot reduce unresolved learning rate")
        over.setdefault("optimizer_args",{})["lr"]=lr*0.5
        over["pl_trainer_precision"]="32"
    else:
        raise ValueError("No safe fresh-run recovery for "+reason)
    return req

def resume_once(client,run,journal):
    # Non-idempotent resume: persist before call. A lost reply requires inspection.
    if journal.exists(): return {"status":"blocked","reason":"Resume already requested; inspect upstream state"}
    write(journal,{"run":run["id"]})
    return client.post("/training/runs/"+quote(run["id"],safe="")+"/resume",{})

def optimize(cfg,start=False):
    opts=cfg.get("optimization",{})
    root=work(cfg)
    spec=read(Path(opts["spec"]).expanduser().resolve())
    validate_spec(spec)
    client=Toolkit(cfg)
    base=copy.deepcopy(spec)
    base["config"].setdefault("preset",{})["goal"]="full"
    base["config"].get("overrides",{}).pop("lr",None)
    if base.get("device","auto")!="cpu":
        resources=base["config"].setdefault("resources",{})
        resources.setdefault("auto_batch",True)
        resources.setdefault("oom_retries",3)
        resources.setdefault("memory_fraction",0.7)
    resolved=client.post("/training/overlay",base)["overlay"]
    steps=int(opts.get("trial_steps",2000));budget=int(opts.get("trial_budget",10))
    if not 10<=steps<=100000: raise ValueError("Invalid trial_steps")
    points=propose(resolved,steps,budget,int(opts.get("seed",42)))
    case=variance_case(opts,resolved) if spec["kind"]=="diffsinger_variance" else None
    signature=corpus_signature(spec,root/"corpus-hashes.json")
    inputs={"spec":spec,"corpus":signature,"resolved":resolved,"steps":steps,"points":points,"case":case,
            "final_steps":opts.get("final_steps"),"export":opts.get("export",True)}
    legacy=digest({"version":2,**inputs})
    identity=digest({"version":3,**inputs})
    active_path=root/("optimization-active-"+spec["kind"]+".json")
    isolated=True
    if active_path.exists() and read(active_path)["identity"]==legacy:
        old_path=root/"optimization"/legacy/"report.json"
        previous=read(old_path) if old_path.exists() else {}
        trials=previous.get("trials",[])
        # Migrate only a completed failed attempt that never trained a single update.
        # Keep the old journal and files intact; do not change active or trained runs.
        if (start and previous.get("status") in ("blocked_no_valid_candidate","blocked_runtime") and trials
                and all(t.get("status")=="failed" and t.get("step")==0 for t in trials)
                and not previous.get("final")):
            write(active_path,{"identity":identity,"previous_failed_identity":legacy})
        else:
            identity=legacy;isolated=False
    folder=root/"optimization"/identity
    folder.mkdir(parents=True,exist_ok=True)
    variants=[apply(base,p,steps,folder/("trial-"+str(i)),"trial-"+str(i),isolated_binary=isolated) for i,p in enumerate(points)]
    report_path=folder/"report.json"
    if not start:
        result={"status":"planned","identity":identity,"points":points,"variants":variants,"variance_holdout":case}
        write(report_path,result);return result
    active_path=root/("optimization-active-"+spec["kind"]+".json")
    if active_path.exists() and read(active_path)["identity"]!=identity:
        raise ValueError("Corpus, native overlay or optimization settings changed; use a new work directory instead of silently mixing runs")
    if not active_path.exists(): write(active_path,{"identity":identity})
    if client.get("/training/features").get("recoverable_run_registration") is not True:
        raise RuntimeError("Strict recoverable registration required")
    rows=[]
    result={"identity":identity,"trials":rows,"status":"running"}
    def finish(status,**extra):
        result.update(status=status,**extra);write(report_path,result);return result
    for i,variant in enumerate(variants):
        # Verify all overridden values were actually resolved; do not train ignored keys.
        native=client.post("/training/overlay",variant)["overlay"]
        if any(nested(native,k)!=v for k,v in points[i].items()):
            rows.append({"index":i,"status":"unsupported_override"});continue
        run=register(client,variant,folder/("trial-"+str(i)+"-registration.json"))
        state=run.get("status")
        row={"index":i,"id":run.get("id"),"status":state,"step":run.get("step"),"error":run.get("error")}
        rows.append(row)
        if state in ACTIVE: return finish("training_trial",active_trial=i)
        if state=="stopped":
            row["resume"]=resume_once(client,run,folder/("trial-"+str(i)+"-resume.json"))
            return finish("blocked_resume" if row["resume"].get("status")=="blocked" else "resuming_trial",active_trial=i)
        if state!="done":
            row["failure_kind"]=failure(run)
            if row["failure_kind"] in ("runtime","disk","data"):
                return finish("blocked_corpus" if row["failure_kind"]=="data" else "blocked_runtime",reason=row["failure_kind"])
            continue
        val=run.get("val_loss")
        if run.get("step")!=steps or run.get("val_step")!=steps or not isinstance(val,(int,float)) or not math.isfinite(val):
            row["status"]="incomparable";continue
        cache=folder/("trial-"+str(i)+"-metrics.json")
        if cache.exists():
            row.update(read(cache));continue
        try:
            metrics={"val_loss":float(val)}
            if spec["kind"]=="diffsinger_acoustic":
                measured,refs=acoustic_metrics(run,steps)
                metrics.update(measured);row["references"]=refs
            elif case:
                body={"ds":case["input"],"step":steps,"seed":int(opts.get("seed",42)),
                      "predict":case["heads"],"spk":case["speaker"],"lang":case["language"]}
                render=job(client,folder/("trial-"+str(i)+"-render.json"),
                           "/training/runs/"+quote(run["id"],safe="")+"/render",body)
                if render["status"] in ("queued","running"): return finish("evaluating_trial",active_trial=i)
                if render["status"]!="done": return finish("blocked_evaluation",job=render,active_trial=i)
                outputs=[p for p in render.get("result",{}).get("files",[]) if str(p).lower().endswith(".ds")]
                if len(outputs)!=1: raise ValueError("Expected one predicted DS output")
                metrics.update({"variance_"+k:v for k,v in evaluate_variance(case["reference"],outputs[0],case["heads"]).items()})
                row["references"]=[case["reference_hash"]]
            row["metrics"]=metrics
            write(cache,{k:row[k] for k in ("metrics","references") if k in row})
        except (OSError,ValueError,KeyError) as exc:
            row["status"]="evaluation_failed";row["evaluation_error"]=str(exc)
    eligible=[r for r in rows if r["status"]=="done" and "metrics" in r]
    if not eligible: return finish("blocked_no_valid_candidate")
    if len(eligible)<len([r for r in rows if r["status"] in ("done","evaluation_failed","incomparable")]):
        return finish("blocked_incomplete_evaluation")
    if len({tuple(r.get("references",[])) for r in eligible})!=1:
        return finish("blocked_holdout_mismatch")
    try:
        ranked=rank(eligible)
    except ValueError as exc:
        return finish("blocked_incomparable_metrics",reason=str(exc))
    result["ranking"]=[r["index"] for r in ranked]
    winner=ranked[0]["index"];result["winner"]=winner
    result["variance_evaluation"]="heldout_prediction_and_loss" if case else "native_loss_only" if spec["kind"]=="diffsinger_variance" else None
    # Start a fresh full-budget run using the best tested parameters, not short-run optimizer state.
    final=final_spec(base,points[winner],folder/"final",opts.get("final_steps"),resolved.get("val_check_interval"),isolated_binary=isolated)
    attempts=max(0,min(3,int(opts.get("recovery_attempts",2))))
    for attempt in range(attempts+1):
        native=client.post("/training/overlay",final)["overlay"]
        run=register(client,final,folder/("final-"+str(attempt)+"-registration.json"))
        result["final"]={"id":run.get("id"),"status":run.get("status"),"attempt":attempt,
                         "step":run.get("step"),"max_updates":native.get("max_updates"),"error":run.get("error")}
        state=run.get("status")
        if state in ACTIVE: return finish("training_final")
        if state=="stopped":
            result["resume"]=resume_once(client,run,folder/("final-"+str(attempt)+"-resume.json"))
            return finish("blocked_resume" if result["resume"].get("status")=="blocked" else "resuming_final")
        if state=="done":
            if not isinstance(run.get("val_loss"),(float,int)) or not math.isfinite(run["val_loss"]):
                return finish("blocked_final_nonfinite_loss")
            step=run.get("best_val_step") or run.get("step")
            if type(step) is not int or step<=0: return finish("blocked_no_export_checkpoint")
            eval_path=folder/("final-"+str(attempt)+"-evaluation.json")
            if eval_path.exists():
                result["final_evaluation"]=read(eval_path)
            else:
                try:
                    if spec["kind"]=="diffsinger_acoustic":
                        measured,refs=acoustic_metrics(run,step)
                        if refs!=ranked[0].get("references"):
                            return finish("blocked_final_holdout_mismatch")
                        result["final_evaluation"]={"metrics":measured,"references":refs,"step":step}
                    elif case:
                        body={"ds":case["input"],"step":step,"seed":int(opts.get("seed",42)),"predict":case["heads"],"spk":case["speaker"],"lang":case["language"]}
                        render=job(client,folder/("final-"+str(attempt)+"-render.json"),"/training/runs/"+quote(run["id"],safe="")+"/render",body)
                        if render["status"] in ("queued","running"): return finish("evaluating_final",job=render)
                        if render["status"]!="done": return finish("blocked_final_evaluation",job=render)
                        outputs=[p for p in render.get("result",{}).get("files",[]) if str(p).lower().endswith(".ds")]
                        if len(outputs)!=1: raise ValueError("Expected one predicted DS output")
                        result["final_evaluation"]={"metrics":evaluate_variance(case["reference"],outputs[0],case["heads"]),"step":step}
                    else:
                        result["final_evaluation"]={"metrics":{"val_loss":run.get("best_val_loss") or run["val_loss"]},"step":step,"scope":"native_loss_only"}
                    write(eval_path,result["final_evaluation"])
                except (ValueError,OSError,KeyError) as exc:
                    return finish("blocked_final_evaluation",reason=str(exc))
            if not opts.get("export",True): return finish("trained")
            export=job(client,folder/("final-"+str(attempt)+"-export.json"),
                       "/training/runs/"+quote(run["id"],safe="")+"/export",{"step":step})
            if export["status"] in ("queued","running"): return finish("exporting",export=export)
            return finish("completed" if export["status"]=="done" else "blocked_export",export=export)
        reason=failure(run)
        result["final"]["failure_kind"]=reason
        if reason=="transient":
            result["resume"]=resume_once(client,run,folder/("final-"+str(attempt)+"-resume.json"))
            return finish("blocked_resume" if result["resume"].get("status")=="blocked" else "retrying_final")
        if reason not in ("oom","nonfinite") or attempt>=attempts:
            return finish("blocked_recovery",reason=reason)
        final=recovery_spec(final,reason,attempt+1,folder/("final-recovery-"+str(attempt+1)))
    return finish("blocked_recovery")
