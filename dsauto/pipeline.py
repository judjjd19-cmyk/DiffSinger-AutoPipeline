"""User-supplied corpus -> readiness -> native preparation -> optimization -> voicebank."""
import copy
import hashlib
import re
from collections import defaultdict
from pathlib import Path

from .core import work, write, read, digest, file_hash
from .agent import plan
from .select import select
from .readiness import evaluate, prepared_readiness
from .mvt import Toolkit
from .optimizer import job, optimize
from .strategy import strategy, merge_settings
from .model_policy import apply_expression
from .vocoder_pipeline import mode as vocoder_mode, advance_vocoder

RUNNING={"preparing","building","optimizing","assembling","training_vocoder","exporting_vocoder"}
JOB_ACTIVE={"queued","running"}
OPT_ACTIVE={"training_trial","resuming_trial","evaluating_trial","training_final",
            "resuming_final","retrying_final","evaluating_final","exporting"}

def target_config(cfg):
    c=copy.deepcopy(cfg)
    sources=c.get("sources",[])
    speakers={x["speaker"] for x in sources if x.get("speaker")}
    target=c.get("target_speaker")
    if not target and len(speakers)==1:
        target=next(iter(speakers))
    if not target or target not in speakers:
        raise ValueError("Register supplied recordings and specify target_speaker when several speakers are present")
    # No automatic voice conversion or indiscriminate mixing of different target voices.
    c["selection"]={**c.get("selection",{}),"target_speaker":target,
                    "require_clean_vocal":True,"pcm_only":True}
    return c,target

def source_signature(sources):
    """The staged recordings and annotations are the frozen input to each preparation."""
    items=[]
    for s in sources:
        folder=Path(s["folder"])
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".wav",".flac",".txt",".lab",".csv",".ds",".textgrid"):
                items.append([str(p),file_hash(p)])
    return digest({"sources":sources,"files":items})

def original_id(name):
    # mVocalToolkit preparation names: <original stem>-<relative-path hash>-<slice>.
    # Staging uses the original audio SHA-256 as its stem.
    m=re.fullmatch(r"([0-9a-f]{64})-[0-9a-f]{8}-[0-9]+(?:_[0-9]+)?",name)
    if not m:
        raise ValueError("Cannot establish original recording for prepared segment "+name)
    return m.group(1)

def freeze_split(result,validation_originals=3):
    """Choose held-out originals and include every segment of those originals."""
    config=copy.deepcopy(result["spec"])
    for ds in config["datasets"]:
        folder=Path(ds["raw_data_dir"])/"wavs"
        groups=defaultdict(list)
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in (".wav",".flac"):
                groups[original_id(p.stem)].append(p.stem)
        if len(groups)<2:
            raise ValueError("At least two independent prepared originals required per speaker/language")
        ordered=sorted(groups,key=lambda s:hashlib.sha256(s.encode()).hexdigest())
        count=min(validation_originals,max(1,len(ordered)//5),len(ordered)-1)
        ds["test_prefixes"]=sorted(n for g in ordered[:count] for n in groups[g])
    return config

def resolve_label_model(client,body):
    """Resolve the workflow-level auto alias against the native model catalog."""
    if body.get("label_mode")=="existing" or body.get("label_model") not in ("","auto",None):
        return body
    codes={body["language"],*body.get("extra_languages",[])}
    models=client.get("/models?engine=wfl_asr")
    candidates=[m for m in models if m.get("engine")=="wfl_asr" and codes<=set(m.get("languages") or [])]
    if len(codes)>1:
        candidates=[m for m in candidates if int((m.get("layout") or {}).get("generation",1))>=2 or m.get("id")=="wfl-multi13-v0.0.1"]
    candidates.sort(key=lambda m:(not m.get("installed"),"multi13" not in m["id"],m["id"]))
    if not candidates:
        raise ValueError("No WFL-ASR catalog model supports "+", ".join(sorted(codes)))
    return {**body,"label_model":candidates[0]["id"]}

def prepare_body(cfg,src,out,role="joint"):
    w=cfg.get("workflow",{})
    p=w.get("preparation",{})
    return {**p,"folder":src["folder"],"out_dir":str(out),"language":src["language"],
            "extra_languages":[l for l in cfg["languages"] if l!=src["language"]],
            "phonemizer_profiles":w.get("phonemizer_profiles",{}),
            "label_mode":p.get("label_mode","missing"),"label_model":p.get("label_model","auto"),
            "segment":True,"max_length":p.get("max_length",15),"estimate_notes":role!="acoustic","write_ds":True,
            "f0_method":p.get("f0_method","auto"),"cache":"use"}


def automatic_variance_holdout(client,spec,folder):
    """Create a native inference case from an actual held-out original's DS."""
    overlay=client.post("/training/overlay",spec)["overlay"]
    heads=[h for h in ("dur","pitch","energy","breathiness","voicing","tension") if overlay.get("predict_"+h)]
    if not heads:
        return None,"No enabled variance heads"
    for dataset in spec["config"]["datasets"]:
        root=Path(dataset["raw_data_dir"])
        for name in dataset["test_prefixes"]:
            path=root/"ds"/(name+".ds")
            if not path.is_file(): continue
            try:
                ref=read(path)
                if not isinstance(ref,list) or not ref: continue
                valid=True
                for seg in ref:
                    if not all(seg.get(k) for k in ("ph_seq","ph_num","note_seq","note_dur","note_slur")):
                        valid=False;break
                    for h in heads:
                        field={"dur":"ph_dur","pitch":"f0_seq"}.get(h,h)
                        if not seg.get(field):
                            valid=False;break
                        if h!="dur" and not seg.get("f0_timestep" if h=="pitch" else h+"_timestep"):
                            valid=False;break
                if not valid: continue
                inp=copy.deepcopy(ref)
                for seg in inp:
                    for h in heads:
                        seg.pop({"dur":"ph_dur","pitch":"f0_seq"}.get(h,h),None)
                dest=folder/"variance-holdout-input.ds"
                if not dest.exists() or read(dest)!=inp:
                    write(dest,inp)
                return {"reference_ds":str(path),"input_ds":str(dest),"heads":heads,
                        "speaker":dataset["speaker"],"language":dataset["language"]},None
            except (ValueError,OSError,TypeError):
                continue
    return None,"No held-out DS contains the enabled prediction targets and required score inputs"

def export_folder(report):
    export=report.get("export",{}).get("result",{})
    path=export.get("out_dir")
    if not path or not (Path(path)/"dsconfig.yaml").is_file():
        raise ValueError("Native export did not return a usable DiffSinger component folder")
    return str(Path(path).resolve())

def save(root,result):
    write(root/"pipeline_report.json",result)
    return result

def advance(cfg,start=False,refresh=False):
    root=work(cfg)
    if not cfg.get("sources"):
        return save(root,{"status":"needs_data","action":"Register authorized user-supplied recordings in sources; no external audio is collected."})
    c,target=target_config(cfg)
    root=work(c)
    state_path=root/"pipeline_state.json"
    opt=copy.deepcopy(c.get("optimization",{}))
    roles=("joint",) if c.get("pipeline",{}).get("shared_corpus",True) else ("acoustic","variance")
    # Keep analysis/preparation independent from training budget choices.
    identity=digest({"goal":c["goal"],"languages":c["languages"],"sources":c["sources"],
                     "budget_hours":c["budget_hours"],"selection":c["selection"],
                     "audio":c.get("audio",{}),"quality":c.get("quality",{}),"llm":c.get("llm",{}),"technique":c.get("technique",{}),
                     "workflow":c.get("workflow",{}),"readiness":c.get("readiness",{}),
                     "optimization":opt,"strategy":c.get("strategy",{}),"roles":roles,"pipeline":c.get("pipeline",{})})
    state=read(state_path) if state_path.exists() else None
    if state and state["identity"]!=identity and state.get("started"):
        prior=read(root/"pipeline_report.json") if (root/"pipeline_report.json").exists() else {}
        if prior.get("status") in ("needs_data_after_preparation","blocked_split"):
            state=None
        else:
            return {"status":"blocked_changed_configuration","action":"Use a new work_dir for a changed active training project"}
    if refresh and state and state.get("started"):
        prior=read(root/"pipeline_report.json") if (root/"pipeline_report.json").exists() else {}
        if prior.get("status") not in ("needs_data_after_preparation","blocked_split"):
            return {"status":"blocked_active_refresh","action":"Use a new work_dir to replace the corpus of an active project"}
        state=None
    if not state or state["identity"]!=identity or not state.get("started"):
        from .conversation import record_review, approved_review
        if not start:
            # A fresh review invalidates prior approval even if an evaluator fails.
            (root/"approval.json").unlink(missing_ok=True)
            (root/"review.json").unlink(missing_ok=True)
            write(state_path,{"identity":identity,"started":False})
            plan(c,False)
            selection=select(c)
            evidence=read(root/"selection_evidence.json")
            if not evidence["records"] and evidence.get("errors"):
                return save(root,{"status":"blocked_audio_analysis","analysis_errors":evidence["errors"],"action":"Repair the failed analysis backend before judging corpus adequacy"})
            readiness=evaluate(c,selection,evidence,roles)
            readiness["model_diagnostics"]=evaluate(c,selection,evidence,("acoustic","variance","vocoder"))["roles"]
            write(root/"data_readiness.json",readiness)
            quality=read(root/"quality_report.json")
            required=[name for name,flag in (("singmos",c.get("quality",{}).get("require_singmos",True)),("speaker",c.get("quality",{}).get("require_speaker",True))) if flag]
            unavailable=[name for name in required if quality["models"].get(name)=="disabled" or (isinstance(quality["models"].get(name),dict) and quality["models"][name]["total"]>0 and quality["models"][name]["scored"]==0)]
            if unavailable:
                return save(root,{"status":"blocked_quality_backend","models":unavailable,"quality_errors":quality["errors"],"action":"Install or repair the configured specialist evaluators; do not acquire new audio solely because evaluation failed"})
            item=record_review(c,selection,readiness,roles)
            readiness=item["readiness"]
            return save(root,{"status":readiness["status"],
                              "target_speaker":target,"readiness":readiness,"review_id":item["id"],
                              "goal":item["goal"],"plan":item["plan"],"training_plan":item["training"]})
        try:
            item=approved_review(c)
        except (ValueError,FileNotFoundError) as exc:
            return {"status":"awaiting_approval","reason":str(exc),"action":"Review, then explicitly approve the review_id before starting"}
        selection=item["selection"]
        write(root/"selection.json",selection)
        readiness=item["readiness"]
        signatures=item["source_signatures"]
        # Use the exact reviewed corpus, not a new LLM proposal or selection.
        state={"identity":identity,"started":True,"roles":list(roles),"readiness":readiness,
               "selection":selection,"source_signatures":signatures,"approval_id":item["id"],"approved_training":item["training"],
               "snapshot":digest({"identity":identity,"signatures":signatures,"approval_id":item["id"]})}
        write(state_path,state)
    elif not start:
        return read(root/"pipeline_report.json") if (root/"pipeline_report.json").exists() else {"status":"started"}
    selection=state["selection"]
    client=Toolkit(c)
    prepared={}
    job_root=root/"pipeline"/state.get("snapshot",identity)
    job_root.mkdir(parents=True,exist_ok=True)
    result={"target_speaker":target,"readiness":state["readiness"],"prepared":prepared,"training":{}}
    def done(status,**extra):
        result.update(status=status,**extra)
        return save(root,result)
    prior=read(root/"pipeline_report.json") if (root/"pipeline_report.json").exists() else {}
    if prior.get("status") in ("blocked_component_compatibility","assembling","blocked_assembly","blocked_bank_lint","completed"):
        exports=prior.get("training",{})
        if all(exports.get(k,{}).get("status")=="completed" for k in ("acoustic","variance")):
            folders=[exports[k].get("export",{}).get("result",{}).get("out_dir") for k in ("acoustic","variance")]
            if all(p and Path(p).resolve().is_relative_to(job_root.resolve()) for p in folders):
                if prior["status"]=="completed":
                    return prior
                return assemble_exports(c,root,job_root,
                    {**result,"prepared":prior.get("prepared",{}),"training":exports},client)
    for role in roles:
        sources=selection["workflow_sources"][role]
        role_root=job_root/role
        role_root.mkdir(exist_ok=True)
        # Check the snapshot before first preparation only; native jobs own their inputs.
        signature_path=role_root/"source_signature.json"
        if not signature_path.exists():
            if source_signature(sources)!=state["source_signatures"][role]:
                return done("blocked_changed_sources",role=role)
            write(signature_path,{"signature":state["source_signatures"][role]})
        ready_sources=[]
        for index,src in enumerate(sources):
            out=role_root/("prepared-"+str(index))
            journal=role_root/("prepare-"+str(index)+".json")
            request_path=role_root/("prepare-"+str(index)+"-resolved.json")
            if request_path.exists():
                resolved=read(request_path)
                body=resolved["body"]
                journal=role_root/resolved["journal"]
            else:
                previous=read(journal) if journal.exists() else None
                # Retain submitted and successful jobs exactly as recorded. A failed
                # old request may be replaced only when its resolved request changes.
                terminal=(previous or {}).get("terminal",{})
                if previous and terminal.get("status") not in ("failed","cancelled"):
                    body=previous["request"]
                else:
                    try:
                        body=resolve_label_model(client,prepare_body(c,src,out,role))
                    except ValueError as exc:
                        return done("blocked_preparation_model",role=role,source=index,reason=str(exc))
                    if previous and previous["request"]!=body:
                        suffix=digest(body)[:12]
                        journal=role_root/("prepare-"+str(index)+"-"+suffix+".json")
                        body["out_dir"]=str(role_root/("prepared-"+str(index)+"-"+suffix))
                write(request_path,{"body":body,"journal":journal.name})
            response=job(client,journal,"/training/dataset/prepare",body)
            if response["status"] in JOB_ACTIVE:
                return done("preparing",role=role,source=index,job=response)
            if response["status"]!="done":
                return done("blocked_preparation",role=role,source=index,job=response)
            res=response.get("result",{})
            if not res.get("count"):
                return done("blocked_empty_preparation",role=role,source=index,job=response)
            ready_sources.append({"folder":res["out_dir"],"speaker":src["speaker"],"language":src["language"],
                                  "role":src["role"],"license":src.get("license","")})
        w=c.get("workflow",{})
        body={"sources":ready_sources,"out_dir":str(role_root/"dataset"),
              "dictionaries":w.get("dictionaries",{}),"extra_phonemes":w.get("extra_phonemes",[]),
              "phonemizer_profiles":w.get("phonemizer_profiles",{}),"validation_files":3}
        response=job(client,role_root/"build.json","/training/dataset/build",body)
        if response["status"] in JOB_ACTIVE:
            return done("building",role=role,job=response)
        if response["status"]!="done":
            return done("blocked_build",role=role,job=response)
        data=response["result"]
        readiness=prepared_readiness(c,data)
        # Recheck duration retained by native preparation and builder; excluded material cannot count.
        selected_entry=selection["roles"][role]
        ratio=float(c.get("readiness",{}).get("min_goal_fraction",0.8))
        actual_seconds=float(data.get("seconds") or 0)
        selected_seconds=sum(x["seconds"] for x in selected_entry["selected"])
        readiness["retained_fraction"]=actual_seconds/max(selected_seconds,1)
        if actual_seconds+0.01 < selected_seconds*ratio:
            readiness["blockers"].append({"code":"lost_prepared_audio","selected_seconds":selected_seconds,"prepared_seconds":actual_seconds,"action":"Inspect excluded labels/recordings and add or repair source material"})
            readiness["status"]="needs_data"
        prepared[role]=readiness
        write(role_root/"prepared_readiness.json",readiness)
        if readiness["status"]!="ready_for_trial":
            return done("needs_data_after_preparation",role=role)
        config_path=role_root/"prepared-config.json"
        if not config_path.exists():
            try:
                native=freeze_split(data,int(c.get("readiness",{}).get("validation_originals",3)))
            except ValueError as exc:
                return done("blocked_split",role=role,reason=str(exc))
            write(config_path,native)
        prepared[role]["config"]=str(config_path)
    # Native checked assembly requires variance to cover acoustic phonemes.
    # Report real missing symbols before expensive training of independent corpora.
    if "joint" not in roles:
        ac_phones=prepared["acoustic"].get("phonemes",{})
        va_phones=prepared["variance"].get("phonemes",{})
        missing={lang:sorted(set(phones)-set(va_phones.get(lang,[]))) for lang,phones in ac_phones.items()}
        missing={lang:phones for lang,phones in missing.items() if phones}
        if missing:
            return done("needs_data_after_preparation",role="variance",missing_acoustic_phones=missing)
    # Both roles must pass their preparation gate before training starts.
    if vocoder_mode(c)=="train":
        approved=state.get("approved_training",{}).get("vocoder_review")
        if not approved or approved.get("status")!="ready":
            return done("blocked_vocoder",reason="The independent vocoder corpus and license require an approved review")
        v=advance_vocoder(client,approved,job_root/"vocoder")
        result["training"]["vocoder"]=v
        if v["status"]!="completed":
            return done(v["status"],model="vocoder")
    for model_role in ("acoustic","variance"):
        role="joint" if "joint" in roles else model_role
        native=read(prepared[role]["config"])
        model_root=job_root/model_role/"training"
        model_root.mkdir(parents=True,exist_ok=True)
        spec_path=model_root/"spec.json"
        if not spec_path.exists():
            policy=strategy(c,role) if c.get("strategy",{}).get("enabled",True) else None
            w=c.get("workflow",{})
            overrides=merge_settings(w.get("training",{}),policy["settings"]) if policy else w.get("training",{})
            overrides=merge_settings(w.get(model_role+"_settings",{}),overrides)
            # Only allowed training settings; managed dataset/dictionary/paths cannot be replaced.
            for k in ("datasets","dictionaries","data_report","phonemizer_profiles","dataset_review","prepare_only","finetune"):
                overrides.pop(k,None)
            native.update(overrides)
            native=apply_expression(c,model_role,native)
            if model_role=="acoustic" and result["training"].get("vocoder",{}).get("status")=="completed":
                # The native export retains its generator checkpoint alongside the ONNX.
                ckpt=Path(result["training"]["vocoder"]["folder"])/"model.ckpt"
                if ckpt.is_file():
                    native["assets"]={**native.get("assets",{}),"vocoder":str(ckpt)}
            native.setdefault("preset",{})["goal"]="full"
            spec={"kind":"diffsinger_"+model_role,"device":policy["hardware"]["device"] if policy else w.get("device","auto"),
                  "config":native}
            write(spec_path,spec)
        sub=copy.deepcopy(c)
        sub["work_dir"]=str(model_root)
        sub["optimization"]={**opt,"spec":str(spec_path),"export":True}
        if model_role=="variance" and not sub["optimization"].get("variance_holdout"):
            holdout,reason=automatic_variance_holdout(client,read(spec_path),model_root)
            if holdout:
                sub["optimization"]["variance_holdout"]=holdout
            else:
                prepared[role]["variance_holdout_warning"]=reason
                if c.get("readiness",{}).get("require_variance_render",False):
                    return done("blocked_variance_holdout",reason=reason)
        report=optimize(sub,True)
        result["training"][model_role]=report
        if report["status"] in OPT_ACTIVE:
            return done("optimizing",model=model_role,optimizer_status=report["status"])
        if report["status"]!="completed":
            return done("blocked_training",model=model_role,optimizer_status=report["status"])
    return assemble_exports(c,root,job_root,result,client)


def assemble_exports(c,root,job_root,result,client):
    def done(status,**extra):
        result.update(status=status,**extra)
        return save(root,result)
    try:
        ac=export_folder(result["training"]["acoustic"])
        va=export_folder(result["training"]["variance"])
    except ValueError as exc:
        return done("blocked_export",reason=str(exc))
    if not client.get("/training/features").get("voicebank_component_check"):
        return done("blocked_assembly",reason="Toolkit lacks checked component assembly")
    bank={"name":c.get("workflow",{}).get("name","voice"),"out_dir":str(job_root/"voicebank"),
          "acoustic":ac,"variance":[va],"default_language":c["languages"][0],
          "phonemizer_profiles":c.get("workflow",{}).get("phonemizer_profiles",{}),
          "licenses":sorted({s["license_evidence"] for s in c["sources"] if s.get("license_evidence")}),
          "overwrite":False}
    # A compatible pretrained/custom vocoder is used; independent training stays optional.
    if result["training"].get("vocoder",{}).get("status")=="completed":
        bank["vocoder"]=result["training"]["vocoder"]["folder"]
    elif c.get("pipeline",{}).get("vocoder_export"):
        bank["vocoder"]=c["pipeline"]["vocoder_export"]
    assembly_journal=job_root/"assembly.json"
    if assembly_journal.exists():
        body=read(assembly_journal)["request"]
        if body["assembly"]!=bank:
            return done("blocked_changed_assembly")
    else:
        review=client.post("/training/voicebank/check",bank)
        write(job_root/"assembly_review.json",review)
        if not review.get("ok"):
            return done("blocked_component_compatibility",review=review)
        body={"assembly":bank,"review_token":review["review_token"]}
    response=job(client,assembly_journal,"/training/voicebank/checked",body)
    if response["status"] in JOB_ACTIVE:
        return done("assembling",job=response)
    if response["status"]!="done":
        return done("blocked_assembly",job=response)
    bank_result=response.get("result",{})
    errors=[p for p in bank_result.get("problems",[]) if p.get("severity","error")=="error"]
    if errors:
        return done("blocked_bank_lint",problems=errors)
    return done("completed",voicebank=bank_result,output=bank_result["dir"],
                quality_scope="Native held-out evaluation, not a guarantee of perceptual quality or target-style accuracy")
