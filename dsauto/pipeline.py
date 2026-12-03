"""User-approved corpus -> native labeling -> independent dataset delivery. No model training."""
import copy
import csv
import hashlib
import re
import shutil
from collections import defaultdict
from pathlib import Path

from .core import work, write, read, digest, file_hash
from .agent import plan
from .select import select
from .readiness import evaluate, prepared_readiness
from .mvt import Toolkit
from .data_jobs import job

RUNNING={"preparing","building"}
JOB_ACTIVE={"queued","running"}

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
    c["sources"]=[src for src in sources if src.get("speaker")==target]
    return c,target

def source_signature(sources):
    """The staged recordings and annotations are the frozen input to each preparation."""
    items=[]
    for s in sources:
        folder=Path(s["folder"])
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".wav",".flac",".txt",".lab",".csv",".ds",".textgrid",".json"):
                items.append([str(p),file_hash(p)])
    return digest({"sources":sources,"files":items})

def original_id(name):
    # mVocalToolkit preparation names: <original stem>-<relative-path hash>-<slice>.
    # Staging uses the original audio SHA-256 as its stem.
    m=re.fullmatch(r"([0-9a-f]{64})-[0-9a-f]{8}-[0-9]+(?:_[0-9]+)?",name)
    if not m:
        raise ValueError("Cannot establish original recording for prepared segment "+name)
    return m.group(1)

def freeze_split(result,validation_originals=3,original_ids=None):
    """Choose held-out originals and include every segment of those originals."""
    original_ids=original_ids or {}
    config=copy.deepcopy(result["spec"])
    for ds in config["datasets"]:
        folder=Path(ds["raw_data_dir"])/"wavs"
        groups=defaultdict(list)
        table=folder.parent/"transcriptions.csv"
        if table.is_file():
            with table.open(encoding="utf-8-sig",newline="") as stream:
                accepted={row["name"] for row in csv.DictReader(stream)}
        else:
            accepted=None
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in (".wav",".flac") and (accepted is None or p.stem in accepted):
                staged_id=original_id(p.stem)
                groups[original_ids.get(staged_id,staged_id)].append(p.stem)
        if len(groups)<2:
            raise ValueError("At least two independent prepared originals required per speaker/language")
        ordered=sorted(groups,key=lambda s:hashlib.sha256(s.encode()).hexdigest())
        count=min(max(1,validation_originals),max(1,len(ordered)//5),len(ordered)-1)
        ds["test_prefixes"]=sorted(n for g in ordered[:count] for n in groups[g])
    return config

def resolve_label_model(client,body):
    """Resolve the workflow-level auto alias against the native model catalog."""
    if body.get("label_mode")=="existing" or body.get("label_model") not in ("","auto",None):
        return body
    if body.get("label_mode","missing")=="missing":
        # The staged directory contains one audio per hash, with authoritative
        # source sidecars in the same directory. No WFL download/catalog lookup
        # is necessary if every recording already has timed labels.
        from .coverage import phones_for
        folder=Path(body["folder"])
        files=[p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".wav",".flac")]
        if files and all(phones_for(p) for p in files):
            return {**body,"label_mode":"existing","label_model":""}
    codes={body["language"],*body.get("extra_languages",[])}
    models=client.get("/models?engine=wfl_asr")
    candidates=[m for m in models if m.get("engine")=="wfl_asr" and codes<=set(m.get("languages") or [])]
    if len(codes)>1:
        candidates=[m for m in candidates if int((m.get("layout") or {}).get("generation",1))>=2 or m.get("id")=="wfl-multi13-v0.0.1"]
    candidates.sort(key=lambda m:(not m.get("installed"),"multi13" not in m["id"],m["id"]))
    if not candidates:
        raise ValueError("No WFL-ASR catalog model supports "+", ".join(sorted(codes)))
    return {**body,"label_model":candidates[0]["id"]}

# Defaults from the pinned mVocalToolkit phonemizer_profiles.json and
# default_profile() implementation. Never infer a profile for unsupported languages.
DEFAULT_PROFILES={"ru":"ru-hhskt","en":"en-arpa-plus","de":"de-marzipan",
                  "fr":"fr-millefeuille","ko":"ko-g2p","it":"it-openutau",
                  "es":"es-openutau","pt":"pt-openutau"}

def phonemizer_profiles(cfg):
    return {**{l:DEFAULT_PROFILES[l] for l in cfg["languages"] if l in DEFAULT_PROFILES},
            **cfg.get("workflow",{}).get("phonemizer_profiles",{})}

def prepare_body(cfg,src,out,role="joint"):
    w=cfg.get("workflow",{})
    p=dict(w.get("preparation",{}))
    if "segment_overrides" in src:
        p["segment_overrides"]=src["segment_overrides"]
    if w.get("refine_boundaries",False) and "refine" not in p and not p.get("segment_overrides"):
        p["refine"]={"model":"mrefiner-ru-v0.1.0","mode":"safe"}
    return {**p,"folder":src["folder"],"out_dir":str(out),"language":src["language"],
            "extra_languages":src.get("extra_languages",p.get("extra_languages",[])),
            "phonemizer_profiles":{lang:profile for lang,profile in phonemizer_profiles(cfg).items()
                                   if lang in {src["language"],*src.get("extra_languages",p.get("extra_languages",[]))}},
            "label_mode":p.get("label_mode","missing"),"label_model":p.get("label_model","auto"),
            "segment":p.get("segment",True),"max_length":p.get("max_length",15),"estimate_notes":role!="acoustic","write_ds":True,
            "f0_method":p.get("f0_method","auto"),"cache":"use"}


def requested_roles(cfg):
    roles=cfg.get("pipeline",{}).get("roles",["acoustic","variance","vocoder"])
    if not isinstance(roles,list) or not roles or any(r not in ("acoustic","variance","vocoder") for r in roles):
        raise ValueError("Choose acoustic, variance and/or vocoder dataset roles")
    return tuple(dict.fromkeys(roles))

def waveform_dataset(sources,folder,settings=None,restore_ids=(),original_ids=None):
    """Preserve original recordings, without selecting a vocoder or its sample format."""
    from .quality import native_signal
    from .audio_sr import options, Restorer
    opt=options(settings or {})
    restore_ids=set(restore_ids)
    original_ids=original_ids or {}
    restorer=None
    rows=[]
    folder.mkdir(parents=True,exist_ok=True)
    for src in sources:
        for p in sorted(Path(src["folder"]).rglob("*")):
            if p.suffix.lower() not in (".wav",".flac") or not p.is_file():
                continue
            h=file_hash(p)
            restoration=None
            original=None
            if h in restore_ids:
                if not opt["enabled"]:
                    raise ValueError("Approved restoration requires audio_sr.enabled")
                original=folder/"originals"/(h+p.suffix.lower())
                original.parent.mkdir(exist_ok=True)
                from .select import copy_checked
                copy_checked(p,original,h)
                dest=folder/"wavs"/(h+".wav")
                metadata=folder/"restoration"/(h+".json")
                if metadata.is_file() and dest.is_file():
                    saved=read(metadata)
                    if saved.get("original_sha256")==h and saved.get("sha256")==file_hash(dest):
                        restoration=saved
                if restoration is None:
                    if restorer is None: restorer=Restorer(opt)
                    restoration=restorer.restore(original,dest)
                    write(metadata,restoration)
            else:
                dest=folder/"wavs"/(h+p.suffix.lower())
                dest.parent.mkdir(exist_ok=True)
                from .select import copy_checked
                copy_checked(p,dest,h)
            row={"file":str(dest.relative_to(folder)),"sha256":file_hash(dest),"input_sha256":h,"original_sha256":original_ids.get(h,h),
                 "speaker":src["speaker"],"license":src.get("license",""),**native_signal(dest)}
            if restoration is not None:
                row.update(original_file=str(original.relative_to(folder)),restoration=restoration)
            rows.append(row)
    unique={r["original_sha256"]:r for r in rows}
    rows=list(unique.values())
    ordered=sorted(unique,key=lambda h:hashlib.sha256(h.encode()).hexdigest())
    held=set(ordered[:min(max(1,int((settings or {}).get("validation_originals",3))),max(1,len(ordered)//5),len(ordered)-1)]) if len(ordered)>1 else set()
    for row in rows:
        row["split"]="validation" if row["original_sha256"] in held else "train"
    report={"kind":"waveform_corpus","files":len(rows),"seconds":sum(r["seconds"] for r in rows),
            "recordings":rows,"restored_files":sum("restoration" in r for r in rows),
            "notes":"Original rates preserved except explicitly approved restored derivatives; generated high frequencies are not native recorded content. Original and restored copies share one split and are counted once. No vocoder model selected."}
    write(folder/"dataset.json",report)
    return report

def save(root,result):
    write(root/"data_pipeline_report.json",result)
    return result

def advance(cfg,start=False,refresh=False):
    root=work(cfg)
    if not cfg.get("sources"):
        return save(root,{"status":"needs_data","action":"Register authorized user-supplied recordings in sources; no external audio is collected."})
    c,target=target_config(cfg)
    root=work(c)
    state_path=root/"data_pipeline_state.json"
    roles=requested_roles(c)
    from .labels import label_plan
    label_plan(c,roles)
    # Distinct data-only state; old model-training journals remain untouched.
    identity_fields={"goal":c["goal"],"languages":c["languages"],"sources":c["sources"],
                     "budget_hours":c["budget_hours"],"selection":c["selection"],
                     "audio":c.get("audio",{}),"quality":c.get("quality",{}),"restoration":c.get("restoration",{}),"llm":c.get("llm",{}),"technique":c.get("technique",{}),
                     "workflow":c.get("workflow",{}),"readiness":c.get("readiness",{}),
                     "roles":roles,"pipeline":c.get("pipeline",{})}
    legacy_identity=digest(identity_fields)
    identity=digest({**identity_fields,"commercial":c.get("commercial",False),"mvt":c.get("mvt",{})})
    state=read(state_path) if state_path.exists() else None
    if state and state.get("started") and state.get("identity")==legacy_identity and identity!=legacy_identity:
        # Keep already-approved work from previous versions only if its original
        # full review configuration is unchanged. Do not change the snapshot path.
        review_path=root/"review.json"
        if review_path.is_file():
            review=read(review_path)
            if review.get("id")==state.get("approval_id") and review.get("config_key")==digest(c):
                state["identity"]=identity
                write(state_path,state)
    prior=read(root/"data_pipeline_report.json") if (root/"data_pipeline_report.json").exists() else {}
    if not start and state and state.get("started") and prior.get("status") in ("completed","needs_data_after_preparation","blocked_split","blocked_label_extraction","blocked_audio_sr","blocked_lyrics_alignment","blocked_preparation_model","blocked_preparation","blocked_empty_preparation","blocked_build","blocked_changed_sources"):
        state=None
    if state and state["identity"]!=identity and state.get("started"):
        prior=read(root/"data_pipeline_report.json") if (root/"data_pipeline_report.json").exists() else {}
        if prior.get("status") in ("completed","needs_data_after_preparation","blocked_split","blocked_label_extraction","blocked_audio_sr","blocked_lyrics_alignment","blocked_preparation_model","blocked_preparation","blocked_empty_preparation","blocked_build","blocked_changed_sources"):
            state=None
        else:
            return {"status":"blocked_changed_configuration","action":"Use a new work_dir for a changed active data preparation project"}
    if refresh and state and state.get("started"):
        prior=read(root/"data_pipeline_report.json") if (root/"data_pipeline_report.json").exists() else {}
        if prior.get("status") not in ("completed","needs_data_after_preparation","blocked_split","blocked_label_extraction","blocked_audio_sr","blocked_lyrics_alignment","blocked_preparation_model","blocked_preparation","blocked_empty_preparation","blocked_build","blocked_changed_sources"):
            return {"status":"blocked_active_refresh","action":"Use a new work_dir to replace the corpus of an active project"}
        state=None
    if not state or state["identity"]!=identity or not state.get("started"):
        from .conversation import record_review, approved_review
        if not start:
            # A fresh review invalidates prior approval even if an evaluator fails.
            (root/"approval.json").unlink(missing_ok=True)
            (root/"review.json").unlink(missing_ok=True)
            write(state_path,{"identity":identity,"started":False})
            plan(c,refresh)
            selection=select(c)
            evidence=read(root/"selection_evidence.json")
            if not evidence["records"] and evidence.get("errors"):
                return save(root,{"status":"blocked_audio_analysis","analysis_errors":evidence["errors"],"action":"Repair the failed analysis backend before judging corpus adequacy"})
            readiness=evaluate(c,selection,evidence,roles)
            readiness["model_diagnostics"]=copy.deepcopy(readiness["roles"])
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
                              "goal":item["goal"],"plan":item["plan"],"data_plan":item["data_plan"]})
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
               "selection":selection,"source_signatures":signatures,"approval_id":item["id"],
               "snapshot":digest({"identity":identity,"signatures":signatures,"approval_id":item["id"]})}
        write(state_path,state)
        prior=save(root,{"status":"started","snapshot":state["snapshot"]})
    elif not start:
        return read(root/"data_pipeline_report.json") if (root/"data_pipeline_report.json").exists() else {"status":"started"}
    if prior.get("status")=="completed" and prior.get("snapshot")==state.get("snapshot") and Path(prior["output"]).joinpath("manifest.json").is_file():
        return prior
    selection=state["selection"]
    original_ids={r["id"]:r["original_id"] for r in selection.get("restored_sources",[])}
    client=Toolkit(c)
    prepared={}
    job_root=root/"data_pipeline"/state.get("snapshot",identity)
    job_root.mkdir(parents=True,exist_ok=True)
    result={"target_speaker":target,"readiness":state["readiness"],"prepared":prepared,"snapshot":state["snapshot"]}
    def done(status,**extra):
        result.update(status=status,**extra)
        return save(root,result)
    for role in roles:
        # Every poll previously replayed the whole finished acoustic role,
        # including DS synchronization, before checking the running variance job.
        # Preserve the completed role summary from this exact approved snapshot.
        previous_role=(prior.get("prepared",{}).get(role,{})
                       if prior.get("snapshot")==state["snapshot"] else {})
        if previous_role.get("role_complete"):
            location=Path(previous_role["folder"]) if role=="vocoder" else Path(previous_role["config"])
            if location.exists():
                prepared[role]=previous_role
                continue
        sources=selection["workflow_sources"][role]
        role_root=job_root/role
        role_root.mkdir(exist_ok=True)
        # Check the snapshot before first preparation only; native jobs own their inputs.
        signature_path=role_root/"source_signature.json"
        if not signature_path.exists():
            if source_signature(sources)!=state["source_signatures"][role]:
                return done("blocked_changed_sources",role=role)
            write(signature_path,{"signature":state["source_signatures"][role]})
        if role=="vocoder":
            out=job_root/"datasets"/role
            from .model_policy import settings_for
            settings=settings_for(c,role)
            settings["validation_originals"]=c.get("readiness",{}).get("validation_originals",3)
            ids=[p["id"] for p in selection["roles"]["vocoder"]["selected"] if p.get("audio_sr")]
            try:
                data=waveform_dataset(sources,out,settings,ids,original_ids) if not (out/"dataset.json").exists() else read(out/"dataset.json")
                if any(not (out/r["file"]).is_file() for r in data["recordings"]):
                    data=waveform_dataset(sources,out,settings,ids,original_ids)
            except (ValueError,RuntimeError,OSError,ImportError) as exc:
                return done("blocked_audio_sr",role=role,reason=str(exc))
            prepared[role]={"files":data["files"],"seconds":data["seconds"],"folder":str(out),"restored_files":data.get("restored_files",0),"role_complete":True}
            continue
        ready_sources=[]
        preparation_reports=[]
        prepared[role]={"preparation_reports":preparation_reports}
        used_profiles={}
        for index,src in enumerate(sources):
            from .lyrics_alignment import align_source
            src,alignment=align_source(c,client,src,role_root/("lyrics-"+str(index)))
            if alignment is not None:
                if alignment["status"] in JOB_ACTIVE:
                    return done("preparing",role=role,source=index,stage="lyrics_alignment",job=alignment)
                return done("uncertain_native_job" if alignment["status"] in ("uncertain","paused") else "blocked_lyrics_alignment",role=role,source=index,job=alignment)
            out=role_root/("prepared-"+str(index))
            journal=role_root/("prepare-"+str(index)+".json")
            request_path=role_root/("prepare-"+str(index)+"-resolved.json")
            if request_path.exists():
                resolved=read(request_path)
                body=resolved["body"]
                journal=role_root/resolved["journal"]
                previous=read(journal) if journal.exists() else {}
                terminal=previous.get("terminal",{})
                # Keep successful or potentially active requests immutable.
                if previous.get("rejected") or terminal.get("status") in ("failed","cancelled"):
                    candidate=prepare_body(c,src,Path(body["out_dir"]),role)
                    if any(candidate.get(k)!=body.get(k) for k in ("phonemizer_profiles","extra_languages","segment")):
                        try:
                            candidate=resolve_label_model(client,candidate)
                        except ValueError as exc:
                            return done("blocked_preparation_model",role=role,source=index,reason=str(exc))
                        suffix=digest(candidate)[:12]
                        journal=role_root/("prepare-"+str(index)+"-"+suffix+".json")
                        candidate["out_dir"]=str(role_root/("prepared-"+str(index)+"-"+suffix))
                        body=candidate
                        write(request_path,{"body":body,"journal":journal.name})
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
                return done("uncertain_native_job" if response["status"] in ("uncertain","paused") else "blocked_preparation",role=role,source=index,job=response)
            res=response.get("result",{})
            preparation_reports.append({"source":index,"folder":res.get("out_dir"),"count":res.get("count",0),
                                        "problems":res.get("problems",[]),"conversions":res.get("conversions",[])})
            if not res.get("count"):
                # A rejected recording group need not discard valid material
                # from another group. Keep native findings for the final report.
                continue
            used_profiles.update(res.get("phonemizer_profiles",body.get("phonemizer_profiles",{})))
            ready_sources.append({"folder":res["out_dir"],"speaker":src["speaker"],"language":src["language"],
                                  "role":src["role"],"license":src.get("license","")})
        if not ready_sources:
            return done("blocked_empty_preparation",role=role,reason="No usable prepared recordings",preparation_reports=preparation_reports)
        w=c.get("workflow",{})
        body={"sources":ready_sources,"out_dir":str(job_root/"datasets"/role),
              "dictionaries":w.get("dictionaries",{}),"extra_phonemes":w.get("extra_phonemes",[]),
              "phonemizer_profiles":used_profiles,"validation_files":3}
        build_journal=role_root/"build.json"
        resolved_build=role_root/"build-resolved.json"
        if resolved_build.is_file():
            saved=read(resolved_build)
            build_journal=role_root/saved["journal"]
        if build_journal.exists():
            previous=read(build_journal)
            terminal=previous.get("terminal") or {}
            if previous.get("rejected") or terminal.get("status") in ("failed","cancelled"):
                if previous["request"]!=body:
                    # Only a definitively failed request can be changed. Native
                    # builder reuses identical output audio on the next attempt.
                    build_journal=role_root/("build-"+digest(body)[:12]+".json")
            else:
                body=previous["request"]
        write(resolved_build,{"journal":build_journal.name})
        response=job(client,build_journal,"/training/dataset/build",body)
        if response["status"] in JOB_ACTIVE:
            return done("building",role=role,job=response)
        if response["status"]!="done":
            return done("uncertain_native_job" if response["status"] in ("uncertain","paused") else "blocked_build",role=role,job=response)
        data=response["result"]
        readiness=prepared_readiness(c,data,role)
        readiness["preparation_reports"]=preparation_reports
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
        if readiness["status"]!="ready_for_dataset":
            return done("needs_data_after_preparation",role=role)
        config_path=role_root/"prepared-config.json"
        if not config_path.exists():
            try:
                native=freeze_split(data,int(c.get("readiness",{}).get("validation_originals",3)),original_ids)
            except ValueError as exc:
                return done("blocked_split",role=role,reason=str(exc))
            write(config_path,native)
        prepared[role]["config"]=str(config_path)
        from .labels import prepare_labels
        label_report=role_root/"label-report.json"
        try:
            labels=prepare_labels(c,role,read(config_path),sources,label_report,data)
        except Exception as exc:
            # Keep completed native preparation and builder outputs. A subsequent
            # run resumes this label stage without downloading or relabeling audio.
            return done("blocked_label_extraction",role=role,reason=str(exc),label_report=str(label_report))
        prepared[role]["labels"]=labels
        write(job_root/"datasets"/role/"label-report.json",labels)
        if labels["status"]!="complete":
            return done("needs_data_after_preparation",role=role,labels=labels,partial_output=str(job_root/"datasets"))
        prepared[role]["pitched_files"]=labels["pitched_recordings"]
        prepared[role]["pitched_seconds"]=labels["pitched_seconds"]
        if not labels["pitched_recordings"]:
            return done("needs_data_after_preparation",role=role,labels=labels,
                        reason="No voiced F0 usable by the native DiffSinger binarizer; raw recordings retained",
                        partial_output=str(job_root/"datasets"))
        prepared[role]["role_complete"]=True
    # Deliver only finished dataset directories and relative metadata.
    output=job_root/"datasets"
    manifest={"format":"dsauto-data-v1","goal":c["goal"],"languages":c["languages"],"roles":{}}
    for role in roles:
        entry=prepared[role]
        if role=="vocoder":
            manifest["roles"][role]={"folder":role,"report":role+"/dataset.json","files":entry["files"],"seconds":entry["seconds"]}
            continue
        native=read(entry["config"])
        # Only dataset metadata, no model presets or training commands.
        def relative(p):
            return Path(p).resolve().relative_to(output.resolve()).as_posix()
        data_config={"datasets":[{**d,"raw_data_dir":relative(d["raw_data_dir"])} for d in native["datasets"]],
                     "dictionaries":{lang:relative(path) for lang,path in native.get("dictionaries",{}).items()},
                     "phonemizer_profiles":native.get("phonemizer_profiles",{}),
                     "data_report":relative(native["data_report"]),
                     "optional_labels":entry["labels"]["optional"],
                     "label_report":role+"/label-report.json"}
        write(output/role/"dataset-config.json",data_config)
        # Native data report contains absolute source-machine paths; preserve the raw
        # report and add a portable dataset index alongside the final metadata.
        write(output/role/"data-index.json",{"datasets":data_config["datasets"],"dictionaries":data_config["dictionaries"],"files":entry["files"],"seconds":entry["seconds"],"phonemes":entry["phonemes"]})
        manifest["roles"][role]={"folder":role,"config":role+"/dataset-config.json","files":entry["files"],"seconds":entry["seconds"],"pitched_files":entry["pitched_files"],"pitched_seconds":entry["pitched_seconds"],"labels":entry["labels"]["optional"]}
    manifest["restored_sources"]=selection.get("restored_sources",[])
    write(output/"manifest.json",manifest)
    return done("completed",output=str(output),manifest=manifest)
