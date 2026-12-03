"""Readiness decision from supplied recordings, not invented dataset ratings."""
from collections import Counter
from .core import work, read, write
from .model_policy import settings_for

def evaluate(cfg,selection,evidence,roles):
    policy=cfg.get("readiness",{})
    ratio=float(policy.get("min_goal_fraction",0.8))
    min_files=int(policy.get("min_recordings_per_language",4))
    if not 0<ratio<=1 or min_files<2:
        raise ValueError("Invalid readiness policy")
    by_id={r["id"]:r for r in evidence["records"]}
    reports={}
    for role in roles:
        entry=selection["roles"][role]
        selected=[by_id[p["id"]] for p in entry["selected"]]
        counts=Counter(r["language"] for r in selected)
        durations=Counter()
        for r in selected: durations[r["language"]]+=r["seconds"]
        missing=[];warnings=[]
        for lang in (cfg["languages"] if role!="vocoder" else []):
            if counts[lang]<min_files:
                missing.append({"code":"recording_count","language":lang,"additional_recordings":min_files-counts[lang],
                                "action":"Supply distinct clean recordings, not duplicate excerpts"})
        if role=="vocoder" and len(selected)<2:
            missing.append({"code":"recording_count","language":"all","additional_recordings":2-len(selected),"action":"Supply distinct original recordings for an independent split"})
        for g in entry["coverage"]:
            floor=g["target_seconds"]*ratio
            if g["selected_seconds"]+0.01<floor:
                missing.append({"code":"style_duration","language":g["language"],"group":g["group"],
                                "description":g["description"],"selected_seconds":g["selected_seconds"],
                                "target_seconds":g["target_seconds"],"additional_seconds_to_policy":floor-g["selected_seconds"],
                                "action":"Supply more clean original waveform recordings" if role=="vocoder" else "Supply more suitable recordings for this goal; CLAP assignment is approximate"})
        measured=entry.get("measured_coverage",{})
        expected=settings_for(cfg,role).get("target_phones",{})
        observed={v["feature"]:v for v in measured.get("features",[])}
        unknown=any(":phone:" in k for k in observed)==False or measured.get("labeled_seconds",0)<sum(durations.values())
        for lang,phones in (expected.items() if role!="vocoder" else []):
            for phone in phones:
                key=lang+":phone:"+phone
                v=observed.get(key,{})
                if v.get("selected",0)<v.get("target",10):
                    warnings.append({"code":"phone_pending_preparation" if unknown else "rare_phone",
                                     "language":lang,"phone":phone,"observed":v.get("selected",0),
                                     "action":"Reassess after automatic alignment; provide pronunciations containing this phone if absent"})
        if unknown and role!="vocoder":
            warnings.append({"code":"unlabeled_data","action":"Run automatic labeling before training; absence of source labels is not a data deficit"})
        if role!="vocoder" and selection.get("technique",{}).get("status")!="validated":
            warnings.append({"code":"approximate_style","action":"Style grouping is audio-text similarity, not verified technique recognition"})
        quality_reviews=[{"path":r["path"],"flags":r.get("quality",{}).get("review",[]),"lyrics_cer":r.get("quality",{}).get("lyrics_cer")} for r in selected if r.get("quality",{}).get("review") or r.get("quality",{}).get("lyrics_cer") is not None]
        if quality_reviews:
            warnings.append({"code":"source_quality_review","recordings":quality_reviews,"action":"Review flagged low-tail naturalness/voice similarity or lyrics disagreement; these are not definitive defects"})
        if not selected:
            missing.append({"code":"no_eligible_audio","action":"Provide authorized clean WAV/FLAC target-speaker recordings for this role"})
        reports[role]={"status":"needs_data" if missing else "ready_for_preparation",
                       "recordings":len(selected),"seconds":sum(durations.values()),
                       "seconds_by_language":dict(durations),"recordings_by_language":dict(counts),
                       "needs":missing,"warnings":warnings,"goal_coverage":entry["coverage"],
                       "measured_coverage":measured}
    rejected=[]
    used={p["id"] for role in roles for p in selection["roles"][role]["selected"]}
    for r in evidence["records"]:
        if r["id"] in used: continue
        reasons=list(r.get("quality",{}).get("exclusion_reasons",[]))
        if not r.get("clean_vocal"): reasons.append("not_declared_clean_vocal")
        if r.get("quality",{}).get("native_rms",r["rms"])<=float(cfg.get("selection",{}).get("min_rms",.0001)): reasons.append("very_low_signal")
        if r.get("quality",{}).get("native_clip_fraction",r["near_clip_fraction"])>float(cfg.get("selection",{}).get("max_clip_fraction",.03)): reasons.append("clipping")
        if cfg.get("selection",{}).get("target_speaker")!=r.get("speaker"): reasons.append("different_speaker")
        if not reasons: reasons.append("not_selected_within_goal_budget_or_role")
        rejected.append({"path":r["path"],"id":r["id"],"reasons":reasons})
    return {"status":"needs_data" if any(x["needs"] for x in reports.values()) else "ready_for_preparation",
            "roles":reports,"analysis_errors":evidence.get("errors",[]),"not_selected":rejected,"quality_report":"quality_report.json",
            "policy":{"min_goal_fraction":ratio,"min_recordings_per_language":min_files,
                      "note":"Configurable preparation gate, not a scientifically proven universal minimum or quality guarantee."}}

def prepared_readiness(cfg,result,role=None):
    problems=result.get("problems",[])
    blockers=[p for p in problems if p.get("severity")=="error" and not p.get("excluded")]
    warnings=[p for p in problems if p not in blockers]
    phones=result.get("phonemes",{})
    for lang in cfg["languages"]:
        if not phones.get(lang):
            blockers.append({"code":"no_phones","language":lang})
    policy=settings_for(cfg,role) if role else cfg.get("selection",{})
    for lang,expected in policy.get("target_phones",{}).items():
        absent=sorted(set(expected)-set(phones.get(lang,[])))
        if absent:
            blockers.append({"code":"missing_target_phones","language":lang,"phones":absent,
                             "action":"Supply recordings with the missing phonemes or correct the target dictionary"})
    speakers=result.get("speakers",[])
    for lang in cfg["languages"]:
        if not any(s["language"]==lang and s.get("files",0)>=2 for s in speakers):
            blockers.append({"code":"prepared_language_missing","language":lang})
    # Official MakeDiffSinger guidance: cover dictionary phonemes and supplement very rare phones (<20).
    # Count only actual prepared labels; never use an LLM to guess missing pronunciations.
    from collections import Counter
    import csv
    from pathlib import Path
    counts={}
    specials=Counter()
    for s in speakers:
        path=Path(s.get("raw_data_dir",""))/"transcriptions.csv"
        if not s.get("raw_data_dir") or not path.is_file(): continue
        with path.open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                for phone in row.get("ph_seq","").split():
                    if phone in ("SP","AP"):
                        specials[phone]+=1
                        continue
                    if phone=="<PAD>": continue
                    lang,symbol=phone.split("/",1) if "/" in phone else (s["language"],phone)
                    counts.setdefault(lang,Counter())[symbol]+=1
    # The pinned native DiffSinger phoneme dictionary includes AP and SP even
    # when neither is in the lexical dictionary. They require real timed labels.
    absent_specials=[p for p in ("AP","SP") if not specials[p]]
    if absent_specials:
        blockers.append({"code":"missing_native_special_phones","phones":absent_specials,
                         "action":"Supply real breath/pause intervals with corresponding AP/SP labels; do not relabel voiced audio."})
    for lang,path in result.get("dictionaries",{}).items():
        dp=Path(path)
        if not dp.is_file(): continue
        inventory=set()
        for line in dp.read_text(encoding="utf-8-sig").splitlines():
            parts=line.split("\t",1)
            if len(parts)==2: inventory.update(parts[1].split())
        inventory-=set(("SP","AP","<PAD>"))
        missing=sorted(p for p in inventory if counts.get(lang,{}).get(p,0)==0)
        rare={p:counts[lang][p] for p in inventory if 0<counts.get(lang,{}).get(p,0)<20}
        if missing: blockers.append({"code":"dictionary_phone_missing","language":lang,"phones":missing,"action":"Add words/syllables containing these phones or correct the intended dictionary"})
        if rare: warnings.append({"code":"rare_dictionary_phone","language":lang,"counts":rare,"action":"Official MakeDiffSinger recommends adding recordings for very rare phonemes (e.g. <20 occurrences)"})
    return {"status":"needs_data" if blockers else "ready_for_dataset","blockers":blockers,"warnings":warnings,
            "seconds":result.get("seconds"),"files":result.get("files"),"phonemes":phones}
