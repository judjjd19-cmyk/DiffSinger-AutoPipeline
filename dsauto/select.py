import csv
from collections import Counter
import shutil
from pathlib import Path
from .core import digest, work, write, read, file_hash, current_plan
from .audio import scan, analyze
from .coverage import enrich, inventory, gain, summary
from .model_policy import settings_for, groups_for, role_records, extra_rank

def signal_rms(r):
    return r.get("quality",{}).get("native_rms",r.get("rms",0))

def signal_clipping(r):
    return r.get("quality",{}).get("native_clip_fraction",r.get("near_clip_fraction",0))

def eligible_pool(records,role,settings):
    required = {"acoustic","variance"} if role == "joint" else {role}
    # Signal filters reject clear unusable recordings only. No invented MOS.
    pool = [r for r in records if required <= set(r["roles"]) and r["seconds"]>0
            and signal_rms(r)>float(settings.get("min_rms",0.0001))
            and signal_clipping(r)<=float(settings.get("max_clip_fraction",0.03))
            and (not settings.get("require_clean_vocal",False) or r.get("clean_vocal"))
            and (not settings.get("target_speaker") or r.get("speaker")==settings["target_speaker"])
            and (not settings.get("pcm_only",False) or Path(r["path"]).suffix.lower() in (".wav",".flac"))
            and not r.get("quality",{}).get("exclusion_reasons")]
    if role == "vocoder":
        pool = [r for r in pool if r["clean_vocal"] and Path(r["path"]).suffix.lower() in (".wav",".flac")]
    return pool

def allocate(records,groups,exclusions,role,settings):
    pool=eligible_pool(records,role,settings)
    if role=="vocoder":
        # Vocoders learn waveform reconstruction, not language or lyric categories.
        available, targets = inventory(pool)
        target=sum(g["target_seconds"] for g in groups)
        counts=Counter(); picked=[]; total=0.0
        remaining=list(pool)
        def score(r):
            q=r.get("quality",{})
            quality=max(0,min(1,(q.get("singmos_mean",1)-1)/4))
            return (float(settings.get("quality_weight",.50))*quality
                    +float(settings.get("coverage_weight",.40))*gain(r,counts,targets)
                    +extra_rank(r,role,settings)
                    -float(settings.get("quality_review_penalty",.1))*len(q.get("review",[]))
                    -.05*max(0,r["seconds"]-(target-total))/max(1,target-total))
        while remaining and (total<target or len(picked)<2):
            r=max(remaining,key=lambda r:(not r.get("quality",{}).get("audio_sr_candidate",False),score(r),r["id"]))
            remaining.remove(r)
            counts.update(r.get("coverage_features",{}))
            total+=r["seconds"]
            picked.append({"group":"waveform","id":r["id"],"seconds":r["seconds"],
                           "similarity":None,"exclusion_margin":None,"audio_sr":r.get("quality",{}).get("audio_sr_candidate",False),"original_sample_rate":r.get("quality",{}).get("sample_rate")})
        return picked,[{"group":"waveform","language":"all","description":"Clean native-rate waveform and measured pitch/level coverage",
                        "target_seconds":target,"allocated_target_seconds":target,"selected_seconds":total,
                        "missing_seconds":max(0,target-total)}]
    available, feature_targets = inventory(pool,settings.get('target_phones'))
    feature_counts = Counter()
    targets = {g["id"]:g["target_seconds"] for g in groups}
    totals = dict.fromkeys(targets,0.0)
    # Preserve original requested quotas for reporting; adapt only the usable allocation.
    original_targets = dict(targets)
    if settings.get("adapt_quotas",True):
        from .coverage import adapt_targets
        targets = adapt_targets(pool,groups,targets,feature_targets,settings)
    used = set()
    picked = []
    language_counts=Counter()
    minimum=int(settings.get("min_recordings_per_language",4))
    # Round robin by most underfilled relative target; avoid duplicate allocation.
    while True:
        choice = None
        for g in sorted(groups,key=lambda g:(totals[g["id"]]/targets[g["id"]] if targets[g["id"]] else 1,g["id"])):
            gid = g["id"]
            # Duration alone can be satisfied by one long file. Meet the existing
            # independent-recording requirement with available eligible audio.
            if totals[gid]>=targets[gid] and language_counts[g["language"]]>=minimum:
                continue
            remaining = max(0,targets[gid]-totals[gid])
            candidates = []
            for r in pool:
                if r["id"] in used or r["language"] != g["language"]:
                    continue
                score = r["scores"][g["audio_description"]]
                # Exclusions are soft comparative evidence; not a reliable detector.
                neg = max((r["scores"][x] for x in exclusions),default=-1)
                margin = score-neg
                if settings.get("min_similarity") is not None and score<float(settings["min_similarity"]):
                    continue
                if settings.get("min_exclusion_margin") is not None and margin<float(settings["min_exclusion_margin"]):
                    continue
                # Whole recording selection may overshoot; prefer duration fitting the budget.
                rank = score - float(settings.get("exclusion_penalty",0.25))*max(0,neg-score) - 0.05*max(0,r["seconds"]-remaining)/max(remaining,1)
                rank += float(settings.get('coverage_weight',0.35))*gain(r,feature_counts,feature_targets)
                rank += extra_rank(r,role,settings)
                if g["id"] in r.get("technique_scores",{}):
                    rank += float(settings.get("technique_weight",0.35))*r["technique_scores"][g["id"]]
                q=r.get("quality",{})
                if "singmos_mean" in q:
                    rank += float(settings.get("quality_weight",0.15))*max(0,min(1,(q["singmos_mean"]-1)/4))
                if q.get("review"):
                    rank -= float(settings.get("quality_review_penalty",0.10))*len(q["review"])
                candidates.append((rank,r["id"],r,score,margin))
            if candidates:
                _,_,r,score,margin = max(candidates,key=lambda x:(x[0],x[1]))
                choice = (gid,r,score,margin)
                break
        if choice is None:
            break
        gid,r,score,margin = choice
        used.add(r["id"])
        language_counts[r["language"]]+=1
        feature_counts.update(r.get('coverage_features',{}))
        totals[gid]+=r["seconds"]
        picked.append({"group":gid,"id":r["id"],"seconds":r["seconds"],"similarity":score,"exclusion_margin":margin})
    coverage = [{"group":g["id"],"language":g["language"],"description":g["audio_description"],
                 "target_seconds":original_targets[g["id"]],"allocated_target_seconds":targets[g["id"]],"selected_seconds":totals[g["id"]],
                 "missing_seconds":max(0,original_targets[g["id"]]-totals[g["id"]])} for g in groups]
    return picked,coverage

def copy_checked(src,dst,expected=None):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file() and file_hash(dst)==(expected or file_hash(src)):
        return
    tmp = dst.with_name(dst.name+".tmp")
    shutil.copy2(src,tmp)
    if expected and file_hash(tmp)!=expected:
        tmp.unlink(missing_ok=True)
        raise ValueError("Source changed while copying: "+str(src))
    tmp.replace(dst)

def stage(cfg,role,picked,records):
    lookup = {r["id"]:r for r in records}
    root = work(cfg)/"selected"/role
    # Snapshot includes selected recordings and relevant annotation bytes.
    selected = []
    for item in picked:
        r = lookup[item["id"]]
        label_source=r.get("label_source",r["path"])
        p=Path(label_source) if label_source else None
        lyrics=Path(r.get("lyrics_source",r["path"])).with_suffix(".txt")
        sidecars=[lyrics] if lyrics.is_file() else []
        if p is None and sidecars:
            from .coverage import interval_phones
            if interval_phones(lyrics):
                sidecars=[]  # An invalidated timing track is not trusted plain lyrics.
        if p is not None:
            sidecars += [p.with_suffix(ext) for ext in (".lab",".TextGrid",".textgrid",".ds",".json")]
            sidecars += [base/d/p.with_suffix(ext).name for base in (p.parent,p.parent.parent) for d,ext in (("htk",".lab"),("textgrid",".TextGrid"),("ds",".ds"),("labels",".json"))]
        sidecars = list(dict.fromkeys(s for s in sidecars if s.is_file()))
        if role=="vocoder":
            sidecars=[]
        csvs = [] if role=="vocoder" or p is None else [p.parent/"transcriptions.csv",p.parent.parent/"transcriptions.csv"]
        csvs = list(dict.fromkeys(s for s in csvs if s.is_file()))
        selected.append((r,sidecars,csvs))
    key = digest([{"id":r["id"],"speaker":r["speaker"],"language":r["language"],"clean":r["clean_vocal"],"license":r["license_evidence"],
                   "source":r["source"],"extra_languages":r.get("extra_languages",[]),"sidecars":[(str(s),file_hash(s)) for s in sidecars+csvs]} for r,sidecars,csvs in selected])
    root = root/key
    manifest = root/"manifest.json"
    groups = {}
    manual=cfg.get("workflow",{}).get("preparation",{}).get("segment_overrides",{}) if role!="vocoder" else {}
    for r,sidecars,csvs in selected:
        p = Path(r["path"])
        label_source=Path(r.get("label_source") or r["path"])
        group = digest([r["speaker"],r["language"],r["source"],r["clean_vocal"],r["license_evidence"],r.get("extra_languages",[])])[:20]
        folder = root/group
        entry = groups.setdefault(group,{"folder":folder,"speaker":r["speaker"],"language":r["language"],"extra_languages":r.get("extra_languages",[]),"csv":[],"clean":r["clean_vocal"],"license":r["license_evidence"]})
        new_name = r["id"]
        # Keep original audio format; upstream handles conversion.
        dest = folder/(new_name+p.suffix.lower())
        copy_checked(p,dest,r["id"])
        if manual:
            original=Path(r.get("original_path",r["path"]))
            relative=original.relative_to(Path(r["source"])).as_posix()
            cut=manual.get(relative,manual.get(dest.name))
            if cut is not None:
                if r.get("label_source",r["path"]) is None:
                    raise ValueError("Manual cuts require unchanged timed labels: "+str(original))
                entry.setdefault("segment_overrides",{})[dest.name]=cut
        by_suffix={}
        for side in sidecars:
            suffix=side.suffix.lower()
            if suffix in by_suffix and file_hash(by_suffix[suffix])!=file_hash(side):
                raise ValueError("Conflicting source annotations: "+str(p))
            by_suffix[suffix]=side
        for suffix,side in by_suffix.items():
            target=folder/(new_name+(".TextGrid" if suffix==".textgrid" else suffix))
            copy_checked(side,target)
        from .coverage import timed_row
        matched = []
        for cs in csvs:
            with cs.open(encoding="utf-8-sig",newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("name")==label_source.stem and timed_row(row):
                        matched.append({**row,"name":new_name})
        if matched:
            if any(x!=matched[0] for x in matched):
                raise ValueError("Conflicting CSV annotations: "+str(p))
            entry["csv"].append(matched[0])
    sources = []
    for entry in groups.values():
        if entry["csv"]:
            rows = entry["csv"]
            fields = list(dict.fromkeys(k for row in rows for k in row))
            with (entry["folder"]/"transcriptions.csv").open("w",encoding="utf-8",newline="") as f:
                w = csv.DictWriter(f,fieldnames=fields)
                w.writeheader();w.writerows(rows)
        source = {"folder":str(entry["folder"]),"speaker":entry["speaker"],"language":entry["language"],"extra_languages":entry["extra_languages"],"role":"main","license":entry["license"]}
        if manual:
            source["segment_overrides"]=entry.get("segment_overrides",{})
        if role == "vocoder":
            source = {"folder":source["folder"],"speaker":source["speaker"],"license":entry["license"]}
        sources.append(source)
    write(manifest,sources)
    return sources

def select(cfg):
    plan = current_plan(cfg)
    from .restoration import process
    sources,restoration_errors=process(cfg,scan(cfg))
    records,errors = analyze(cfg,plan,sources)
    errors=restoration_errors+errors
    from .quality import assess
    records,quality_report=assess(cfg,records)
    records = enrich(records)
    from .technique import annotated_scores
    records,technique_report=annotated_scores(cfg,plan,records)
    write(work(cfg)/"selection_evidence.json",{"records":records,"errors":errors})
    report = {"plan_key":plan["key"],"analysis_errors":errors,"technique":technique_report,"quality":quality_report["models"],"roles":{},"workflow_sources":{}}
    for role in dict.fromkeys(cfg.get("pipeline",{}).get("roles",["acoustic","variance","vocoder"])):
        settings=settings_for(cfg,role)
        settings["min_recordings_per_language"]=cfg.get("readiness",{}).get("min_recordings_per_language",4)
        role_rows=role_records(records,role,settings)
        picked,coverage = allocate(role_rows,groups_for(cfg,plan,role),plan["exclusions"],role,settings)
        eligible=eligible_pool(role_rows,role,settings)
        avail, ft = inventory(eligible,None if role=="vocoder" else settings.get("target_phones"))
        report["roles"][role] = {"selected":picked,"coverage":coverage,"measured_coverage":summary(role_rows,picked,ft,avail),"policy":{k:settings[k] for k in ("coverage_weight","quality_weight","technique_weight","speaker_weight","pitch_weight")}}
        report["workflow_sources"][role] = stage(cfg,role,picked,records)
    used={p["id"] for r in report["roles"].values() for p in r["selected"]}
    report["restored_sources"]=[{"id":r["id"],"original_id":r["original_id"],"original_sample_rate":r["original_sample_rate"],"history":r["restoration_history"]} for r in records if r["id"] in used and "original_id" in r]
    write(work(cfg)/"selection.json",report)
    return report
