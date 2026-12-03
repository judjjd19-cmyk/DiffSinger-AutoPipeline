"""DiffSinger raw dataset labels only, using pinned upstream feature extractors."""
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from .core import read, write, work

REVISION="ba031f6f2f969373b49a926cf8b007e9ae48834f"
UPSTREAM="https://github.com/openvpi/DiffSinger.git"
CURVES=("energy","breathiness","voicing","tension")
OPTIONAL=(*CURVES,"note_glide")
BASE={"acoustic":["ph_seq","ph_dur","f0_seq","f0_timestep"],
      "variance":["ph_seq","ph_dur","ph_num","note_seq","note_dur","f0_seq","f0_timestep"]}

def requested(cfg,role):
    raw=cfg.get("workflow",{}).get("optional_labels",{})
    if not isinstance(raw,dict) or set(raw)-{"acoustic","variance"}:
        raise ValueError("optional_labels must map acoustic/variance to arrays")
    values=raw.get(role,[])
    if not isinstance(values,list) or any(x not in OPTIONAL for x in values):
        raise ValueError("Unsupported DiffSinger label")
    if role=="acoustic" and "note_glide" in values:
        raise ValueError("note_glide is a variance score annotation")
    return [x for x in OPTIONAL if x in values]

def label_plan(cfg,roles):
    return {r:{"required":BASE[r],"optional":requested(cfg,r)} for r in roles if r in BASE}

def upstream(cfg):
    # Only download source code, never weights or start a training task.
    root=work(cfg)/"upstream"/("DiffSinger-"+REVISION)
    if root.exists():
        try:
            head=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
            if head==REVISION:
                return root
        except (OSError,subprocess.CalledProcessError):
            pass
    root.mkdir(parents=True,exist_ok=True)
    subprocess.run(["git","-C",str(root),"init"],check=True)
    subprocess.run(["git","-C",str(root),"fetch","--depth","1",UPSTREAM,REVISION],check=True)
    subprocess.run(["git","-C",str(root),"checkout","--detach","FETCH_HEAD"],check=True)
    return root

def numeric(s):
    return [float(x) for x in str(s).split()]

def same_durations(a,b):
    # CSV serialization can change "0.1" to "0.100" without changing timing.
    try:
        return numeric(a)==numeric(b)
    except (TypeError,ValueError):
        return False

def valid_curve(row,key):
    try:
        values=numeric(row[key]);dt=float(row[key+"_timestep"])
        return bool(values) and math.isfinite(dt) and dt>0 and all(math.isfinite(v) for v in values)
    except (KeyError,TypeError,ValueError):
        return False

def note_glide_for(row,source):
    """Reuse a supplied score marking only when the note sequence and timing match."""
    if isinstance(source,dict):
        entries=[source]
    elif source and source.is_file():
        entries=read(source)
    else:
        return None
    if isinstance(entries,dict): entries=[entries]
    if not isinstance(entries,list): return None
    notes=str(row.get("note_seq","")).split()
    durations=numeric(row.get("note_dur",""))
    if not notes or len(notes)!=len(durations): return None
    matches=[]
    for seg in entries:
        source_notes=str(seg.get("note_seq","")).split()
        source_durations=numeric(seg.get("note_dur",""))
        glides=str(seg.get("note_glide","")).split()
        if len(source_notes)!=len(source_durations) or len(glides)!=len(source_notes): continue
        if any(g not in ("none","up","down") for g in glides): continue
        for i in range(len(source_notes)-len(notes)+1):
            if source_notes[i:i+len(notes)]==notes and all(abs(x-y)<=.002 for x,y in zip(source_durations[i:i+len(notes)],durations)):
                matches.append(glides[i:i+len(notes)])
    if matches and all(x==matches[0] for x in matches):
        return " ".join(matches[0])
    return None

def reconcile_ds(native,data):
    """Restore DS metadata lost in the native builder, using the same prepared waveform.
    The final CSV is authoritative for phoneme/score fields; F0 remains a measured curve.
    """
    by_target={str(Path(r["prepared"]).resolve()):Path(r["file"]) for r in data.get("recordings",[])
               if r.get("prepared") and r.get("file")}
    fields=("ph_seq","ph_dur","ph_num","note_seq","note_dur","note_slur","note_glide")
    for dataset in native["datasets"]:
        folder=Path(dataset["raw_data_dir"])
        with (folder/"transcriptions.csv").open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                name=row["name"]
                dest=folder/"ds"/(name+".ds")
                if dest.is_file():
                    continue
                target=next((folder/"wavs"/(name+ext) for ext in (".wav",".flac")
                             if (folder/"wavs"/(name+ext)).is_file()),None)
                if target is None:
                    continue
                audio=by_target.get(str(target.resolve()))
                if audio is None or not audio.is_file():
                    continue
                candidates=(audio.parent.parent/"ds"/(audio.stem+".ds"),audio.with_suffix(".ds"))
                source=next((p for p in candidates if p.is_file()),None)
                if source is None:
                    continue
                entries=read(source)
                if not isinstance(entries,list) or len(entries)!=1:
                    continue
                old=entries[0]
                try:
                    f0=numeric(old["f0_seq"]);dt=float(old["f0_timestep"])
                    if not f0 or any(not math.isfinite(v) or v<0 for v in f0) or not math.isfinite(dt) or dt<=0:
                        continue
                except (ValueError,TypeError,KeyError):
                    continue
                # The builder copied exactly this waveform. Retain F0 independent
                # of the canonical phoneme spelling, not stale score boundaries.
                from .core import file_hash
                if file_hash(audio)!=file_hash(target):
                    continue
                new={"offset":0.0,"text":row.get("word_seq",""),
                     "f0_seq":old["f0_seq"],"f0_timestep":old["f0_timestep"]}
                new.update({k:row[k] for k in fields if row.get(k)})
                write(dest,[new])

def prepare_labels(cfg,role,native,sources,report_path,data=None):
    if data is not None:
        reconcile_ds(native,data)
    fields=requested(cfg,role)
    by_original={}
    source_csv={}
    if "note_glide" in fields:
        for src in sources:
            for p in Path(src["folder"]).glob("*.ds"):
                by_original[p.stem]=str(p)
            table=Path(src["folder"])/"transcriptions.csv"
            if table.is_file():
                with table.open(encoding="utf-8-sig",newline="") as stream:
                    for row in csv.DictReader(stream):
                        if row.get("note_glide"):
                            source_csv[row["name"]]=row
    hashes={str(Path(r["prepared"]).resolve()):r.get("sha256") for r in (data or {}).get("recordings",[]) if r.get("prepared")}
    tasks=[]
    for dataset in native["datasets"]:
        folder=Path(dataset["raw_data_dir"])
        with (folder/"transcriptions.csv").open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                name=row["name"]
                audio=next((folder/"wavs"/(name+ext) for ext in (".wav",".flac") if (folder/"wavs"/(name+ext)).is_file()),None)
                tasks.append({"name":name,"audio":str(audio) if audio else None,
                              "audio_sha256":hashes.get(str(audio.resolve())) if audio else None,
                              "ds":str(folder/"ds"/(name+".ds")),
                              "source_ds":by_original.get(name.split("-",1)[0]),
                              "source_csv":source_csv.get(name.split("-",1)[0]),"csv":row})
    # Reuse existing curves per recording in the worker, not a stale complete
    # report that could hide a recovered DS file with missing optional curves.
    # Optional extractors run in an isolated import namespace. The basic path
    # needs no additional installation and reuses the native DS outputs.
    needed=False
    for task in tasks:
        path=Path(task["ds"])
        if path.is_file() and any(x in CURVES for x in fields):
            try:
                entries=read(path)
                row=entries[0]
                changed_duration=bool(task["csv"].get("ph_dur") and not same_durations(row.get("ph_dur"),task["csv"]["ph_dur"]))
                needed=needed or changed_duration or any(not valid_curve(row,x) for x in fields if x in CURVES)
            except (OSError,ValueError,TypeError,IndexError,KeyError):
                pass
    payload={"role":role,"fields":fields,"tasks":tasks,"report":str(report_path),
             "curve_cache":str(work(cfg)/"expression-cache"),
             "upstream":str(upstream(cfg)) if needed else None}
    if payload["upstream"]:
        request=report_path.with_suffix(".request.json")
        write(request,payload)
        log=report_path.with_suffix(".log")
        with log.open("a",encoding="utf-8") as stream:
            result=subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("label_worker.py")),str(request)],stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            tail=log.read_text(encoding="utf-8",errors="replace")[-3000:]
            raise RuntimeError("Official feature extraction failed; see "+str(log)+"\n"+tail)
        return read(report_path)
    from .label_worker import process
    return process(payload)
