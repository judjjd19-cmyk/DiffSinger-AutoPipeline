"""Run upstream DiffSinger feature functions on completed native raw datasets."""
import csv
import math
import statistics
import sys
from pathlib import Path

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

from dsauto.core import read,write,digest,file_hash
from dsauto.labels import BASE,CURVES,numeric,valid_curve,note_glide_for,same_durations,REVISION

def extract(row,audio,fields,device=None,on_curve=None):
    # Match pinned upstream default feature grid and WORLD decomposition.
    import librosa
    import numpy as np
    import torch
    from utils.binarizer_utils import (get_energy_librosa,get_breathiness,
        get_voicing,get_tension_base_harmonic,SinusoidalSmoothingConv1d)
    from utils.decomposed_waveform import DecomposedWaveform
    from utils.pitch_utils import interp_f0
    from utils.infer_utils import resample_align_curve
    sr,hop,win=44100,512,2048
    dt=hop/sr
    waveform,_=librosa.load(audio,sr=sr,mono=True)
    length=int(torch.round(torch.tensor(numeric(row["ph_dur"]),dtype=torch.float32).cumsum(0)/dt+.5)[-1])
    if length<=0:
        raise ValueError("Empty duration grid")
    values=np.asarray(numeric(row["f0_seq"]),dtype=np.float32)
    source_dt=float(row["f0_timestep"])
    f0,uv=interp_f0(values)
    f0=resample_align_curve(f0,source_dt,dt,length)
    uv=resample_align_curve(uv.astype(np.float32),source_dt,dt,length)>.5
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    dec=None
    if any(x!="energy" for x in fields):
        dec=DecomposedWaveform(waveform,samplerate=sr,f0=f0*~uv,
            hop_size=hop,fft_size=win,win_size=win,algorithm="world",device=device)
    functions={"breathiness":get_breathiness,"voicing":get_voicing,
               "tension":get_tension_base_harmonic}
    smooth=SinusoidalSmoothingConv1d(round(.06/dt)).eval().to(device)
    with torch.no_grad():
        for field in fields:
            if field=="energy":
                values=get_energy_librosa(waveform,length,hop_size=hop,win_size=win)
            else:
                values=functions[field](dec,None,None,length=length)
            values=smooth(torch.from_numpy(np.asarray(values,dtype=np.float32)).to(device)[None])[0].cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite upstream "+field)
            row[field]=" ".join(format(float(v),".7g") for v in values)
            row[field+"_timestep"]=str(dt)
            if on_curve is not None:
                on_curve(field,row)
    return row

def install_upstream_namespace(root):
    # The official utils package initializer imports training_utils and
    # Lightning even when only waveform features are needed. Load the
    # original submodules in a dedicated worker without running that initializer.
    import importlib
    from importlib.machinery import ModuleSpec
    from importlib.util import module_from_spec
    root=Path(root)
    sys.path.insert(0,str(root))
    spec=ModuleSpec("utils",loader=None,is_package=True)
    spec.submodule_search_locations=[str(root/"utils")]
    package=module_from_spec(spec)
    sys.modules["utils"]=package
    package.hparams=importlib.import_module("utils.hparams").hparams

def process(payload):
    fields=payload["fields"];role=payload["role"]
    if payload.get("upstream"):
        install_upstream_namespace(payload["upstream"])
    report={"role":role,"required":BASE[role],"optional":fields,
            "source_revision":REVISION,"files":0,"complete":0,"missing":[],
            "extracted":{},"reused":{},"rhythm":[],"unpitched_recordings":[],"pitched_recordings":0,"pitched_seconds":0.0}
    csv_updates={}
    for task in payload["tasks"]:
        path=Path(task["ds"])
        report["files"]+=1
        if not path.is_file():
            report["missing"].append({"file":task["name"],"fields":["ds"],"reason":"Native builder did not retain DS"})
            continue
        try:
            entries=read(path)
            if not isinstance(entries,list) or len(entries)!=1:
                raise ValueError("Expected one DS segment per prepared audio")
            row=entries[0]
            # Match the CSV actually consumed by the binarizer rather than an
            # older copied DS's canonical spelling or score fields.
            canonical=("ph_seq","ph_dur","ph_num","note_seq","note_dur","note_slur")
            changed=False
            for field in canonical:
                value=task["csv"].get(field)
                if value and row.get(field)!=value:
                    if field=="ph_dur" and not same_durations(row.get(field),value):
                        for curve in CURVES:
                            row.pop(curve,None)
                            row.pop(curve+"_timestep",None)
                    if field=="note_seq" or (field=="note_dur" and not same_durations(row.get(field),value)):
                        row.pop("note_glide",None)
                    row[field]=value
                    changed=True
            if changed:
                write(path,[row])
            missing=[f for f in BASE[role] if not str(row.get(f,"")).strip()]
            if not task["audio"]:
                missing.append("waveform")
            pitched=False
            if "f0_seq" not in missing and "f0_timestep" not in missing:
                f0=numeric(row["f0_seq"]);dt=float(row["f0_timestep"])
                if not f0 or any(not math.isfinite(v) or v<0 for v in f0) or not math.isfinite(dt) or dt<=0:
                    missing.append("valid_f0")
                elif not any(v>0 for v in f0):
                    # Keep genuine unvoiced data without inventing notes. Both
                    # pinned DiffSinger binarizers skip all-unvoiced recordings.
                    report["unpitched_recordings"].append(task["name"])
                else:
                    pitched=True
            if role=="variance":
                # Native DS may synthesize ph_num fallback, so require the actual
                # CSV grouping and note fields rather than silently using fallback.
                for field in ("ph_num","note_seq","note_dur"):
                    if not str(task["csv"].get(field,"")).strip() and field not in missing:
                        missing.append(field)
            if missing:
                report["missing"].append({"file":task["name"],"fields":missing})
                continue
            todo=[f for f in fields if f in CURVES and not valid_curve(row,f)]
            shared=None
            if todo and payload.get("curve_cache"):
                # Same waveform, F0 track and exact phone-duration grid imply
                # identical requested upstream feature extraction parameters.
                audio_hash=task.get("audio_sha256") or file_hash(task["audio"])
                key=digest({"revision":REVISION,"algorithm":"world","sr":44100,"hop":512,"win":2048,
                            "smoothing":.06,"audio":audio_hash,"f0":numeric(row["f0_seq"]),
                            "f0_timestep":float(row["f0_timestep"]),"durations":numeric(row["ph_dur"])})
                shared=Path(payload["curve_cache"])/key
                for f in todo:
                    cache_file=shared/(f+".json")
                    if cache_file.is_file():
                        cached=read(cache_file)
                        if valid_curve(cached,f):
                            row[f]=cached[f]
                            row[f+"_timestep"]=cached[f+"_timestep"]
                remaining=[f for f in todo if not valid_curve(row,f)]
                if len(remaining)!=len(todo):
                    write(path,[row])
                todo=remaining
            for f in fields:
                if f in CURVES and f not in todo:
                    report["reused"][f]=report["reused"].get(f,0)+1
            if todo:
                def save_curve(field,updated):
                    write(path,[updated])
                    if shared is not None:
                        write(shared/(field+".json"),{field:updated[field],field+"_timestep":updated[field+"_timestep"]})
                    report["extracted"][field]=report["extracted"].get(field,0)+1
                retry_cpu=False
                try:
                    row=extract(row,task["audio"],todo,on_curve=save_curve)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    retry_cpu=True
                if retry_cpu:
                    import gc
                    import torch
                    gc.collect()
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                    remaining=[f for f in todo if not valid_curve(row,f)]
                    if remaining:
                        row=extract(row,task["audio"],remaining,device="cpu",on_curve=save_curve)
            if "note_glide" in fields:
                glide=str(row.get("note_glide","")).split()
                notes=row["note_seq"].split()
                if len(glide)!=len(notes) or any(g not in ("none","up","down") for g in glide):
                    value=note_glide_for(row,Path(task["source_ds"]) if task["source_ds"] else None)
                    if not value:
                        value=note_glide_for(row,task.get("source_csv"))
                    if value:
                        row["note_glide"]=value
                        write(path,[row])
                    else:
                        report["missing"].append({"file":task["name"],"fields":["note_glide"],"reason":"No unambiguous supplied score marking"})
                        continue
                csv_updates.setdefault(path.parent.parent/"transcriptions.csv",{})[task["name"]]=row["note_glide"]
            if role=="variance":
                phones=str(row["ph_seq"]).split()
                durations=numeric(row["ph_dur"])
                active=[d for p,d in zip(phones,durations) if p not in ("SP","AP","sil","pau") and d>0]
                # Derived measurements for selecting/reviewing rapid diction;
                # not invented rap classes, lyric identities or training labels.
                total=sum(durations)
                breath=sum(d for p,d in zip(phones,durations) if p=="AP")
                pause=sum(d for p,d in zip(phones,durations) if p=="SP")
                notes=str(row.get("note_seq","")).split()
                note_durations=numeric(row.get("note_dur",""))
                voiced=sum(d for n,d in zip(notes,note_durations) if n.lower() not in ("rest","r","sp","ap"))
                report["rhythm"].append({"file":task["name"],"phones":len(active),
                    "phones_per_second":len(active)/max(total,1e-9),
                    "articulation_phones_per_second":len(active)/max(sum(active),1e-9),
                    "median_phone_ms":1000*statistics.median(active) if active else None,
                    "breath_seconds":breath,"pause_seconds":pause,
                    "note_events":sum(n.lower() not in ("rest","r","sp","ap") for n in notes),
                    "note_seconds":voiced,
                    "note_events_per_second":sum(n.lower() not in ("rest","r","sp","ap") for n in notes)/max(total,1e-9)})
            report["complete"]+=1
            report["pitched_recordings"]+=int(pitched)
            if pitched:
                report["pitched_seconds"]+=sum(numeric(row["ph_dur"]))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            report["missing"].append({"file":task["name"],"reason":str(exc)})
    for table,updates in csv_updates.items():
        with table.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f);rows=list(reader);columns=list(reader.fieldnames or [])
        if "note_glide" not in columns:
            columns.append("note_glide")
        for row in rows:
            if row["name"] in updates:
                row["note_glide"]=updates[row["name"]]
        tmp=table.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
        tmp.replace(table)
    report["pitch_compatibility_note"]="Both official binarizers skip fully unvoiced recordings; retained unpitched raw data is not counted as usable pitched data."
    report["missing_recordings"]=report["files"]-report["complete"]
    report["status"]="complete" if report["complete"]==report["files"] and report["files"] else "missing_labels"
    write(payload["report"],report)
    return report

if __name__=="__main__":
    process(read(sys.argv[1]))
