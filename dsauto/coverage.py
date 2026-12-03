"""Measured coverage and diversity; no fabricated phonemes or style labels."""
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

def timed_row(row):
    """A CSV/DS phone sequence describes timed labels only with real durations."""
    phones=str(row.get("ph_seq","")).split()
    try:
        durations=[float(x) for x in str(row.get("ph_dur","")).split()]
    except ValueError:
        return False
    return bool(phones) and len(phones)==len(durations) and all(math.isfinite(d) and d>0 for d in durations)

def interval_phones(path):
    p=Path(path)
    result=Counter()
    if p.suffix.lower()==".json":
        try:
            tiers=json.loads(p.read_text(encoding="utf-8-sig")).get("tiers",{})
            for iv in tiers.get("phones",[]):
                if float(iv["end"])>float(iv["start"])>=0 and str(iv["text"]).strip():
                    result[str(iv["text"])]+=1
        except (OSError,ValueError,TypeError,KeyError,AttributeError):
            return Counter()
    elif p.suffix.lower()==".textgrid":
        # Read Praat long and short formats. Only count interval phoneme tiers,
        # not words, pitch points, or unlabelled gaps.
        try:
            content=p.read_text(encoding="utf-8-sig")
            content=re.sub(r"\[\s*\d+\s*\]","",content)
            token=re.compile(r'"((?:[^"]|"")*)"|([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)|(<exists>|<absent>)')
            vals=[m.group(1).replace('""','"') if m.group(1) is not None else
                  float(m.group(2)) if m.group(2) is not None else m.group(3)
                  for m in token.finditer(content)]
            if len(vals)<5 or vals[0] not in ("ooTextFile","ooTextFile short") or vals[1]!="TextGrid":
                return Counter()
            i=4
            if vals[i] in ("<exists>","<absent>"):
                i+=1
            tiers=int(vals[i]); i+=1
            for _ in range(tiers):
                kind,name=vals[i:i+2]
                count=int(vals[i+4]); i+=5
                if kind=="IntervalTier":
                    for _ in range(count):
                        start,end,phone=vals[i:i+3]; i+=3
                        if str(name).lower() in ("phones","phone","phonemes","phoneme","ph") and end>start>=0 and str(phone).strip():
                            result[str(phone).strip()]+=1
                else:
                    i+=2*count
        except (OSError,ValueError,TypeError,IndexError):
            return Counter()
    elif p.suffix.lower()==".txt":
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            parts=line.split("\t",2)
            if len(parts)!=3:
                continue
            try:
                start,end=float(parts[0]),float(parts[1])
            except ValueError:
                continue
            if math.isfinite(start) and math.isfinite(end) and end>start>=0 and parts[2].strip():
                result[parts[2].strip()]+=1
    return result

def phones_for(path):
    p=Path(path)
    # HTK lab (100 ns timestamps) or native DiffSinger transcriptions.csv.
    for lab in (p.with_suffix(".lab"),p.parent/"htk"/(p.stem+".lab"),p.parent.parent/"htk"/(p.stem+".lab")):
        if not lab.is_file():
            continue
        result=Counter()
        for line in lab.read_text(encoding="utf-8-sig").splitlines():
            fields=line.split()
            if len(fields)==3:
                try:
                    start,end=int(fields[0]),int(fields[1])
                except ValueError:
                    continue
                if end>start>=0:
                    result[fields[2]]+=1
        if result:
            return result
    for table in (p.parent/"transcriptions.csv",p.parent.parent/"transcriptions.csv"):
        if table.is_file():
            with table.open(encoding="utf-8-sig",newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("name")==p.stem and timed_row(row):
                        return Counter(row["ph_seq"].split())
    candidates=[p.with_suffix(ext) for ext in (".TextGrid",".textgrid",".json",".txt")]
    candidates += [base/d/(p.stem+ext) for base in (p.parent,p.parent.parent)
                   for d,ext in (("textgrid",".TextGrid"),("textgrid",".textgrid"),("labels",".json"))]
    for candidate in candidates:
        if candidate.is_file():
            observed=interval_phones(candidate)
            if observed:
                return observed
    result=Counter()
    for row in score_rows(p):
        if timed_row(row):
            result.update(row["ph_seq"].split())
    return result

def score_rows(path):
    p=Path(path)
    for ds in (p.with_suffix(".ds"),p.parent/"ds"/(p.stem+".ds"),p.parent.parent/"ds"/(p.stem+".ds")):
        if not ds.is_file():
            continue
        try:
            raw=json.loads(ds.read_text(encoding="utf-8-sig"))
            rows=raw if isinstance(raw,list) else [raw]
            if all(isinstance(row,dict) for row in rows):
                return rows
        except (OSError,ValueError):
            continue
    for table in (p.parent/"transcriptions.csv",p.parent.parent/"transcriptions.csv"):
        if table.is_file():
            with table.open(encoding="utf-8-sig",newline="") as f:
                rows=[r for r in csv.DictReader(f) if r.get("name")==p.stem]
                if rows:
                    return rows
    return []

def score_features(rec,phones):
    prefix=rec["language"]+":"
    out={}
    seconds=rec.get("seconds",0)
    if seconds>0 and phones:
        rate=sum(n for p,n in phones.items() if p not in ("SP","AP","sil","pau"))/seconds
        out[prefix+"phone_rate:"+str(int(rate//2)*2)]=1.0
    source=rec.get("label_source",rec.get("path"))
    for row in (score_rows(source) if source else []):
        notes=str(row.get("note_seq","")).split()
        dur=str(row.get("note_dur","")).split()
        if not notes or len(notes)!=len(dur):
            continue
        for note,value in zip(notes,dur):
            if note.lower() in ("rest","sp","ap"):
                continue
            try: sec=float(value)
            except (ValueError,TypeError): continue
            if math.isfinite(sec) and sec>0:
                k=prefix+"note_duration:"+str(math.floor(math.log2(sec)))
                out[k]=out.get(k,0)+1
    return out

def features(rec):
    prefix=rec["language"]+":"
    source=rec.get("label_source",rec.get("path"))
    phones=phones_for(source) if source else {}
    out={}
    for p,n in phones.items():
        lang,symbol=p.split("/",1) if "/" in p else (rec["language"],p)
        if symbol not in ("sil","pau","<PAD>"):
            key=lang+":phone:"+symbol
            out[key]=out.get(key,0)+float(n)
    # Percentile range is NOT measured occupancy of every note within it.
    for key in ("pitch_hz_p10","pitch_hz_p90"):
        hz=rec.get(key)
        if isinstance(hz,(int,float)) and hz>0 and math.isfinite(hz):
            midi=69+12*math.log2(hz/440)
            out[prefix+key+":"+str(int(midi//6)*6)]=1.0
    out.update(score_features(rec,phones))
    return out

def enrich(records):
    return [{**r,"coverage_features":features(r)} for r in records]

def inventory(records,requested=None):
    available=Counter()
    for r in records:
        available.update(r.get("coverage_features",{}))
    targets={k:min(10.0,v) if ":phone:" in k else min(3.0,v) for k,v in available.items()}
    # User-supplied explicit phoneme inventories may reveal never-observed phones.
    for lang,phones in (requested or {}).items():
        for phone in phones:
            targets[lang+":phone:"+phone]=10.0
    return dict(available),targets

def gain(rec,counts,targets):
    values=rec.get("coverage_features",{})
    languages={rec["language"],*rec.get("extra_languages",[])}
    languages.update(k.split(":",1)[0] for k in values if ":phone:" in k)
    remaining=[(k,t) for k,t in targets.items() if k.split(":",1)[0] in languages and counts.get(k,0)<t]
    if not remaining:
        return 0.0
    # Diminishing returns, normalized by uncovered feature count.
    return sum(min(values.get(k,0),t-counts.get(k,0))/t for k,t in remaining)/len(remaining)

def summary(records,picked,targets,available):
    lookup={r["id"]:r for r in records}
    counts=Counter()
    speakers=Counter()
    labeled=0
    for p in picked:
        r=lookup[p["id"]]
        fs=r.get("coverage_features",{})
        counts.update(fs)
        speakers[r["speaker"]]+=r["seconds"]
        if any(":phone:" in k for k in fs):
            labeled+=r["seconds"]
    return {"features":[{"feature":k,"available":available.get(k,0),"selected":counts[k],"target":v,
                         "deficit":max(0,v-counts[k])} for k,v in sorted(targets.items())],
            "labeled_seconds":labeled,"speaker_seconds":dict(speakers),
            "pitch_feature_semantics":"sampled p10/p90 six-semitone bands",
            "phoneme_semantics":"observed timed HTK/CSV/DS/TextGrid/JSON/Audacity labels; missing labels are unknown, not zero phoneme coverage"}

def adapt_targets(pool,groups,targets,feature_targets,settings):
    """Allocate within each language based on best observed style, capacity and rare labels.
    Keep at least a configurable fraction of original target if there is capacity.
    Never transfer budget across languages or pretend the initial desired quota was met.
    """
    floor=float(settings.get("quota_floor",0.75))
    if not 0<=floor<=1:
        raise ValueError("quota_floor must be between zero and one")
    out=dict(targets)
    for lang in sorted({g["language"] for g in groups}):
        gs=[g for g in groups if g["language"]==lang]
        if len(gs)<2:
            continue
        rows=[r for r in pool if r["language"]==lang]
        if not rows:
            continue
        capacities=Counter()
        rare=Counter()
        for r in rows:
            g=max(gs,key=lambda g:r["scores"][g["audio_description"]])
            score=r["scores"][g["audio_description"]]
            if settings.get("min_similarity") is not None and score<float(settings["min_similarity"]):
                continue
            capacities[g["id"]]+=r["seconds"]
            rare[g["id"]]+=gain(r,{},feature_targets)
        total=sum(targets[g["id"]] for g in gs)
        # Only redistribute the flexible budget, and only where evidence exists.
        for g in gs:
            k=g["id"]
            out[k]=min(targets[k]*floor,capacities[k])
        remain=total-sum(out[g["id"]] for g in gs)
        while remain>0.01:
            eligible=[g for g in gs if capacities[g["id"]]-out[g["id"]]>0.01]
            if not eligible:
                break
            weights={g["id"]:max(1e-9,targets[g["id"]])*(1+min(1,rare[g["id"]]/max(1,capacities[g["id"]]/30))) for g in eligible}
            denom=sum(weights.values())
            delta=0
            for g in eligible:
                k=g["id"]
                d=min(capacities[k]-out[k],remain*weights[k]/denom)
                out[k]+=d;delta+=d
            if delta<=0.01:
                break
            remain-=delta
    return out
