"""Measured coverage and diversity; no fabricated phonemes or style labels."""
import csv
import math
from collections import Counter
from pathlib import Path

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
                    if row.get("name")==p.stem and row.get("ph_seq"):
                        return Counter(row["ph_seq"].split())
    return Counter()

def features(rec):
    prefix=rec["language"]+":"
    phones=phones_for(rec["path"]) if rec.get("path") else {}
    out={prefix+"phone:"+p:float(n) for p,n in phones.items() if p not in ("SP","AP","sil","pau")}
    # Percentile range is NOT measured occupancy of every note within it.
    for key in ("pitch_hz_p10","pitch_hz_p90"):
        hz=rec.get(key)
        if isinstance(hz,(int,float)) and hz>0 and math.isfinite(hz):
            midi=69+12*math.log2(hz/440)
            out[prefix+key+":"+str(int(midi//6)*6)]=1.0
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
    remaining=[(k,t) for k,t in targets.items() if k.startswith(rec["language"]+":") and counts.get(k,0)<t]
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
            "phoneme_semantics":"observed HTK/CSV labels; missing labels are unknown, not zero phoneme coverage"}
