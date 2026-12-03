"""Reuse explicitly supplied technique labels; never fit a classifier."""
from pathlib import Path
from .core import read,file_hash

def annotated_scores(cfg,plan,records):
    path=cfg.get("technique",{}).get("manifest")
    if not path:
        return records,{"status":"disabled","reason":"No human-annotated technique manifest"}
    manifest=Path(path).expanduser().resolve()
    examples=read(manifest)
    if not isinstance(examples,list):
        raise ValueError("Technique manifest must be an array")
    groups={g["id"] for g in plan["groups"]}
    labels={}
    for item in examples:
        if item.get("training_allowed") is not True or not item.get("license_evidence"):
            raise ValueError("Technique reference requires recorded source permission")
        if cfg.get("commercial") and item.get("commercial_allowed") is not True:
            raise ValueError("Technique reference lacks commercial permission")
        if item.get("group") not in groups:
            continue
        h=file_hash((manifest.parent/item["path"]).resolve())
        labels.setdefault(h,set()).add(item["group"])
    rows=[{**r,"technique_scores":{g:1.0 for g in sorted(labels[r.get("original_id",r["id"])])}}
          if r.get("original_id",r["id"]) in labels else r for r in records]
    return rows,{"status":"annotated","matched":sum(r.get("original_id",r["id"]) in labels for r in records),
                 "scope":"Human-supplied labels only; unlabeled recordings use approximate audio-text similarity"}
