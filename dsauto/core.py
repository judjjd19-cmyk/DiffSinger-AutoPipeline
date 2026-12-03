import hashlib
import json
import os
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_config(path):
    path = Path(path).resolve()
    cfg = read(path)
    for key in ("goal", "languages", "budget_hours", "work_dir"):
        if key not in cfg:
            raise ValueError("Missing configuration: " + key)
    if not isinstance(cfg["goal"], str) or not cfg["goal"].strip():
        raise ValueError("A nonempty natural-language goal is required")
    if not isinstance(cfg["languages"], list) or not cfg["languages"] or not all(isinstance(x,str) and x for x in cfg["languages"]):
        raise ValueError("Specify languages explicitly")
    if not 0 < float(cfg["budget_hours"]) <= 10000:
        raise ValueError("Invalid budget_hours")
    cfg["work_dir"] = str((path.parent / cfg["work_dir"]).resolve())
    for src in cfg.get("sources", []):
        src["folder"] = str((path.parent / src["folder"]).resolve())
    def absolute(value):
        return str((path.parent / Path(value).expanduser()).resolve())
    for section,key in (("quality","lyrics_manifest"),("technique","manifest")):
        if cfg.get(section,{}).get(key):
            cfg[section][key]=absolute(cfg[section][key])
    if cfg.get("rag",{}).get("documents"):
        cfg["rag"]["documents"]=[absolute(p) for p in cfg["rag"]["documents"]]
    if cfg.get("workflow",{}).get("dictionaries"):
        cfg["workflow"]["dictionaries"]={k:absolute(v) for k,v in cfg["workflow"]["dictionaries"].items()}
    return cfg

def work(cfg):
    p = Path(cfg["work_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p

def plan_key(cfg):
    return digest({k:cfg.get(k) for k in ("goal","languages","budget_hours","llm")})

def current_plan(cfg):
    p = read(work(cfg) / "plan.json")
    if p["key"] != plan_key(cfg):
        raise ValueError("Goal or planning configuration changed; run plan again")
    return p
