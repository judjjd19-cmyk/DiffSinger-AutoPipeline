"""Optional upstream training and evidence-based next data search."""
import json
from .core import current_plan, digest, read, work, write
from .mvt import Toolkit, discover

def gaps(cfg):
    root = work(cfg)
    plan = current_plan(cfg)
    report = read(root/"selection.json")
    if report["plan_key"] != plan["key"]:
        raise ValueError("Selection is stale")
    needs = []
    for role, entry in report["roles"].items():
        for g in entry["coverage"]:
            if g["missing_seconds"] > 0:
                needs.append({"role":role,**g})
    queries = list(dict.fromkeys(
        f"{g['language']} {g['description']} singing voice dataset" for g in needs))
    result = {"needs":needs,"queries":queries,"analysis_error_count":len(report["analysis_errors"]),
              "note":"Coverage is provisional recording-duration allocation, not verified technique coverage or model quality."}
    write(root/"gaps.json",result)
    return result

def search_gaps(cfg):
    result = gaps(cfg)
    if not result["queries"]:
        return result
    plan = dict(current_plan(cfg))
    plan["search_queries"] = result["queries"]
    result["discovery"] = discover(cfg,plan)
    write(work(cfg)/"gaps.json",result)
    return result

def vocoder(cfg,start=False):
    root = work(cfg)
    plan = current_plan(cfg)
    selected = read(root/"selection.json")
    if selected["plan_key"] != plan["key"]:
        raise ValueError("Selection is stale")
    sources = selected["workflow_sources"]["vocoder"]
    if not sources:
        raise ValueError("No clean original vocoder recordings selected")
    settings = dict(cfg.get("vocoder",{}))
    if cfg.get("commercial"):
        raise ValueError("The documented OpenVPI vocoder training base is noncommercial; use a separately licensed backend")
    # Never accept upstream model-weight terms on behalf of the user.
    client = Toolkit(cfg)
    check = client.post("/training/vocoder/check",{"sources":sources})
    write(root/"vocoder_check.json",check)
    if not start:
        return check
    if settings.get("accept_license") is not True or not settings.get("base_license_evidence"):
        raise ValueError("Explicit acceptance of base-weight terms is required")
    if any(x.get("severity") == "error" for x in check.get("problems",[])):
        raise ValueError("Vocoder source check reported errors")
    settings.pop("base_license_evidence")
    settings.setdefault("preset",{"goal":"check","gpu_gb":8})
    run_dir = root/"training"/"vocoder"
    req = {"kind":"singingvocoders_vocoder","dir":str(run_dir),"config":{**settings,"sources":sources}}
    state = root/"vocoder_submission.json"
    key = digest(req)
    if state.exists():
        prev = read(state)
        if prev["key"] != key or "result" not in prev:
            raise RuntimeError("Existing or uncertain submission; inspect toolkit runs before starting another")
        return prev["result"]
    # No documented idempotency for /training/runs; do not blindly retry.
    write(state,{"key":key,"request":req,"status":"pending"})
    result = client.post("/training/runs",req)
    write(state,{"key":key,"request":req,"result":result})
    return result
