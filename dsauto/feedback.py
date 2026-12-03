"""Evidence-based next data search."""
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
    production_path=root/"data_pipeline_report.json"
    production=read(production_path) if production_path.exists() else {}
    # Report missing data after actual extraction, not just provisional CLAP quotas.
    blockers=[{"role":role,**b} for role,entry in production.get("prepared",{}).items() for b in entry.get("blockers",[])]
    labels=production.get("labels",{})
    result = {"needs":needs,"prepared_blockers":blockers,"missing_labels":labels.get("missing",[]),
              "production_status":production.get("status"),"production_error":production.get("reason"),
              "queries":queries,"analysis_error_count":len(report["analysis_errors"]),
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

