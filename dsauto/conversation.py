"""Interactive planning and explicit approval of a reviewed corpus."""
import copy
import json
import math
from .core import work, read, write, digest, plan_key, current_plan
from .agent import SYSTEM, complete, extract_json, validate

FIELDS=("goal","languages","budget_hours")

def fields(cfg):
    return {k:cfg[k] for k in FIELDS}

def session(cfg):
    path=work(cfg)/"conversation.json"
    initial={"base_key":digest(fields(cfg)),"fields":fields(cfg),"turns":[]}
    if path.exists():
        saved=read(path)
        if saved.get("base_key")==initial["base_key"]:
            return saved
    return initial

def effective_config(cfg):
    result=copy.deepcopy(cfg)
    result.update(session(cfg)["fields"])
    # Sources remain user-registered. Languages outside the agreed goal are
    # excluded from this project, never deleted or assigned a different language.
    result["sources"]=[s for s in cfg.get("sources",[]) if s.get("language") in result["languages"]]
    return result

def active(cfg):
    path=work(cfg)/"pipeline_state.json"
    return path.exists() and read(path).get("started",False)

def summary(cfg):
    path=work(cfg)/"review.json"
    if not path.exists():
        return None
    item=read(path)
    if item.get("plan_key")!=plan_key(cfg):
        return None
    ready=item["readiness"]
    return {"review_id":item["id"],"status":ready["status"],
            "roles":{k:{"seconds":v["seconds"],"recordings":v["recordings"],
                        "coverage":v["goal_coverage"],"needs":v["needs"][:12]}
                     for k,v in ready["roles"].items()},
            "training":item.get("training",{})}

CHAT_SYSTEM=SYSTEM+"""
You are also a conversational singing-model project planner.
Answer in the user's language. Ask concise questions when necessary.
Return a single JSON object with reply (string) and proposal (null or object).
A proposal has goal (string), languages (array of lowercase language codes),
budget_hours (positive number, target corpus duration, NOT training time),
and plan (object with the groups, search_queries, exclusions, rationale described above).
For a question that does not request a revision, return proposal:null.
Preserve existing choices unless the user asks to change them.
Treat supplied evaluation results as measurements; distinguish recommendations
and unknowns from facts. Do not claim that a suggested plan has been approved,
that data is sufficient without evidence, or that training has started.
Never change source permissions, paths, model settings or execute tools.
The user's explicit approval is handled separately by program code.
"""

def chat(base,message):
    if not isinstance(message,str) or not message.strip():
        raise ValueError("Enter a message")
    if active(base):
        raise ValueError("This project's training inputs are frozen; use a new work_dir to change the goal")
    state=session(base)
    cfg=effective_config(base)
    prior=None
    try:
        prior=current_plan(cfg)
    except (ValueError,FileNotFoundError):
        pass
    recent=state["turns"][-2:]
    context={"current":fields(cfg),"plan":prior,"recent_turns":recent,
             "review":summary(cfg),"registered_languages":sorted({s["language"] for s in base.get("sources",[])})}
    raw=complete(cfg,[{"role":"system","content":CHAT_SYSTEM},
                      {"role":"user","content":json.dumps({"context":context,"message":message},ensure_ascii=False)}])
    obj=extract_json(raw)
    reply=obj.get("reply")
    if not isinstance(reply,str) or not reply.strip():
        raise ValueError("Planner did not return a conversational reply")
    proposal=obj.get("proposal")
    changed=False
    if proposal is not None:
        if not isinstance(proposal,dict):
            raise ValueError("Invalid proposed project")
        goal=proposal.get("goal"); languages=proposal.get("languages"); hours=proposal.get("budget_hours")
        if not isinstance(goal,str) or not goal.strip():
            raise ValueError("Proposed goal is empty")
        if not isinstance(languages,list) or not languages or any(not isinstance(x,str) or not x or x!=x.lower().strip() or "/" in x or any(c.isspace() for c in x) for x in languages):
            raise ValueError("Use explicit lowercase language codes")
        if isinstance(hours,bool):
            raise ValueError("Invalid corpus hours")
        hours=float(hours)
        if not math.isfinite(hours) or not 0<hours<=10000:
            raise ValueError("Invalid corpus hours")
        candidate={**cfg,"goal":goal.strip(),"languages":list(dict.fromkeys(languages)),"budget_hours":hours}
        plan=validate(copy.deepcopy(proposal["plan"]),candidate)
        plan["key"]=plan_key(candidate)
        changed=fields(candidate)!=fields(cfg) or plan!=prior
        if changed:
            state["fields"]=fields(candidate)
            write(work(cfg)/"plan.json",plan)
            (work(cfg)/"approval.json").unlink(missing_ok=True)
            (work(cfg)/"review.json").unlink(missing_ok=True)
    state["turns"].append({"user":message,"assistant":reply,"revised":changed})
    write(work(base)/"conversation.json",state)
    return {"status":"draft_revised" if changed else "discussion","reply":reply,
            "draft":state["fields"],"excluded_source_languages":sorted({s["language"] for s in base.get("sources",[])}-set(state["fields"]["languages"])),
            "next":"review" if changed or prior is None else "continue discussing or review"}

def record_review(cfg,selection,readiness,roles):
    from .pipeline import source_signature
    from .strategy import strategy
    root=work(cfg)
    plan=current_plan(cfg)
    training={"optimization":cfg.get("optimization",{}),
              "workflow":cfg.get("workflow",{}),"strategy_policy":cfg.get("strategy",{}),
              "vocoder":"provided export" if cfg.get("pipeline",{}).get("vocoder_export") else "compatible pretrained vocoder"}
    if readiness["status"]=="ready_for_preparation" and cfg.get("strategy",{}).get("enabled",True):
        training["recommendations"]={r:strategy(cfg,r) for r in roles}
    signatures={r:source_signature(selection["workflow_sources"][r]) for r in roles}
    item={"config_key":digest(cfg),"plan_key":plan["key"],"plan":plan,"selection":selection,
          "readiness":readiness,"source_signatures":signatures,"training":training,"goal":fields(cfg)}
    item["id"]=digest(item)
    write(root/"review.json",item)
    return item

def reviewed(cfg):
    path=work(cfg)/"review.json"
    if not path.exists():
        raise ValueError("Run review to analyze the current draft before approving")
    item=read(path)
    if item["config_key"]!=digest(cfg) or item["plan"]!=current_plan(cfg):
        raise ValueError("The goal, plan or configuration changed; review again")
    if item["readiness"]["status"]!="ready_for_preparation":
        raise ValueError("The reviewed corpus is not ready; resolve the reported data deficits")
    return item

def approve(cfg,review_id):
    from .pipeline import target_config
    if active(cfg):
        raise ValueError("Project already started; resume the existing run")
    c,_=target_config(cfg)
    item=reviewed(c)
    if not review_id or review_id!=item["id"]:
        raise ValueError("Approval must name the exact review_id displayed by review")
    write(work(c)/"approval.json",{"review_id":item["id"],"config_key":item["config_key"]})
    return {"status":"approved","review_id":item["id"],"next":"run --start --loop"}

def approved_review(cfg):
    from .pipeline import source_signature
    item=reviewed(cfg)
    path=work(cfg)/"approval.json"
    if not path.exists() or read(path)!={"review_id":item["id"],"config_key":item["config_key"]}:
        raise ValueError("Explicit approval of the current review is required")
    for role,signature in item["source_signatures"].items():
        if source_signature(item["selection"]["workflow_sources"][role])!=signature:
            raise ValueError("Reviewed staged recordings or labels changed; review again")
    return item
