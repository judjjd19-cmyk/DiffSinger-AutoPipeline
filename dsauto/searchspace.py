"""Native DiffSinger search space and deterministic budgeted sampling."""
import copy
import itertools
import math
import random
from .core import digest

def nested(obj,path,default=None):
    for k in path.split("."):
        if not isinstance(obj,dict) or k not in obj:
            return default
        obj=obj[k]
    return obj

def assign(obj,path,value):
    keys=path.split(".")
    for key in keys[:-1]:
        obj=obj.setdefault(key,{})
    obj[keys[-1]]=value

def default_space(overlay,steps):
    lr=nested(overlay,"optimizer_args.lr")
    if not isinstance(lr,(int,float)) or not math.isfinite(lr) or lr<=0:
        raise ValueError("Official optimizer_args.lr missing from resolved overlay")
    space={"optimizer_args.lr":[lr,lr*0.5,lr*2]}
    # Only tune fields with documented native semantics; never mutate the architecture,
    # phoneme vocabulary, objective definition or input/target layout.
    gamma=nested(overlay,"lr_scheduler_args.gamma")
    if isinstance(gamma,(int,float)) and 0<gamma<=1:
        space["lr_scheduler_args.gamma"]=list(dict.fromkeys([gamma,0.85,0.95]))
    interval=nested(overlay,"lr_scheduler_args.step_size")
    if isinstance(interval,int) and interval>0:
        space["lr_scheduler_args.step_size"]=list(dict.fromkeys([interval,max(1,steps//2),max(1,steps//4)]))
    for key,vals in (("clip_grad_norm",[0.5,1.0,2.0]),("accumulate_grad_batches",[1,2,4])):
        base=overlay.get(key,1)
        if isinstance(base,(int,float)) and base>0:
            space[key]=list(dict.fromkeys([base,*vals]))
    for key,minimum in (("max_batch_frames",1000),("max_batch_size",1)):
        base=overlay.get(key)
        if isinstance(base,int) and base>0:
            space[key]=list(dict.fromkeys([base,max(minimum,base//2),max(minimum,base*3//4)]))
    # Native encoder dropout, if present in the resolved config. Base fallback is official base.yaml.
    if isinstance(overlay.get("dropout",0.1),(float,int)):
        space["dropout"]=list(dict.fromkeys([overlay.get("dropout",0.1),0.05,0.15]))
    return space

def propose(overlay,steps,budget,seed=42):
    if not 1<=budget<=64:
        raise ValueError("trial budget must be 1..64")
    space=default_space(overlay,steps)
    keys=list(space)
    baseline={k:space[k][0] for k in keys}
    # One-factor exploration first, then seeded mixed combinations; bounded, no LLM.
    singles=[]
    for k in keys:
        for v in space[k][1:]:
            singles.append({**baseline,k:v})
    rng=random.Random(seed)
    # Interleave parameters, so early budget covers several axes instead of LR only.
    singles.sort(key=lambda x:(sum(x[k]!=baseline[k] for k in keys),keys.index(next(k for k in keys if x[k]!=baseline[k]))))
    first=[next((s for s in singles if s[k]!=baseline[k]),None) for k in keys]
    result=[baseline];seen={digest(baseline)}
    def add(point):
        if point is not None and digest(point) not in seen and len(result)<budget:
            result.append(point);seen.add(digest(point))
    for p in first:
        add(p)
    for p in singles:
        if len(result)>=max(2,budget//2):
            break
        add(p)
    for _ in range(budget*100):
        if len(result)>=budget:
            break
        add({k:rng.choice(space[k]) for k in keys})
    return result

def apply(spec,point,steps,trial_dir,name,isolated_binary=True):
    out=copy.deepcopy(spec)
    out["dir"]=str(trial_dir);out["name"]=name
    cfg=out["config"]
    if isolated_binary:
        cfg["binary_data_dir"]=str(trial_dir/"binary")
        cfg.get("overrides",{}).pop("binary_data_dir",None)
    cfg.pop("early_stopping",None)
    cfg.pop("prepare_only",None)
    cfg.setdefault("preset",{})["goal"]="full"
    over=cfg.setdefault("overrides",{})
    # Remove the erroneous legacy top-level LR alias, which is not the optimizer parameter.
    over.pop("lr",None)
    for k,v in point.items():
        assign(over,k,v)
    over.update(max_updates=steps,val_check_interval=steps,num_ckpt_keep=2,permanent_ckpt_interval=0)
    # Full validation plots and vocoder samples for acoustic evaluation.
    if out["kind"]=="diffsinger_acoustic":
        over["val_with_vocoder"]=True
    return out

def final_spec(spec,point,folder,steps=None,validation_interval=None,isolated_binary=True):
    out=copy.deepcopy(spec)
    out["dir"]=str(folder);out["name"]="optimized-"+spec["kind"]
    cfg=out["config"];cfg.pop("prepare_only",None)
    if isolated_binary:
        cfg["binary_data_dir"]=str(folder/"binary")
        cfg.get("overrides",{}).pop("binary_data_dir",None)
    cfg.setdefault("preset",{})["goal"]="full"
    over=cfg.setdefault("overrides",{})
    over.pop("lr",None)
    for k,v in point.items():
        assign(over,k,v)
    # Full native schedule, not an inherited short prototype cap.
    over.pop("max_updates",None)
    over.pop("val_check_interval",None)
    if steps is not None:
        if type(steps) is not int or steps<1:
            raise ValueError("final_steps must be positive integer")
        over["max_updates"]=steps
        # A shortened full run must have a validation interval within its budget.
        over["val_check_interval"]=min(steps,validation_interval or steps)
    return out
