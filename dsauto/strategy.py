"""Hardware and upstream preset selection. No model architecture mutations."""
import math
from pathlib import Path
from .core import current_plan, read, work, write, digest

def hardware(requested="auto"):
    import torch
    device = requested
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        device = "cuda:0"
    if device.startswith("cuda:"):
        index=int(device.split(":")[1])
        if not torch.cuda.is_available() or index>=torch.cuda.device_count() or index<0:
            raise ValueError("Requested GPU unavailable")
        with torch.cuda.device(index):
            free,total=torch.cuda.mem_get_info()
            props=torch.cuda.get_device_properties(index)
            bf16=props.major>=8 and torch.cuda.is_bf16_supported()
        return {"device":device,"free_bytes":int(free),"total_bytes":int(total),
                "name":props.name,"capability":[props.major,props.minor],
                "precision":"bf16-mixed" if bf16 else "16-mixed"}
    if device!="cpu":
        raise ValueError("Automatic strategy currently supports CUDA and CPU")
    return {"device":"cpu","free_bytes":None,"total_bytes":None,"precision":"32"}

def recommend(cfg,role,hw,coverage):
    options=cfg.get("strategy",{})
    duration=sum(float(x["seconds"]) for x in coverage["selected"])
    if duration<=0:
        raise ValueError("No selected audio")
    # Toolkit documents small for <1h. Other boundaries are explicit policy, not official guarantees.
    size="small" if duration<3600 else ("medium" if duration<36000 else "large")
    gpu=hw["device"].startswith("cuda")
    free_gb=hw["free_bytes"]/2**30 if gpu else 0
    if gpu and free_gb<2:
        raise ValueError("Less than 2 GiB free GPU memory; release other models")
    fraction=float(options.get("memory_fraction",0.7))
    if not 0.2<=fraction<=0.9:
        raise ValueError("Invalid memory_fraction")
    goal="check" if cfg.get("workflow",{}).get("prototype",True) else "full"
    # The backend picks native frame/recording batches from preset, measures free VRAM,
    # then adjusts on actual OOM using its checkpoint-preserving retry mechanism.
    settings={"preset":{"goal":goal,"size":size,"gpu_gb":max(1,int(free_gb)) if gpu else 1},
              "overrides":{"pl_trainer_precision":hw["precision"],"accumulate_grad_batches":1},
              "resources":{"auto_batch":gpu,"memory_fraction":fraction,"oom_retries":3 if gpu else 0,
                           "min_batch_frames":1000,"min_batch_size":1}}
    if goal=="full":
        settings["early_stopping"]={"patience":int(options.get("patience",8)),
            "min_delta":float(options.get("min_delta",0.0001)),"min_steps":int(options.get("warmup_steps",2000))}
    return {"role":role,"hardware":hw,"selected_seconds":duration,"settings":settings,
            "missing_seconds":sum(x["missing_seconds"] for x in coverage["coverage"]),
            "policy":"Toolkit native presets + live CUDA auto_batch + bounded OOM retry; initial preset is heuristic, not fit proof"}

def strategy(cfg,role):
    root=work(cfg)
    plan=current_plan(cfg)
    selected=read(root/"selection.json")
    if selected["plan_key"]!=plan["key"]:
        raise ValueError("Selection is stale")
    # Hardware measurements must be performed on the toolkit host.
    url=cfg.get("mvt",{}).get("url","http://127.0.0.1:8765")
    from urllib.parse import urlparse
    if urlparse(url).hostname not in ("localhost","127.0.0.1","::1"):
        raise ValueError("Automatic hardware selection requires toolkit on same host")
    key=digest({"selection":selected,"strategy":cfg.get("strategy",{}),"workflow":cfg.get("workflow",{}),"url":url})
    path=root/("strategy-"+role+".json")
    if path.exists():
        cached=read(path)
        if cached.get("strategy_key")==key:
            return cached
    hw=hardware(cfg.get("workflow",{}).get("device","auto"))
    result=recommend(cfg,role,hw,selected["roles"][role])
    result["selection_key"]=digest(selected)
    result["strategy_key"]=key
    write(root/("strategy-"+role+".json"),result)
    return result

def merge_settings(base,generated):
    # Explicit user overrides win over automatic recommendations.
    result={**generated,**base}
    for key in ("preset","overrides","resources","early_stopping"):
        if key in generated or key in base:
            result[key]={**generated.get(key,{}),**base.get(key,{})}
    return result
