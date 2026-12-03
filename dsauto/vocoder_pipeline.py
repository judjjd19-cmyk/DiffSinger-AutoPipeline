"""Integrated, explicitly licensed native vocoder fine-tuning and export."""
import math
from pathlib import Path
from urllib.parse import quote
from .core import read, write, digest
from .optimizer import register, job, ACTIVE, resume_once
from .strategy import hardware

def mode(cfg):
    value=cfg.get("pipeline",{}).get("vocoder_mode")
    if value is None:
        value="provided" if cfg.get("pipeline",{}).get("vocoder_export") else "pretrained"
    if value not in ("pretrained","provided","train"):
        raise ValueError("vocoder_mode must be pretrained, provided or train")
    if value=="provided" and not cfg.get("pipeline",{}).get("vocoder_export"):
        raise ValueError("Set pipeline.vocoder_export for provided mode")
    return value

def spec_for(cfg,sources,folder):
    settings=dict(cfg.get("vocoder",{}))
    if cfg.get("commercial"):
        raise ValueError("The native PC-NSF-HiFiGAN fine-tuning base is CC BY-NC-SA; use a separately licensed vocoder for commercial use")
    if settings.get("accept_license") is not True or not settings.get("base_license_evidence"):
        raise ValueError("Explicit acceptance of the base vocoder license is required")
    settings.pop("base_license_evidence")
    # This pinned backend documents a noncommercial base; do not let a plan
    # silently substitute an unrelated checkpoint or claim another license.
    if settings.get("base_model") not in (None,"singingvocoders-pc-nsf-hifigan-2025.02"):
        raise ValueError("Use the documented native base or a separately supplied compatible export")
    device=cfg.get("workflow",{}).get("device","auto")
    hw=hardware(device)
    gpu=max(1,int((hw.get("free_bytes") or 0)/2**30))
    settings.setdefault("preset",{"goal":"full","gpu_gb":gpu})
    return {"kind":"singingvocoders_vocoder","name":"vocoder","dir":str(folder),
            "device":hw["device"],"config":{**settings,"sources":sources}}

def review(cfg,client,sources,folder):
    spec=spec_for(cfg,sources,folder)
    data=client.post("/training/vocoder/check",{"sources":sources})
    if any(p.get("severity")=="error" for p in data.get("problems",[])):
        return {"status":"needs_data","native_check":data}
    overlay=client.post("/training/overlay",spec)
    return {"status":"ready","spec":spec,"native_check":data,"native_overlay":overlay,
            "scope":"Fine-tune native GAN, select best reported validation checkpoint, export ONNX; no claim of universal perceptual optimum"}

def advance_vocoder(client,approved,folder):
    folder.mkdir(parents=True,exist_ok=True)
    spec={**approved["spec"],"dir":str(folder/"native")}
    journal=folder/"report.json"
    def finish(status,**kw):
        result={"status":status,**kw}
        write(journal,result)
        return result
    previous=read(journal) if journal.exists() else {}
    if previous.get("status")=="completed":
        return previous
    run=register(client,spec,folder/"registration.json")
    state=run.get("status")
    if state in ACTIVE:
        return finish("training_vocoder",run=run)
    if state=="stopped":
        resumed=resume_once(client,run,folder/"resume.json")
        return finish("blocked_vocoder" if resumed.get("status")=="blocked" else "training_vocoder",run=run,resume=resumed)
    if state!="done":
        return finish("blocked_vocoder",run=run)
    # Native GAN steps are real generator/discriminator pairs, not max_updates.
    # Best validation checkpoint if reported; otherwise export final checkpoint and
    # disclose that no comparable loss was exposed by the native backend.
    step=run.get("best_val_step") or run.get("step")
    if type(step) is not int or step<=0:
        return finish("blocked_vocoder",reason="No native checkpoint step",run=run)
    val=run.get("best_val_loss")
    evidence={"step":step,"native_val_loss":val if isinstance(val,(int,float)) and math.isfinite(val) else None,
              "selection":"best native validation" if run.get("best_val_step") else "last checkpoint"}
    result=job(client,folder/"export.json","/training/runs/"+quote(run["id"],safe="")+"/export",{"step":step,"out_dir":str(folder/"export")})
    if result.get("status") in ("queued","running"):
        return finish("exporting_vocoder",run=run,export=result,evaluation=evidence)
    if result.get("status")!="done":
        return finish("blocked_vocoder",run=run,export=result,evaluation=evidence)
    out=Path(result["result"]["out_dir"])
    if not (out/"vocoder.yaml").is_file() or not list(out.glob("*.onnx")):
        return finish("blocked_vocoder",reason="Native export did not return a vocoder bundle",export=result)
    return finish("completed",run=run,export=result,evaluation=evidence,folder=str(out))
