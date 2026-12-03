"""Model-specific corpus policy; measured signals, not invented technique labels."""
from collections import Counter
from pathlib import Path
import math

POLICIES={
    "acoustic":{"coverage_weight":.45,"quality_weight":.25,"technique_weight":.15,"speaker_weight":.35,"pitch_weight":.10},
    "variance":{"coverage_weight":.50,"quality_weight":.10,"technique_weight":.50,"speaker_weight":.10,"pitch_weight":.25},
    "vocoder":{"coverage_weight":.40,"quality_weight":.50,"technique_weight":0.0,"speaker_weight":.10,"pitch_weight":.35},
    "joint":{"coverage_weight":.40,"quality_weight":.20,"technique_weight":.35,"speaker_weight":.20,"pitch_weight":.20},
}

def settings_for(cfg,role):
    common=cfg.get("selection",{})
    return {**POLICIES[role],**common,**common.get("by_role",{}).get(role,{})}

def groups_for(cfg,plan,role):
    # Independent duration budgets, expressed in actual audio hours; no universal ratio.
    hours=cfg.get("selection",{}).get("role_hours",{}).get(role,cfg["budget_hours"])
    hours=float(hours)
    if not math.isfinite(hours) or hours<=0:
        raise ValueError("Invalid corpus hours for "+role)
    total=sum(g["weight"] for g in plan["groups"])
    return [{**g,"target_seconds":round(hours*3600*g["weight"]/total,2)} for g in plan["groups"]]

def role_records(records,role):
    rows=[]
    for r in records:
        q=r.get("quality",{})
        if role=="vocoder":
            # Native PC-NSF-HiFiGAN fine-tuning contract. Never upsample to fake bandwidth.
            if q.get("sample_rate")!=44100 or q.get("channels") not in (1,2) or r["seconds"]<.5:
                continue
        features=dict(r.get("coverage_features",{}))
        if role in ("acoustic","vocoder"):
            features={k:v for k,v in features.items() if ":phone_rate:" not in k and ":note_duration:" not in k}
        if role=="vocoder":
            features={k:v for k,v in features.items() if ":phone:" not in k}
        # These are coarse measured pitch, amplitude and voicing distribution features.
        # They do not constitute frame-level singing-technique annotations.
        if role in ("variance","vocoder","joint"):
            for key,width in (("voiced_fraction",.2),):
                value=r.get(key)
                if isinstance(value,(int,float)) and math.isfinite(value):
                    features[r["language"]+":"+key+":"+str(min(4,max(0,int(value/width))))]=1.0
            rms=q.get("native_rms",r.get("rms",0))
            if isinstance(rms,(int,float)) and rms>0 and math.isfinite(rms):
                features[r["language"]+":rms_db:"+str(math.floor(20*math.log10(rms)/6)*6)]=1.0
        rows.append({**r,"coverage_features":features})
    return rows

def extra_rank(r,role,settings):
    q=r.get("quality",{})
    consistency=q.get("speaker_consistency")
    score=0.0
    if isinstance(consistency,(int,float)) and math.isfinite(consistency):
        score+=float(settings.get("speaker_weight",0))*max(0,min(1,consistency))
    # Wider measured pitch range is useful for conditioning and waveform coverage.
    lo,hi=r.get("pitch_hz_p10"),r.get("pitch_hz_p90")
    if isinstance(lo,(int,float)) and isinstance(hi,(int,float)) and 0<lo<=hi:
        score+=float(settings.get("pitch_weight",0))*min(1,math.log2(hi/lo)/2)
    return score

def expression_heads(cfg):
    heads=cfg.get("workflow",{}).get("expression_heads",[])
    allowed={"energy","breathiness","voicing","tension"}
    if not isinstance(heads,list) or any(h not in allowed for h in heads):
        raise ValueError("Unsupported expression head")
    if {"energy","breathiness","voicing"}<=set(heads):
        raise ValueError("Energy, breathiness and voicing are coupled; choose at most two")
    return sorted(set(heads))

def apply_expression(cfg,kind,native):
    # Preserve legacy explicit native variance configuration if no new policy was specified.
    if "expression_heads" not in cfg.get("workflow",{}):
        return native
    heads=set(expression_heads(cfg))
    flags={h:h in heads for h in ("energy","breathiness","voicing","tension")}
    if kind=="variance":
        flags.update(dur=True,pitch=True)
    native["variance"]=flags
    overrides=native.get("overrides",{})
    for h in ("energy","breathiness","voicing","tension"):
        overrides.pop(("predict_" if kind=="variance" else "use_")+h+("" if kind=="variance" else "_embed"),None)
    return native
