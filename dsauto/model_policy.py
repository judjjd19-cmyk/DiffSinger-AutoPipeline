"""Model-specific corpus policy; measured signals, not invented technique labels."""
from collections import Counter
from pathlib import Path
import math
from .audio_sr import options as sr_options, eligible as sr_eligible

POLICIES={
    "acoustic":{"coverage_weight":.45,"quality_weight":.25,"technique_weight":.15,"speaker_weight":.35,"pitch_weight":.10},
    "variance":{"coverage_weight":.50,"quality_weight":.10,"technique_weight":.50,"speaker_weight":.10,"pitch_weight":.25},
    "vocoder":{"coverage_weight":.40,"quality_weight":.50,"technique_weight":0.0,"speaker_weight":.10,"pitch_weight":.35},
    "joint":{"coverage_weight":.40,"quality_weight":.20,"technique_weight":.35,"speaker_weight":.20,"pitch_weight":.20},
}

def settings_for(cfg,role):
    common=cfg.get("selection",{})
    merged={**POLICIES[role],**common,**common.get("by_role",{}).get(role,{})}
    # Role-specific scoring must not override the approved source identity or
    # the clean-waveform contract imposed by target_config.
    for key in ("target_speaker","require_clean_vocal","pcm_only"):
        if key in common:
            merged[key]=common[key]
    return merged

def groups_for(cfg,plan,role):
    # Independent duration budgets, expressed in actual audio hours; no universal ratio.
    hours=cfg.get("selection",{}).get("role_hours",{}).get(role,cfg["budget_hours"])
    hours=float(hours)
    if not math.isfinite(hours) or hours<=0:
        raise ValueError("Invalid corpus hours for "+role)
    largest=max(g["weight"] for g in plan["groups"])
    total=sum(g["weight"]/largest for g in plan["groups"])
    return [{**g,"target_seconds":round(hours*3600*(g["weight"]/largest)/total,2)} for g in plan["groups"]]

def role_records(records,role,settings=None):
    settings=settings or {}
    rows=[]
    sr=sr_options(settings) if role=="vocoder" else None
    for r in records:
        q=dict(r.get("quality",{}))
        if role=="vocoder":
            # Original waveform data only; no architecture or sample rate imposed.
            rates=settings.get("vocoder_sample_rates",[])
            # Eligibility uses the actual input rate for UniverSR, not an invented
            # original rate after other restoration. Native matching audio wins.
            restore=sr_eligible(q,sr) and (not rates or sr["target_rate"] in rates) and (not rates or q["sample_rate"] not in rates or "source_sample_rate_below_policy" in q.get("exclusion_reasons",[]))
            if not q.get("sample_rate") or (rates and q["sample_rate"] not in rates and not restore) or r["seconds"]<=0:
                continue
            if restore:
                q["exclusion_reasons"]=[x for x in q.get("exclusion_reasons",[]) if x!="source_sample_rate_below_policy"]
                q["audio_sr_candidate"]=True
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
        rows.append({**r,"quality":q,"coverage_features":features})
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

