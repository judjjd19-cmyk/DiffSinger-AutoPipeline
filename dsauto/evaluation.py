"""Signal-level style evidence and explicit held-out variance inference metrics."""
import math
from pathlib import Path
from .core import read

def style_features(path):
    import librosa
    import numpy as np
    y,sr=librosa.load(path,sr=22050,mono=True)
    if len(y)<2048 or not np.isfinite(y).all():
        raise ValueError("Invalid style reference audio")
    hop=256
    f0,voiced,_=librosa.pyin(y,fmin=55,fmax=1500,sr=sr,hop_length=hop,frame_length=2048)
    good=voiced & np.isfinite(f0) & (f0>0)
    cents=np.full(len(f0),np.nan)
    cents[good]=1200*np.log2(f0[good]/440)
    valid=good[1:] & good[:-1]
    jumps=np.abs(np.diff(cents)[valid])
    rms=librosa.feature.rms(y=y,hop_length=hop)[0]
    db=20*np.log10(np.maximum(rms,1e-6))
    onset=librosa.onset.onset_detect(y=y,sr=sr,hop_length=hop)
    # Estimate modulation only on uninterrupted voiced windows. Slow drift removed.
    mod=[]
    window=round(sr/hop)
    for start in range(0,len(cents)-window+1,window):
        x=cents[start:start+window]
        if not np.isfinite(x).all():
            continue
        t=np.arange(len(x))
        trend=np.polyval(np.polyfit(t,x,1),t)
        spectrum=np.abs(np.fft.rfft((x-trend)*np.hanning(len(x))))**2
        freq=np.fft.rfftfreq(len(x),hop/sr)
        total=spectrum[(freq>=2)&(freq<=15)].sum()
        if total>1e-8:
            mod.append(float(spectrum[(freq>=4)&(freq<=8)].sum()/total))
    return {"voiced_fraction":float(good.mean()),"onsets_per_second":float(len(onset)*sr/len(y)),
            "pitch_range_cents":float(np.percentile(cents[good],90)-np.percentile(cents[good],10)) if good.any() else None,
            "pitch_motion_cents":float(np.median(jumps)) if jumps.size else None,
            "energy_range_db":float(np.percentile(db,90)-np.percentile(db,10)),
            "modulation_band_ratio":float(np.median(mod)) if mod else None}

SCALES={"voiced_fraction":0.25,"onsets_per_second":3.0,"pitch_range_cents":600.0,
        "pitch_motion_cents":50.0,"energy_range_db":15.0,"modulation_band_ratio":0.4}

def style_distance(a,b):
    # Explicit engineering scales, not trained technique probability or MOS.
    vals={k:abs(a[k]-b[k])/scale for k,scale in SCALES.items()
          if a.get(k) is not None and b.get(k) is not None}
    return {"distance":sum(vals.values())/len(vals) if vals else None,"components":vals}

def values(segment,key):
    val=segment.get(key)
    if val is None:
        raise ValueError("Missing DS field "+key)
    data=val.split() if isinstance(val,str) else val
    if not isinstance(data,list) or not data:
        raise ValueError("Empty or invalid DS field "+key)
    out=[float(v) for v in data]
    if not all(math.isfinite(v) for v in out):
        raise ValueError("Nonfinite DS field "+key)
    return out

def evaluate_variance(reference,predicted,heads):
    import numpy as np
    a,b=read(reference),read(predicted)
    if not isinstance(a,list) or not isinstance(b,list) or len(a)!=len(b) or not a:
        raise ValueError("DS segment mismatch")
    sums={h:[] for h in heads}
    for ref,out in zip(a,b):
        if ref.get("ph_seq")!=out.get("ph_seq"):
            raise ValueError("Different phoneme sequence in prediction")
        for h in heads:
            key={"dur":"ph_dur","pitch":"f0_seq"}.get(h,h)
            x=np.asarray(values(ref,key));y=np.asarray(values(out,key))
            if h=="dur":
                if x.shape!=y.shape or np.any(x<0) or np.any(y<0):
                    raise ValueError("Invalid phoneme durations")
                sums[h].append(float(np.mean(np.abs(x-y))*1000))
                continue
            tk="f0_timestep" if h=="pitch" else h+"_timestep"
            dt=float(ref.get(tk,0));dy=float(out.get(tk,0))
            if not math.isfinite(dt) or not math.isfinite(dy) or dt<=0 or dy<=0:
                raise ValueError("Missing valid time grid for "+h)
            tx=np.arange(len(x))*dt;ty=np.arange(len(y))*dy
            overlap=min(tx[-1],ty[-1])
            if overlap<=0:
                raise ValueError("No overlap in "+h)
            mask=tx<=overlap
            xx=x[mask];yy=np.interp(tx[mask],ty,y)
            # Score length error separately so short predictions cannot hide errors.
            length=abs(tx[-1]-ty[-1])/max(tx[-1],dt)
            if h=="pitch":
                good=(xx>0)&(yy>0)
                voicing=float(np.mean((xx>0)!=(yy>0)))
                if not good.any() and np.any(xx>0):
                    raise ValueError("No voiced pitch overlap")
                cents=float(np.mean(np.abs(1200*np.log2(yy[good]/xx[good])))) if good.any() else 0
                sums[h].append(cents+1200*(voicing+length))
            else:
                sums[h].append(float(np.mean(np.abs(xx-yy)))+length)
    return {h:sum(v)/len(v) for h,v in sums.items()}
