import math
import gc
from pathlib import Path
from .core import digest, file_hash, read, write, work

EXTS = {".wav",".flac",".mp3",".ogg",".m4a"}
ROLES = {"acoustic","variance","vocoder"}

def scan(cfg):
    root = work(cfg).resolve()
    seen = {}
    for src in cfg.get("sources",[]):
        folder = Path(src["folder"]).resolve()
        if folder == root or root in folder.parents or folder in root.parents:
            raise ValueError("Source and work directories must be separate")
        if not folder.is_dir():
            raise ValueError("Source directory missing: "+str(folder))
        if not src.get("speaker") or src.get("language") not in cfg["languages"]:
            raise ValueError("Source speaker/language metadata missing")
        extra=src.get("extra_languages",[])
        if not isinstance(extra,list) or any(l not in cfg["languages"] for l in extra):
            raise ValueError("Source extra_languages must be explicitly registered project languages")
        extra=sorted(set(extra)-{src["language"]})
        roles = src.get("roles",[])
        if not roles or not set(roles) <= ROLES or not src.get("license_evidence") or src.get("training_allowed") is not True:
            raise ValueError("Source lacks explicit training permission or roles")
        if cfg.get("commercial") and src.get("commercial_allowed") is not True:
            raise ValueError("Source lacks commercial permission")
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() not in EXTS or not p.is_file() or p.is_symlink():
                continue
            if folder not in p.resolve().parents:
                continue
            h = file_hash(p)
            if h in seen:
                old = seen[h]
                if (old["speaker"],old["language"]) != (src["speaker"],src["language"]):
                    raise ValueError("Conflicting duplicate recording metadata: "+str(p))
                if old.get("extra_languages",[])!=extra:
                    raise ValueError("Conflicting language-mixing declaration for "+str(p))
                old["roles"] = sorted(set(old["roles"]) & set(roles))
                # A duplicate declaration cannot upgrade a mixed source to clean.
                old["clean_vocal"]=old["clean_vocal"] and src.get("clean_vocal") is True
                old["restoration"]=sorted(set(old["restoration"]) | set(src.get("restoration",[])))
                continue
            seen[h] = {"id":h,"path":str(p),"source":str(folder),"speaker":src["speaker"],
                       "language":src["language"],"extra_languages":extra,"roles":sorted(set(roles)),
                       "license_evidence":src["license_evidence"],"clean_vocal":src.get("clean_vocal") is True,
                       "restoration":src.get("restoration",[])}
    return list(seen.values())

class Analyzer:
    def __init__(self,cfg,descriptions):
        import torch
        a = cfg.get("audio",{})
        self.torch = torch
        self.device = a.get("device","auto")
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        name = a.get("model","laion/clap-htsat-unfused")
        self.processor = self.model = None
        if descriptions:
            from transformers import ClapModel, ClapProcessor
            self.processor = ClapProcessor.from_pretrained(name)
            self.model = ClapModel.from_pretrained(name,use_kernels=False).to(self.device).eval()
        self.window = max(1,min(30,float(a.get("window_seconds",10))))
        self.limit = max(1,min(1000,int(a.get("max_windows",12))))
        self.descriptions = descriptions
        self.sr = 48000

    def analyze(self,rec):
        import librosa
        import numpy as np
        y,sr = librosa.load(rec["path"],sr=self.sr,mono=True)
        if not y.size or not np.isfinite(y).all():
            raise ValueError("Invalid waveform")
        seconds = len(y)/sr
        peak = float(np.max(np.abs(y)))
        rms = float(np.sqrt(np.mean(y*y)))
        n = min(len(y),int(self.window*sr))
        starts = np.linspace(0,max(0,len(y)-n),num=min(self.limit,max(1,math.ceil(len(y)/n))),dtype=int)
        clips = [y[s:s+n] for s in starts]
        # CLAP cosine similarities, not technique-class probabilities.
        scores = []
        for clip in (clips if self.model is not None else []):
            inp = self.processor(text=self.descriptions,audio=clip,sampling_rate=sr,return_tensors="pt",padding=True)
            inp = {k:v.to(self.device) for k,v in inp.items()}
            with self.torch.inference_mode():
                out = self.model(**inp,return_dict=True)
                av = self.torch.nn.functional.normalize(out.audio_embeds,dim=-1)
                tv = self.torch.nn.functional.normalize(out.text_embeds,dim=-1)
                scores.append((av@tv.T)[0].cpu().tolist())
        # Pitch stats are sampled, not training labels. Keep failures explicit.
        pitch = []
        voiced = []
        pitch_error = None
        try:
            for clip in clips:
                x = librosa.resample(clip,orig_sr=sr,target_sr=22050)
                if len(x)<2048:
                    continue
                f0,flag,_ = librosa.pyin(x,fmin=55,fmax=1500,sr=22050,frame_length=2048)
                pitch.extend(float(v) for v in f0[np.isfinite(f0)])
                voiced.append(float(np.mean(flag)))
        except Exception as e:
            pitch_error = str(e)
        return {"seconds":seconds,"peak":peak,"rms":rms,
                "near_clip_fraction":float(np.mean(np.abs(y)>=0.999)),
                "silence_fraction":float(np.mean(np.abs(y)<0.001)),
                "pitch_hz_p10":float(np.percentile(pitch,10)) if pitch else None,
                "pitch_hz_p90":float(np.percentile(pitch,90)) if pitch else None,
                "voiced_fraction":float(np.mean(voiced)) if voiced else None,
                "pitch_error":pitch_error,
                "scores":dict(zip(self.descriptions,np.mean(scores,axis=0).tolist())) if scores else {},
                "window_scores":[{"start":float(s/sr),"end":float((s+n)/sr),
                                  "scores":dict(zip(self.descriptions,row))} for s,row in zip(starts,scores)]}

def analyze(cfg,plan,records):
    descriptions = list(dict.fromkeys([g["audio_description"] for g in plan["groups"]]+plan["exclusions"]))
    if set(cfg.get("pipeline",{}).get("roles",["acoustic","variance","vocoder"]))=={"vocoder"}:
        descriptions=[]  # waveform selection has no semantic style requirement
    a = cfg.get("audio",{})
    cache_key = digest({"version":1,"audio":a,"descriptions":descriptions})
    root = work(cfg)/"analysis"/cache_key
    engine = None
    init_error=None
    good, errors = [], []
    for rec in records:
        path = root/(rec["id"]+".json")
        try:
            if path.exists():
                metrics = read(path)
            else:
                if init_error is not None:
                    raise RuntimeError(init_error)
                if engine is None:
                    try:
                        engine = Analyzer(cfg,descriptions)
                    except Exception as exc:
                        init_error=str(exc)
                        raise
                metrics = engine.analyze(rec)
                if file_hash(rec["path"]) != rec["id"]:
                    raise ValueError("Source changed during analysis")
                write(path,metrics)
            good.append({**rec,**metrics})
        except Exception as e:
            errors.append({"id":rec["id"],"path":rec["path"],"error":str(e)})
    del engine
    gc.collect()
    import torch
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    write(work(cfg)/"analysis_report.json",{"records":good,"errors":errors,"input_count":len(records)})
    return good,errors
