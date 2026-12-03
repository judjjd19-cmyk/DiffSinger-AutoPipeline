"""Research-informed source audio evaluation. Models are fixed by code, not an LLM."""
import gc
import math
import unicodedata
from collections import defaultdict
from pathlib import Path
from .core import digest, file_hash, read, work, write

def device_for(settings):
    import torch
    device=settings.get("device","auto")
    return ("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device

def clear():
    gc.collect()
    import torch
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def windows(path,seconds=8,limit=12):
    import librosa
    import numpy as np
    y,sr=librosa.load(path,sr=16000,mono=True)
    if not len(y) or not np.isfinite(y).all(): raise ValueError("Invalid waveform")
    n=min(len(y),int(seconds*sr))
    starts=np.linspace(0,len(y)-n,min(limit,max(1,math.ceil(len(y)/n))),dtype=int)
    clips=[y[s:s+n] for s in starts]
    clips=[x for x in clips if len(x)>=16000 and float(np.sqrt(np.mean(x*x)))>=0.001]
    if not clips: raise ValueError("No non-silent one-second evaluation window")
    return clips

def native_signal(path):
    import numpy as np
    import soundfile as sf
    with sf.SoundFile(path) as f:
        sr=f.samplerate;channels=f.channels;frames=len(f);subtype=f.subtype
        clipped=0;count=0;power=0.
        for block in f.blocks(blocksize=65536,dtype="float32",always_2d=True):
            if not np.isfinite(block).all(): raise ValueError("Nonfinite source samples")
            clipped+=int(np.count_nonzero(np.abs(block)>=0.999))
            count+=block.size;power+=float(np.sum(block.astype("float64")**2))
    if not count: raise ValueError("Empty source recording")
    return {"sample_rate":sr,"channels":channels,"subtype":subtype,"seconds":frames/sr,
            "native_clip_fraction":clipped/count,"native_rms":math.sqrt(power/count)}

def mos_engine(settings):
    import torch
    import numpy as np
    model=settings.get("singmos_model","singmos_pro")
    if model not in ("singmos_pro","singmos_v1"): raise ValueError("Unsupported SingMOS variant")
    device=device_for(settings)
    # Official public release and documented (wave, length) interface.
    predictor=torch.hub.load("South-Twilight/SingMOS:v1.1.2",model,trust_repo=True).to(device).eval()
    def score(path):
        vals=[]
        for clip in windows(path):
            x=torch.from_numpy(clip).unsqueeze(0).to(device)
            length=torch.tensor([x.shape[1]],dtype=torch.long,device=device)
            with torch.inference_mode(): val=float(predictor(x,length).reshape(-1)[0].item())
            if not math.isfinite(val): raise ValueError("Nonfinite SingMOS")
            vals.append(val)
        return {"singmos_mean":float(np.mean(vals)),"singmos_p10":float(np.percentile(vals,10)),"singmos_windows":len(vals)}
    return score

def speaker_engine(settings):
    import torch
    import numpy as np
    from transformers import Wav2Vec2FeatureExtractor,WavLMForXVector
    name="microsoft/wavlm-base-plus-sv"
    device=device_for(settings)
    proc=Wav2Vec2FeatureExtractor.from_pretrained(name)
    net=WavLMForXVector.from_pretrained(name,use_kernels=False).to(device).eval()
    def score(path):
        vectors=[]
        for clip in windows(path):
            args=proc(clip,sampling_rate=16000,return_tensors="pt")
            with torch.inference_mode():
                emb=net(**{k:v.to(device) for k,v in args.items()}).embeddings
                emb=torch.nn.functional.normalize(emb,dim=-1)
            vectors.append(emb[0].cpu().numpy())
        v=np.mean(vectors,axis=0)
        norm=float(np.linalg.norm(v))
        if not np.isfinite(v).all() or norm<=0: raise ValueError("Invalid speaker embedding")
        return {"speaker_embedding":(v/norm).tolist()}
    return score

def speech_quality_engine(settings):
    # P.835 DNSMOS estimates speech signal/background/overall MOS.
    # Domain mismatch: advisory only for singing, not a hard filter.
    import torch
    import numpy as np
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score
    def score(path):
        vals=[]
        for clip in windows(path,seconds=10):
            with torch.inference_mode():
                v=deep_noise_suppression_mean_opinion_score(torch.from_numpy(clip),16000,False,device="cpu")
            vals.append(v.detach().cpu().numpy().reshape(-1))
        m=np.mean(vals,axis=0)
        if len(m)!=4 or not np.isfinite(m).all(): raise ValueError("Invalid DNSMOS output")
        return dict(zip(("dnsmos_p808","dnsmos_signal","dnsmos_background","dnsmos_overall"),map(float,m)))
    return score

def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC",text).casefold()
                   if not unicodedata.category(c).startswith(("P","S")))

def edit_rate(ref,hyp):
    if not ref: return None
    row=list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        prev=row;row=[i]
        for j,b in enumerate(hyp,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(a!=b)))
    return row[-1]/len(ref)

def asr_engine(settings):
    from transformers import pipeline
    import torch
    dev=device_for(settings)
    name=settings.get("asr_model","openai/whisper-small")
    pipe=pipeline("automatic-speech-recognition",model=name,
                  device=dev,dtype=torch.float16 if dev.startswith("cuda") else torch.float32,
                  chunk_length_s=25,stride_length_s=4)
    def score(path,language,reference):
        if not reference.strip(): raise ValueError("Empty human reference lyrics")
        import librosa
        waveform,sr=librosa.load(path,sr=16000,mono=True)
        result=pipe({"array":waveform,"sampling_rate":sr},generate_kwargs={"language":language,"task":"transcribe"})
        pred=normalize(result["text"]);ref=normalize(reference)
        return {"lyrics_cer":edit_rate(list("".join(ref.split())),list("".join(pred.split()))),
                "lyrics_wer":edit_rate(ref.split(),pred.split()),"asr_model":name}
    return score

def robust_outliers(rows,field,group_keys=("speaker","language")):
    """Lower-tail flags using robust dispersion; no universal score cutoff."""
    import numpy as np
    by=defaultdict(list)
    for r in rows:
        v=r.get("quality",{}).get(field)
        if isinstance(v,(int,float)) and math.isfinite(v):
            by[tuple(r.get(k) for k in group_keys)].append(r)
    for group in by.values():
        if len(group)<5: continue
        vals=np.array([r["quality"][field] for r in group])
        med=float(np.median(vals));mad=float(np.median(np.abs(vals-med)))
        if mad<=1e-8: continue
        cutoff=med-3*1.4826*mad
        for r in group:
            if r["quality"][field]<cutoff:
                r["quality"].setdefault("review",[]).append({"code":field+"_lower_tail","score":r["quality"][field],
                                                           "cohort_median":med,"cutoff":cutoff})

def speaker_consistency(rows):
    import numpy as np
    groups=defaultdict(list)
    for r in rows:
        if r["quality"].get("speaker_embedding"): groups[(r["speaker"],r["language"])].append(r)
    for group in groups.values():
        if len(group)<3: continue
        v=np.asarray([r["quality"]["speaker_embedding"] for r in group])
        for i,r in enumerate(group):
            # Leave-one-out similarity; no self comparison, no claimed identity verification.
            others=np.delete(v,i,axis=0)
            r["quality"]["speaker_consistency"]=float(np.median(others@v[i]))
    robust_outliers(rows,"speaker_consistency")

def assess(cfg,records):
    settings=cfg.get("quality",{})
    root=work(cfg)/"quality-cache"
    root.mkdir(exist_ok=True)
    rows=[{**r,"quality":{}} for r in records]
    failures=[];status={}
    def phase(name,enabled,factory,params=None):
        if not enabled:
            status[name]="disabled";return
        engine=None;init_error=None;ok=0;attempted=0
        for r in rows:
            extra=params(r) if params else ()
            if extra is None: continue
            attempted+=1
            # A threshold or lyrics option does not change an already measured
            # signal, MOS or embedding. Key only the settings used by this phase.
            computation={
                "native":{},
                "singmos":{"model":settings.get("singmos_model","singmos_pro"),"device":settings.get("device","auto")},
                "speaker":{"model":"microsoft/wavlm-base-plus-sv","device":settings.get("device","auto")},
                "dnsmos":{},
                "lyrics":{"model":settings.get("asr_model","openai/whisper-small"),"device":settings.get("device","auto")}
            }[name]
            key=digest({"version":2,"phase":name,"settings":computation,"audio":r["id"],"params":extra})
            path=root/(key+".json")
            legacy=root/(digest({"version":1,"phase":name,"settings":settings,"audio":r["id"],"params":extra})+".json")
            try:
                if path.exists(): values=read(path)
                elif legacy.exists():
                    values=read(legacy)
                    write(path,values)
                else:
                    if init_error: raise RuntimeError(init_error)
                    if engine is None:
                        try: engine=factory()
                        except Exception as exc:
                            init_error=str(exc);raise
                    values=engine(r["path"],*extra)
                    write(path,values)
                r["quality"].update(values);ok+=1
            except Exception as exc:
                failures.append({"id":r["id"],"path":r["path"],"stage":name,"error":str(exc)})
        status[name]={"scored":ok,"total":attempted,"initialization_error":init_error}
        del engine
        if name!="native": clear()
    phase("native",True,lambda:native_signal)
    phase("singmos",settings.get("singmos",True),lambda:mos_engine(settings))
    phase("speaker",settings.get("speaker",True),lambda:speaker_engine(settings))
    phase("dnsmos",settings.get("dnsmos",False),lambda:speech_quality_engine(settings))
    refs={}
    if settings.get("lyrics_manifest"):
        mp=Path(settings["lyrics_manifest"]).expanduser().resolve()
        for item in read(mp):
            if not item.get("lyrics") or not item.get("language"): raise ValueError("Lyrics manifest needs human reference lyrics and language")
            h=file_hash((mp.parent/item["path"]).resolve())
            if h in refs: raise ValueError("Duplicate lyrics reference")
            refs[h]=(item["language"],item["lyrics"])
    phase("lyrics",bool(refs),lambda:asr_engine(settings),lambda r:refs.get(r.get("original_id",r["id"])))
    robust_outliers(rows,"singmos_p10")
    speaker_consistency(rows)
    for r in rows:
        q=r["quality"];has_embedding=bool(q.pop("speaker_embedding",None))
        reasons=[]
        if q.get("sample_rate",0) and min(q["sample_rate"],r.get("original_sample_rate",q["sample_rate"]))<=int(settings.get("min_source_sample_rate",32000)):
            reasons.append("source_sample_rate_below_policy")
        if q.get("native_clip_fraction",0)>float(cfg.get("selection",{}).get("max_clip_fraction",0.03)):
            reasons.append("native_channel_clipping")
        if q.get("native_rms",1)<=float(cfg.get("selection",{}).get("min_rms",.0001)):
            reasons.append("native_low_signal")
        if not q.get("sample_rate"): reasons.append("native_signal_unavailable")
        if settings.get("require_singmos",True) and "singmos_mean" not in q:
            reasons.append("singmos_unavailable")
        if settings.get("require_speaker",True) and not has_embedding:
            reasons.append("speaker_embedding_unavailable")
        # Model-specific thresholds are opt-in; robust outliers are review flags by default.
        if settings.get("min_singmos") is not None and q.get("singmos_p10",float("-inf"))<float(settings["min_singmos"]):
            reasons.append("below_configured_singmos")
        q["exclusion_reasons"]=reasons
    report={"models":status,"errors":failures,"records":[{"id":r["id"],"path":r["path"],**r["quality"]} for r in rows],
            "scope":"SingMOS is predicted singing naturalness; WavLM is speech-trained similarity; DNSMOS is speech-domain advisory; ASR disagreement is not proof of bad pronunciation."}
    write(work(cfg)/"quality_report.json",report)
    return rows,report
