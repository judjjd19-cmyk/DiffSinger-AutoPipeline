"""Optional inference-only bandwidth extension for selected vocoder recordings."""
import gc
import math
from pathlib import Path
from .core import file_hash

SUPPORTED={8000,12000,16000,24000}
MODEL="woongzip1/universr-audio"
CODE_REVISION="d8636623fe0c0704296239c1d3d3c5b911ecb2e0"

def options(settings):
    raw=settings.get("audio_sr",{})
    if not isinstance(raw,dict):
        raise ValueError("audio_sr must be an object")
    opt={"enabled":False,"target_rate":44100,"device":"auto","ode_steps":4,
         "chunk_seconds":8,"seed":42,**raw}
    if type(opt["enabled"]) is not bool or opt["target_rate"] not in (44100,48000):
        raise ValueError("Choose audio_sr.enabled and target_rate 44100 or 48000")
    if type(opt["ode_steps"]) is not int or not 1<=opt["ode_steps"]<=32:
        raise ValueError("Invalid audio_sr.ode_steps")
    if type(opt["chunk_seconds"]) is not int or not 2<=opt["chunk_seconds"]<=30:
        raise ValueError("Invalid audio_sr.chunk_seconds")
    return opt

def eligible(q,opt):
    return opt["enabled"] and q.get("sample_rate") in SUPPORTED and q["sample_rate"]<opt["target_rate"] and q.get("channels")==1

class Restorer:
    def __init__(self,opt):
        import torch
        try:
            from universr import UniverSR
        except ImportError as exc:
            raise RuntimeError("Install the optional audio-sr extra before enabling restoration") from exc
        self.opt=opt
        device=opt["device"]
        if device=="auto":
            device="cuda" if torch.cuda.is_available() else "cpu"
        self.model=UniverSR.from_pretrained(MODEL,device=device)

    def restore(self,src,dest):
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
        audio,sr=sf.read(src,dtype="float32",always_2d=True)
        if not eligible({"sample_rate":sr,"channels":audio.shape[1]},self.opt):
            raise ValueError("UniverSR requires mono source at 8/12/16/24 kHz")
        n=len(audio)
        if not n: raise ValueError("Empty recording")
        hop_seconds=self.opt["chunk_seconds"]
        factor=48000//sr
        # Upstream torch.istft(length=None) truncates to an STFT-hop boundary.
        # Align the LR input to its actual native transform hop before inference;
        # trim the padded waveform to the exact original duration afterwards.
        stft_hop=int(self.model.transform.complex_stft.hop_length)
        alignment=stft_hop//math.gcd(stft_hop,factor)
        min_samples=(32768+factor-1)//factor

        def restore_chunks(chunk_seconds):
            size=chunk_seconds*sr
            overlap=sr//2
            hop=size-overlap
            output=np.zeros(n*factor,dtype=np.float32)
            weights=np.zeros(n*factor,dtype=np.float32)
            for index,start in enumerate(range(0,n,hop)):
                stop=min(start+size,n)
                clip=torch.from_numpy(audio[start:stop,0].copy())
                real_length=len(clip)
                padded=((max(real_length,min_samples)+alignment-1)//alignment)*alignment
                if padded>real_length:
                    clip=torch.nn.functional.pad(clip,(0,padded-real_length))
                with torch.inference_mode():
                    pred=self.model.enhance(clip,input_sr=sr,ode_steps=self.opt["ode_steps"],
                                            guidance_scale=1.5,seed=self.opt["seed"]+index)
                length=real_length*factor
                chunk=pred.detach().cpu().float().reshape(-1).numpy()[:length]
                if len(chunk)!=length or not np.isfinite(chunk).all():
                    raise ValueError("Restoration returned invalid waveform samples")
                del pred
                w=np.ones(length,dtype=np.float32)
                fade=min(overlap*factor,length)
                if start>0: w[:fade]=np.linspace(0,1,fade,dtype=np.float32)
                if stop<n: w[-fade:]=np.minimum(w[-fade:],np.linspace(1,0,fade,dtype=np.float32))
                sl=slice(start*factor,stop*factor)
                output[sl]+=chunk*w
                weights[sl]+=w
                if stop==n: break
            output/=np.maximum(weights,1e-8)
            return output

        while True:
            oom=False
            try:
                output=restore_chunks(hop_seconds)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or hop_seconds<=2:
                    raise
                oom=True
            if not oom:
                break
            # Leave the exception scope before freeing the failed call's tensors.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            hop_seconds=max(2,hop_seconds//2)
        target=self.opt["target_rate"]
        if target!=48000:
            output=torchaudio.functional.resample(torch.from_numpy(output),48000,target).numpy()
        length=round(n*target/sr)
        output=output[:length]
        if len(output)!=length or not np.isfinite(output).all():
            raise ValueError("Invalid restored recording")
        # Prevent clipping in consumers that expect normalized PCM. Apply only
        # one uniform gain to the derivative if necessary; never modify the original.
        peak=float(np.max(np.abs(output)))
        gain=min(1.0,0.999/max(peak,1e-12))
        if gain<1.0: output*=gain
        dest=Path(dest)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_name(dest.stem+".tmp.wav")
        sf.write(tmp,output,target,subtype="FLOAT")
        tmp.replace(dest)
        return {"method":"universr","model":MODEL,"code_revision":CODE_REVISION,
                "model_license":"CC BY 4.0","source":"https://huggingface.co/"+MODEL,
                "original_sample_rate":sr,"sample_rate":target,"generated_high_frequency":True,
                "original_sha256":file_hash(src),"sha256":file_hash(dest),
                "ode_steps":self.opt["ode_steps"],"chunk_seconds":hop_seconds,"seed":self.opt["seed"],
                "peak_before_gain":peak,"output_gain":gain}
