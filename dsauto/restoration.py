"""Opt-in source restoration before data selection, using upstream separation APIs."""
import shutil
import subprocess
import time
import json
from types import SimpleNamespace
from pathlib import Path
from .core import digest, file_hash, read, write, work
from .mvt import Toolkit
from .data_jobs import job

ACTIONS=("separate","dereverb","denoise","declip")
def options(cfg):
    raw=cfg.get("restoration",{})
    if not isinstance(raw,dict): raise ValueError("restoration must be an object")
    return {"separate":False,"dereverb":False,"denoise":False,"declip":False,
            "separation_model":"auto","dereverb_model":"separation-dereverb-echo",**raw}

def audio_info(path):
    import soundfile as sf
    try:
        return sf.info(path)
    except (OSError,RuntimeError):
        # M4A and some other accepted formats cannot be opened by libsndfile.
        # Query native metadata without altering the original recording.
        probe=shutil.which("ffprobe")
        if not probe:
            raise RuntimeError("FFprobe is required to read metadata for "+str(path))
        info=json.loads(subprocess.check_output([probe,"-v","error","-select_streams","a:0",
            "-show_entries","stream=sample_rate,channels,duration:format=duration","-of","json",str(path)],text=True))
        stream=info["streams"][0]
        duration=stream.get("duration")
        if duration in (None,"N/A"):
            duration=info["format"]["duration"]
        return SimpleNamespace(samplerate=int(stream["sample_rate"]),duration=float(duration),channels=int(stream["channels"]))

def separation(client,src,out,model,stem,sr):
    body={"input":{"items":[{"path":str(src),"name":out.stem}]},"model":model,
          "stems":[stem] if stem=="vocals" else None,"output_format":"wav","output_dir":str(out.parent/"stems"),"sample_rate":sr}
    journal=out.with_suffix(".job.json")
    response=job(client,journal,"/separate",body,retry_item_errors=True)
    while response["status"] in ("queued","running"):
        time.sleep(5)
        response=job(client,journal,"/separate",body)
    if response["status"]!="done":
        raise RuntimeError("Separation job failed: "+str(response))
    item=response["result"]["items"][0]
    files=item.get("files",{})
    aliases={"no_reverb","no_echo","no_reverb_echo","no_echo_reverb","dry"} if stem=="no_reverb" else {"vocals"}
    candidates=[v for k,v in files.items() if k.lower().replace("-","_").replace(" ","_") in aliases]
    if not item.get("ok") or len(candidates)!=1 or not Path(candidates[0]).is_file():
        raise RuntimeError("Requested stem not produced: "+str(item))
    shutil.copy2(candidates[0],out)

def clean_signal(src,out,action):
    import soundfile as sf
    if action=="denoise":
        try:
            import noisereduce as nr
        except ImportError as exc:
            raise RuntimeError("Install the optional restoration dependency: pip install -e .[restoration]") from exc
        try:
            audio,sr=sf.read(src,dtype="float32",always_2d=True)
        except (OSError,RuntimeError):
            exe=shutil.which("ffmpeg")
            if not exe: raise RuntimeError("FFmpeg is required to decode "+str(src))
            decoded=out.with_name("decoded-input.tmp.wav")
            try:
                subprocess.run([exe,"-nostdin","-y","-loglevel","error","-i",str(src),"-c:a","pcm_f32le",str(decoded)],check=True)
                audio,sr=sf.read(decoded,dtype="float32",always_2d=True)
            finally:
                decoded.unlink(missing_ok=True)
        # Moderate nonstationary spectral suppression; not applied to clean sources.
        clean=nr.reduce_noise(y=audio.T,sr=sr,stationary=False,prop_decrease=.5,n_jobs=1).T
        sf.write(out,clean,sr,subtype="FLOAT")
    else:
        exe=shutil.which("ffmpeg")
        if not exe: raise RuntimeError("FFmpeg with adeclip is required for explicit declipping")
        subprocess.run([exe,"-nostdin","-y","-loglevel","error","-i",str(src),"-af","adeclip","-c:a","pcm_f32le",str(out)],check=True)

def process(cfg,records):
    opts=options(cfg)
    result=[];errors=[]
    client=None
    for rec in records:
        requested=set(rec.get("restoration",[]))
        if opts["separate"] and not rec["clean_vocal"]:
            requested.add("separate")
        actions=[a for a in ACTIONS if a in requested and opts[a]]
        if not actions:
            result.append(rec);continue
        original=Path(rec["path"])
        current=original
        history=[]
        try:
            import soundfile as sf
            # A mixed recording is not a verified solo voice without vocal separation.
            if not rec["clean_vocal"] and "separate" not in actions:
                result.append(rec);continue
            initial=audio_info(original)
            for action in actions:
                source_hash=file_hash(current)
                legacy=digest({"input":source_hash,"action":action,"options":opts,"revision":1})
                # A later option must not invalidate an earlier successful operation.
                stage_options=({"model":opts["separation_model"]} if action=="separate" else
                               {"model":opts["dereverb_model"]} if action=="dereverb" else {})
                key=digest({"input":source_hash,"action":action,"options":stage_options,"revision":2})
                cache=work(cfg)/"restoration"
                old=cache/legacy
                folder=cache/key
                pointer=folder/"reuse.json"
                if pointer.is_file():
                    previous=cache/read(pointer)["key"]
                    if (previous/"result.json").is_file() and (previous/"audio.wav").is_file():
                        folder=previous
                if (old/"result.json").is_file() and (old/"audio.wav").is_file() and not (folder/"result.json").is_file():
                    folder=old
                folder.mkdir(parents=True,exist_ok=True)
                dest=folder/"audio.wav";meta=folder/"result.json"
                if meta.is_file() and dest.is_file() and read(meta).get("sha256")==file_hash(dest):
                    item=read(meta)
                else:
                    if action in ("separate","dereverb"):
                        if client is None: client=Toolkit(cfg)
                        model=opts["separation_model"] if action=="separate" else opts["dereverb_model"]
                        separation(client,current,dest,model,"vocals" if action=="separate" else "no_reverb",audio_info(current).samplerate)
                    else:
                        clean_signal(current,dest,action)
                    info=sf.info(dest)
                    item={"action":action,"input_sha256":file_hash(current),"sha256":file_hash(dest),
                          "sample_rate":info.samplerate,"seconds":info.duration}
                    write(meta,item)
                if folder!=cache/key:
                    write(cache/key/"reuse.json",{"key":folder.name})
                history.append(item)
                current=dest
        except Exception as exc:
            errors.append({"id":rec["id"],"path":rec["path"],"stage":"restoration","error":str(exc)})
        if history:
            # Retain successful earlier operations even if a later optional repair
            # fails. Do not reintroduce the original mixed recording.
            info=sf.info(current)
            completed=[item["action"] for item in history]
            derivative={**rec,"id":file_hash(current),"path":str(current),"original_id":rec["id"],
                        "original_path":str(original),"original_sample_rate":initial.samplerate,
                        "clean_vocal":rec["clean_vocal"] or "separate" in completed,
                        "restoration_history":history,
                        "lyrics_source":str(original),
                        "label_source":str(original) if "separate" not in completed and abs(info.duration-initial.duration)<=.02 else None}
            result.append(derivative)
        else:
            result.append(rec)
    write(work(cfg)/"restoration_report.json",{"errors":errors,"restored":[{"id":r["id"],"original_id":r["original_id"],"history":r["restoration_history"]} for r in result if "original_id" in r]})
    # Avoid identical derivative files being allocated twice after restoration.
    unique={}
    for row in result:
        previous=unique.get(row["id"])
        if previous is None:
            unique[row["id"]]=row
        elif (previous["speaker"],previous["language"],previous.get("extra_languages",[]))!=(row["speaker"],row["language"],row.get("extra_languages",[])):
            raise ValueError("Identical restored audio has conflicting speaker or language metadata")
        else:
            previous["roles"]=sorted(set(previous["roles"]) & set(row["roles"]))
            previous["clean_vocal"]=previous["clean_vocal"] and row["clean_vocal"]
            previous["original_sample_rate"]=min(previous.get("original_sample_rate",float("inf")),row.get("original_sample_rate",float("inf")))
            if previous["original_sample_rate"]==float("inf"):
                previous.pop("original_sample_rate")
    return list(unique.values()),errors
