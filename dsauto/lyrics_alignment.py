"""Known-lyrics alignment before native data preparation, without replacing trusted labels."""
from pathlib import Path
import shutil
import csv
from .core import read,write
from .data_jobs import job

def align_source(cfg,client,source,root):
    options=cfg.get("workflow",{}).get("lyrics_alignment",{})
    model=options.get(source["language"]) if isinstance(options,dict) else None
    if not model:
        return source,None
    folder=Path(source["folder"])
    # Explicitly provided text only. Existing timed annotations are not discarded.
    items=[]
    table=folder/"transcriptions.csv"
    timed=set()
    if table.is_file():
        with table.open(encoding="utf-8-sig",newline="") as stream:
            timed={row["name"] for row in csv.DictReader(stream) if row.get("ph_seq") and row.get("ph_dur")}
    for audio in sorted(folder.iterdir()):
        if not audio.is_file() or audio.suffix.lower() not in (".wav",".flac"):
            continue
        txt=audio.with_suffix(".txt")
        if audio.stem in timed or not txt.is_file() or any(audio.with_suffix(ext).is_file() for ext in (".lab",".TextGrid",".textgrid",".ds",".json")):
            continue
        from .coverage import interval_phones
        if interval_phones(txt):
            continue  # Native Audacity timed labels, not lyrics text.
        lyrics=txt.read_text(encoding="utf-8-sig").strip()
        if lyrics:
            items.append({"path":str(audio),"name":audio.stem,"text":lyrics})
    # Existing CSV rows are authoritative only for the recordings they describe.
    if not items:
        return source,None
    root.mkdir(parents=True,exist_ok=True)
    body={"input":{"items":items},"model":model,"language":source["language"],"extra_languages":source.get("extra_languages",[]),
          "transcribe":None,"output":{"formats":["textgrid"],"dir":str(root/"labels"),
                                      "layout":"flat","return_labels":False}}
    response=job(client,root/"align.json","/align",body)
    if response["status"]!="done":
        return source,response
    out=root/"aligned"
    out.mkdir(exist_ok=True)
    for p in folder.iterdir():
        if p.is_file():
            target=out/p.name
            if not target.exists():
                try: target.hardlink_to(p)
                except OSError: shutil.copy2(p,target)
    errors=[]; aligned=[]
    for item in response["result"]["items"]:
        label=item.get("files",{}).get("textgrid")
        if item.get("ok") and label and Path(label).is_file():
            target=out/(item["name"]+".TextGrid")
            shutil.copy2(label,target)
            aligned.append(item["name"])
        else:
            errors.append({"name":item["name"],"error":item.get("error","No TextGrid")})
    write(root/"report.json",{"aligned":aligned,"errors":errors,"model":response["result"]["model"],
                              "note":"Unsuccessful alignments fall back to native WFL-ASR; existing timed labels preserved."})
    return {**source,"folder":str(out)},None
