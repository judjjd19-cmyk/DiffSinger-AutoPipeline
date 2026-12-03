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
    from .coverage import phones_for,interval_phones
    from .select import copy_checked
    items=[]
    for audio in sorted(folder.iterdir()):
        if not audio.is_file() or audio.suffix.lower() not in (".wav",".flac"):
            continue
        txt=audio.with_suffix(".txt")
        if not txt.is_file() or phones_for(audio):
            continue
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
            copy_checked(Path(label),target)
            aligned.append(item["name"])
        else:
            errors.append({"name":item["name"],"error":item.get("error","No TextGrid")})
    # Native preparation gives CSV rows priority over TextGrid. Remove only the
    # incomplete rows for newly aligned files from this derived folder. Keep the
    # staged original CSV untouched (it may be a hardlink).
    table=out/"transcriptions.csv"
    if aligned and table.is_file():
        from .coverage import timed_row
        with table.open(encoding="utf-8-sig",newline="") as stream:
            reader=csv.DictReader(stream)
            columns=list(reader.fieldnames or [])
            rows=list(reader)
        kept=[row for row in rows if row.get("name") not in aligned or timed_row(row)]
        if len(kept)!=len(rows):
            tmp=table.with_suffix(".aligned.tmp")
            with tmp.open("w",encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=columns)
                writer.writeheader()
                writer.writerows(kept)
            tmp.replace(table)
    write(root/"report.json",{"aligned":aligned,"errors":errors,"model":response["result"]["model"],
                              "note":"Unsuccessful alignments fall back to native WFL-ASR; existing timed labels preserved."})
    return {**source,"folder":str(out)},None
