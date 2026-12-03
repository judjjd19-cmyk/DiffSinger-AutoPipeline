"""Journaled native data preparation jobs, including inference-only audio operations."""
import time
from pathlib import Path
from urllib.parse import quote
import requests
from .core import read, write

def get_retry(client,uri):
    for attempt in range(3):
        try:
            return client.get(uri)
        except (requests.ConnectionError,requests.Timeout):
            if attempt==2: raise
        except requests.HTTPError as exc:
            if exc.response.status_code not in (429,502,503,504) or attempt==2: raise
        time.sleep(2**attempt)

KINDS={"/training/dataset/prepare":"dataset_prepare",
       "/training/dataset/build":"dataset_build","/separate":"separate","/align":"align"}

def request_matches(actual,expected):
    # Pydantic includes upstream default fields in JobInfo.params.
    if isinstance(expected,dict):
        return isinstance(actual,dict) and all(k in actual and request_matches(actual[k],v) for k,v in expected.items())
    if isinstance(expected,list):
        return isinstance(actual,list) and len(actual)==len(expected) and all(request_matches(a,b) for a,b in zip(actual,expected))
    return actual==expected

def recover_job(client,state,path):
    submitted=state.get("submitted_at")
    if submitted is None:
        # Older journals without an explicit timestamp cannot safely identify a
        # lost submission from a matching historic request.
        return None
    kind=KINDS[state["endpoint"]]
    def eligible(j):
        return j.get("kind")==kind and j.get("created_at",0)>=submitted and j.get("id")
    live=get_retry(client,"/jobs")
    candidates={j["id"]:j for j in live if eligible(j)}
    history=get_retry(client,"/jobs/history?limit=200")
    for j in history.get("jobs",[]):
        if eligible(j) and j["id"] not in candidates:
            detail=get_retry(client,"/jobs/"+quote(j["id"],safe=""))
            candidates[j["id"]]=detail
    matches=[j for j in candidates.values() if request_matches(j.get("params"),state["request"])]
    if len(matches)!=1:
        return None
    state["id"]=matches[0]["id"]
    write(path,state)
    return matches[0]

def job(client,path,endpoint,body,retry_item_errors=False):
    if endpoint not in ("/training/dataset/prepare","/training/dataset/build","/separate","/align"):
        raise ValueError("Only data preparation endpoints are supported")
    # Preparation jobs are not covered by upstream run idempotency.
    if path.exists():
        old=read(path)
        if old["request"]!=body or old["endpoint"]!=endpoint:
            raise ValueError("Job request differs from journal")
        terminal=old.get("terminal",{})
        items=(terminal.get("result") or {}).get("items",[]) if retry_item_errors else []
        item_failed=bool(items) and all(not item.get("ok",False) for item in items)
        output_missing=False
        if terminal.get("status")=="done":
            data=terminal.get("result") or {}
            if endpoint=="/training/dataset/prepare" and data.get("count"):
                output_missing=any(not Path(p).is_file() for p in data.get("files",[]))
                output_missing=output_missing or not Path(body["out_dir"]).joinpath("transcriptions.csv").is_file()
            elif endpoint=="/training/dataset/build":
                output_missing=not Path(body["out_dir"]).joinpath("dataset.json").is_file()
            elif endpoint=="/separate" and retry_item_errors:
                # If the derivative needs recovery and no saved stem remains,
                # the successful server job no longer has a usable result.
                files=[p for i in items if i.get("ok") for p in i.get("files",{}).values()]
                output_missing=bool(files) and not any(Path(p).is_file() for p in files)
        if old.get("rejected") or terminal.get("status") in ("failed","cancelled") or item_failed or output_missing:
            # A failed/cancelled or definitively rejected job is not active.
            # A later explicit resume retries that operation only, retaining history.
            stamp=str(time.time_ns())
            history=path.with_name(path.stem+"-attempt-"+stamp+".json")
            if endpoint=="/training/dataset/prepare" and not old.get("rejected"):
                # Upstream preparation requires an empty output directory.
                # Preserve partial outputs, then restore completed recordings from
                # the upstream per-recording cache into the original output path.
                out=Path(body["out_dir"]).resolve()
                if out.parent!=path.parent.resolve():
                    raise ValueError("Preparation retry output is outside its job directory")
                if out.exists():
                    out.rename(out.with_name(out.name+"-attempt-"+stamp))
            path.replace(history)
    if path.exists():
        state=read(path)
        if state["request"]!=body or state["endpoint"]!=endpoint:
            raise ValueError("Job request differs from journal")
        if state.get("terminal"):
            return state["terminal"]
        if not state.get("id"):
            # Reattach only to a unique, matching request; never submit twice.
            result=recover_job(client,state,path)
            if result is None:
                return {"status":"uncertain","reason":"No unique matching upstream job; inspect history before recording its ID in the journal"}
        else:
            result=get_retry(client,"/jobs/"+quote(state["id"],safe=""))
    else:
        submitted=time.time()
        write(path,{"endpoint":endpoint,"request":body,"submitted_at":submitted})
        try:
            result=client.post(endpoint,body)
        except requests.HTTPError as exc:
            # A definite client-side rejection cannot have queued a job. Keep the
            # response in the journal, but do not poison future submissions.
            status=exc.response.status_code if exc.response is not None else None
            if status in (400,401,403,404,405,413,415,422):
                write(path,{"endpoint":endpoint,"request":body,"rejected":{"http_status":status,"detail":exc.response.text}})
                return {"status":"rejected","http_status":status,"detail":exc.response.text}
            raise
        ident=result.get("id")
        if not ident:
            raise RuntimeError("No upstream job ID; submission retained as uncertain")
        write(path,{"endpoint":endpoint,"request":body,"id":ident,"submitted_at":submitted})
    if result.get("status") in ("done","failed","cancelled"):
        state=read(path)
        state["terminal"]=result
        write(path,state)
    return result

