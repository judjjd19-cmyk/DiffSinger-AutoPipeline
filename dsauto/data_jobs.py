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
        if old.get("rejected") or terminal.get("status") in ("failed","cancelled") or item_failed:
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
            # A lost reply may have queued the operation. Do not blindly duplicate it.
            return {"status":"uncertain","reason":"Inspect upstream job history and record its ID in the journal"}
        result=get_retry(client,"/jobs/"+quote(state["id"],safe=""))
    else:
        write(path,{"endpoint":endpoint,"request":body})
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
        write(path,{"endpoint":endpoint,"request":body,"id":ident})
    if result.get("status") in ("done","failed","cancelled"):
        state=read(path)
        state["terminal"]=result
        write(path,state)
    return result

