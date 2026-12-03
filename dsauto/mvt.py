import os
from urllib.parse import quote
import requests
from .core import work, read, write, digest, current_plan

class Toolkit:
    def __init__(self, cfg):
        settings = cfg.get("mvt",{})
        self.url = settings.get("url","http://127.0.0.1:8765").rstrip("/")
        key = os.environ.get(settings.get("token_env","DSAUTO_MVT_TOKEN"))
        self.headers = {"Authorization":"Bearer "+key} if key else {}
    def request(self, method, path, body=None, headers=None):
        r = requests.request(method,self.url+path,json=body,headers={**self.headers,**(headers or {})},timeout=60)
        try:
            r.raise_for_status()
        except requests.HTTPError as exc:
            raise requests.HTTPError(str(exc)+"; "+r.text[:2000],response=r,request=r.request) from exc
        return r.json()
    def get(self,path):
        return self.request("GET",path)
    def post(self,path,body,headers=None):
        return self.request("POST",path,body,headers)

def discover(cfg, plan):
    from urllib.parse import urlencode
    client = Toolkit(cfg)
    found = {}
    for lang in cfg["languages"]:
        for d in client.get("/datasets?"+urlencode({"language":lang})):
            found[d["id"]] = d
    candidates = []
    for d in found.values():
        lic = d.get("license") or {}
        if lic.get("training") is not True or (cfg.get("commercial") and lic.get("commercial") is not True):
            continue
        candidates.append(d)
    # Catalog metadata is evidence of catalog claims, not an independent legal opinion.
    results = {"catalog":candidates,"search_queries":plan["search_queries"],"external_candidates":[]}
    for query in plan["search_queries"][:12]:
        try:
            r = requests.get("https://huggingface.co/api/datasets",params={"search":query,"limit":20,"full":"true"},timeout=20)
            r.raise_for_status()
            for row in r.json():
                ident = row.get("id")
                if not ident or any(x["id"] == ident for x in results["external_candidates"]):
                    continue
                results["external_candidates"].append({"id":ident,"url":"https://huggingface.co/datasets/"+ident,"tags":row.get("tags",[]),"approval":"unverified; review audio rights and dataset card before acquisition"})
        except (requests.RequestException,ValueError) as e:
            results.setdefault("search_errors",[]).append({"query":query,"error":str(e)})
    write(work(cfg)/"discovery.json",results)
    return results

def acquire(cfg):
    client = Toolkit(cfg)
    state_path = work(cfg)/"acquisitions.json"
    state = read(state_path) if state_path.exists() else {}
    for approval in cfg.get("approved_catalog",[]):
        ident = approval["id"]
        if not approval.get("license_evidence") or approval.get("accept_license") is not True:
            raise ValueError("Missing explicit license approval for "+ident)
        uri = "/datasets/"+quote(ident,safe="")
        license_data = client.get(uri+"/license")
        # Get current training/commercial flags from catalog, not LLM text.
        catalog = client.get("/datasets")
        item = next((x for x in catalog if x["id"] == ident),None)
        lic = (item or {}).get("license") or {}
        if lic.get("training") is not True or (cfg.get("commercial") and lic.get("commercial") is not True):
            raise ValueError("Catalog does not permit requested use: "+ident)
        key = digest({"id":ident,"license":license_data,"evidence":approval["license_evidence"]})
        if item.get("installed"):
            state[key] = {"id":ident,"license":license_data,"path":item.get("path"),"status":"already_installed"}
            write(state_path,state)
            continue
        if key in state:
            old=state[key]
            if old.get("job_id"):
                current=client.get("/jobs/"+quote(old["job_id"],safe=""))
                old["job"]=current
                old["status"]=current["status"]
                if current["status"]=="done":
                    old["path"]=(current.get("result") or {}).get("path")
                write(state_path,state)
                if current["status"] not in ("failed","cancelled"):
                    continue
            elif old.get("status")!="rejected":
                # Unknown submission outcome: never download twice.
                continue
        if item.get("manual_download") or not item.get("sources"):
            state[key]={"id":ident,"license":license_data,"status":"manual_download","url":item.get("manual_download") or item.get("homepage")}
            write(state_path,state)
            continue
        state[key] = {"id":ident,"license":license_data,"status":"submission_pending"}
        write(state_path,state)
        try:
            job = client.post(uri+"/download",{"accept_license":True})
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (400,401,403,404,409,422):
                state[key].update(status="rejected",error=exc.response.text)
                write(state_path,state)
                continue
            raise
        state[key].update({"job_id":job.get("id") or job.get("job_id"),"job":job,"status":"submitted"})
        write(state_path,state)
    return state

