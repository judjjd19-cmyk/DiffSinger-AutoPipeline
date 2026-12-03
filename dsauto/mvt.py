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
        r.raise_for_status()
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
        for d in client.get("/datasets?"+urlencode({"language":lang}))["datasets"]:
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
        catalog = client.get("/datasets")["datasets"]
        item = next((x for x in catalog if x["id"] == ident),None)
        lic = (item or {}).get("license") or {}
        if lic.get("training") is not True or (cfg.get("commercial") and lic.get("commercial") is not True):
            raise ValueError("Catalog does not permit requested use: "+ident)
        key = digest({"id":ident,"license":license_data,"evidence":approval["license_evidence"]})
        if key in state:
            if state[key].get("job_id"):
                state[key]["job"] = client.get("/jobs/"+quote(state[key]["job_id"],safe=""))
                write(state_path,state)
            continue
        if item.get("installed"):
            state[key] = {"id":ident,"license":license_data,"path":item.get("path"),"status":"already_installed"}
            write(state_path,state)
            continue
        state[key] = {"id":ident,"license":license_data,"status":"submission_pending"}
        write(state_path,state)
        job = client.post(uri+"/download",{"accept_license":True})
        state[key].update({"job_id":job.get("id") or job.get("job_id"),"job":job,"status":"submitted"})
        write(state_path,state)
    return state

def workflow(cfg, role, start=False):
    client = Toolkit(cfg)
    root = work(cfg)
    selected = read(root/"selection.json")
    if selected["plan_key"] != current_plan(cfg)["key"]:
        raise ValueError("Selection is stale; run select again")
    sources = selected["workflow_sources"][role]
    if not sources:
        raise ValueError("No authorized selected sources for role "+role)
    settings = dict(cfg.get("workflow",{}))
    if settings.get("vocoder_training"):
        raise ValueError("Use standalone vocoder command so clean original data is selected separately")
    name = settings.pop("name","voice")+"-"+role
    if cfg.get("strategy",{}).get("enabled",True):
        from .strategy import strategy, merge_settings
        policy = strategy(cfg,role)
        settings["device"] = policy["hardware"]["device"]
        settings["training"] = merge_settings(settings.get("training",{}),policy["settings"])
    # No LLM-generated paths or executable commands enter this request.
    req = {**settings,"project_dir":str(root/"training"),"name":name,"sources":sources,
           "prepare":True,"acoustic":role in ("joint","acoustic"),"variance":role in ("joint","variance")}
    (root/"training").mkdir(exist_ok=True)
    check = client.post("/training/workflows/check",req)
    write(root/("workflow-"+role+"-request.json"),{"request":req,"check":check})
    if not start or check.get("ok") is not True:
        return check
    features = client.get("/training/features")
    if features.get("idempotent_workflow_registration") is not True:
        raise RuntimeError("Toolkit lacks idempotent workflow registration; upgrade before starting")
    key = digest(req)
    state_path = root/("workflow-"+role+".json")
    if state_path.exists():
        old = read(state_path)
        if old["key"] != key:
            raise ValueError("Existing workflow differs; use a new work_dir for a new training run")
        # Look up an existing registration before replay, including after lost replies.
        try:
            result = client.get("/training/workflows/registrations/"+key)
        except requests.HTTPError as e:
            if e.response.status_code != 404:
                raise
        else:
            write(state_path,{"key":key,"request":req,"result":result})
            return result
    write(state_path,{"key":key,"request":req})
    result = client.post("/training/workflows",req,{"Idempotency-Key":key})
    write(state_path,{"key":key,"request":req,"result":result})
    return result

def status(cfg,role,resume=False):
    root = work(cfg)
    path = root/("workflow-"+role+".json")
    state = read(path)
    client = Toolkit(cfg)
    result = client.get("/training/workflows/registrations/"+state["key"])
    if resume:
        ident = result.get("id") or result.get("workflow_id")
        if not ident:
            raise ValueError("No workflow ID in registration response")
        result = client.post("/training/workflows/"+quote(ident,safe="")+"/resume",{})
    state["result"] = result
    write(path,state)
    return result
