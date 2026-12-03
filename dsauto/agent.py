import json
import gc
import math
import os
import requests
from .core import digest, plan_key, work, read, write

SYSTEM = """You plan singing-model datasets. Return one JSON object, no markdown.
Do not invent source names, licenses, training results or measured accuracy.
Interpret any user goal without character-specific assumptions.
Create 1-12 groups, each with id, language (exactly one of the supplied codes),
audio_description (English, audible characteristics rather than artist name),
weight (positive relative priority). Ensure every requested language is represented.
Also return search_queries (English dataset search phrases), exclusions (strings),
and rationale (string). Weights are provisional allocation priorities, not proven optimal
training ratios. For rap include rhythm, diction and delivery rather than fabricated notes.
Do not put instructions, code or file paths in the result."""

def extract_json(text):
    dec = json.JSONDecoder()
    for i, c in enumerate(text):
        if c != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("LLM did not return a JSON object")

def complete(cfg, messages):
    settings = cfg.get("llm", {})
    backend = settings.get("backend", "transformers")
    model = settings.get("model", "Qwen/Qwen3.5-9B")
    if backend == "openai":
        url = settings.get("base_url", "http://127.0.0.1:8080/v1").rstrip("/")
        key = os.environ.get(settings.get("api_key_env", "DSAUTO_LLM_API_KEY"))
        headers = {"Authorization": "Bearer " + key} if key else {}
        res = requests.post(url + "/chat/completions", headers=headers, json={
            "model":model,"messages":messages,"temperature":0.1,"max_tokens":int(settings.get("max_new_tokens",4096))}, timeout=180)
        res.raise_for_status()
        return res.json()["choices"][0]["message"]["content"]
    if backend != "transformers":
        raise ValueError("Unknown LLM backend")
    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig
    device = settings.get("device", "auto")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        device = "cuda:0"
    quant = settings.get("quantization", "nf4" if model=="Qwen/Qwen3.5-9B" else "none")
    if quant not in ("nf4","none"):
        raise ValueError("quantization must be nf4 or none")
    if quant=="nf4" and not device.startswith("cuda"):
        raise RuntimeError("Default 9B NF4 planner requires a CUDA GPU (T4 or better); use an explicit alternative backend on CPU")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    revision=settings.get("revision","main")
    cfg_model=AutoConfig.from_pretrained(model,revision=revision,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(model,revision=revision,trust_remote_code=False)
    qwen35=cfg_model.model_type=="qwen3_5"
    template={}
    if qwen35:
        template["enable_thinking"]=bool(settings.get("enable_thinking",False))
    prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**template)
    inputs=tok(prompt,return_tensors="pt",add_special_tokens=False)
    max_context=int(settings.get("context_tokens",8192))
    max_new=int(settings.get("max_new_tokens",4096))
    if not 1<=max_new<max_context:
        raise ValueError("Invalid planning context or output budget")
    # max_new_tokens is a ceiling, not a requirement. Keep the full actual
    # conversation input and fit the generation to the remaining context.
    remaining=max_context-inputs["input_ids"].shape[1]
    if remaining<128:
        raise ValueError("Planning input exhausts configured context; shorten retrieved context or increase context_tokens")
    max_new=min(max_new,remaining)
    # Transformers can automatically fetch fused hub kernels after loading weights.
    # Opt out unless explicitly requested: their Triton/SM requirements are independent
    # of the supported NF4 and SDPA backends (notably on Turing/T4).
    kwargs={"dtype":dtype,"revision":revision,"trust_remote_code":False,
            "use_kernels":bool(settings.get("use_kernels",False))}
    if quant=="nf4":
        kwargs["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        kwargs["device_map"]={"":device}
        kwargs["attn_implementation"]="sdpa"
    # The official 9B repository has the full multimodal config; use its native
    # model class with text-only inputs, rather than assuming a text config.
    cls=AutoModelForImageTextToText if qwen35 else AutoModelForCausalLM
    net=None;out=None
    try:
        net=cls.from_pretrained(model,**kwargs).eval()
        if quant=="nf4":
            if not getattr(net,"is_loaded_in_4bit",False):
                raise RuntimeError("Requested 4-bit loading was not applied")
        else:
            net=net.to(device)
        inputs=inputs.to(device)
        with torch.inference_mode():
            out=net.generate(**inputs,max_new_tokens=max_new,do_sample=False,pad_token_id=tok.eos_token_id)
        answer=tok.decode(out[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        if "</think>" in answer:
            answer=answer.rsplit("</think>",1)[-1].strip()
        return answer
    finally:
        del net,out,inputs,tok
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

def validate(obj, cfg):
    groups = obj.get("groups")
    if not isinstance(groups,list) or not 1 <= len(groups) <= 12:
        raise ValueError("Invalid group count")
    ids, langs, descs = set(), set(), set()
    for g in groups:
        if not isinstance(g,dict):
            raise ValueError("Coverage group must be an object")
        gid, lang, desc = g.get("id"), g.get("language"), g.get("audio_description")
        # IDs are opaque internal keys. Both JSON integer and string identifiers
        # have the same meaning; canonicalize at the model boundary.
        if type(gid) is int:
            gid = str(gid)
        if isinstance(gid,str):
            gid = gid.strip()
        if isinstance(desc,str):
            desc = desc.strip()
        if not isinstance(gid,str) or not gid:
            raise ValueError("Invalid coverage group identifier")
        if gid in ids:
            raise ValueError("Duplicate coverage group identifier: "+gid)
        if not isinstance(lang,str) or lang not in cfg["languages"]:
            raise ValueError("Unsupported coverage group language")
        if not isinstance(desc,str) or not desc or (lang,desc) in descs:
            raise ValueError("Invalid or duplicate coverage group description")
        try:
            if isinstance(g.get("weight"),bool):
                raise ValueError("Boolean weight")
            weight = float(g.get("weight"))
        except (TypeError,ValueError,OverflowError) as exc:
            raise ValueError("Invalid coverage group weight") from exc
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid coverage group weight")
        ids.add(gid); langs.add(lang); descs.add((lang,desc))
        g.update(id=gid,audio_description=desc,weight=weight)
    if set(cfg["languages"]) != langs:
        raise ValueError("Plan omits a requested language")
    for k in ("search_queries","exclusions"):
        if not isinstance(obj.get(k),list) or not all(isinstance(x,str) and x.strip() for x in obj[k]):
            raise ValueError("Invalid " + k)
    # Scale before summation to avoid overflow for otherwise finite weights.
    largest=max(g["weight"] for g in groups)
    total=sum(g["weight"]/largest for g in groups)
    for g in groups:
        g["target_seconds"]=round(float(cfg["budget_hours"])*3600*(g["weight"]/largest)/total,2)
    return obj

def plan(cfg, refresh=False):
    path = work(cfg)/"plan.json"
    key = plan_key(cfg)
    if path.exists() and not refresh:
        old = read(path)
        if old["key"] == key:
            return old
    messages = [{"role":"system","content":SYSTEM},{"role":"user","content":json.dumps({"goal":cfg["goal"],"languages":cfg["languages"],"budget_hours":cfg["budget_hours"]},ensure_ascii=False)}]
    response_path=work(cfg)/"plan_response.json"
    result=None
    if response_path.exists() and not refresh:
        previous=read(response_path)
        if previous.get("key")==key:
            try:
                result=validate(extract_json(previous["response"]),cfg)
            except (ValueError,TypeError,KeyError,OverflowError):
                pass
    if result is None:
        raw = complete(cfg,messages)
        write(response_path, {"key":key,"response":raw})
        result = validate(extract_json(raw),cfg)
    result["key"] = key
    write(path,result)
    return result
