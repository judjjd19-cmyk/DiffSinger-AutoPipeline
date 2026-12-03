import argparse
import json
from .core import load_config,current_plan

def run_project(cfg,start=False,loop=False,refresh=False):
    from .pipeline import advance, RUNNING
    import time
    from .core import work,write,read
    import traceback
    def step(begin,refresh_plan=False):
        try:
            return advance(cfg,begin,refresh_plan)
        except Exception as exc:
            root=work(cfg)
            state=root/"data_pipeline_state.json"
            active_state=read(state) if state.exists() else {}
            started=active_state.get("started",False)
            # Preserve approval and jobs. An exception is not proof that an
            # upstream job stopped. Save its real traceback for explicit resume.
            previous_path=root/"data_pipeline_report.json"
            previous=read(previous_path) if previous_path.exists() else {}
            if started and previous.get("snapshot")==active_state.get("snapshot"):
                result={k:v for k,v in previous.items() if k not in ("job","role","source","stage")}
            else:
                result={}
            result.update(status="interrupted_data_pipeline",error_type=type(exc).__name__,
                          reason=str(exc),traceback=traceback.format_exc(),started=started)
            write(root/"data_pipeline_report.json",result)
            return result
    result=step(start,refresh)
    while start and loop and result.get("status") in RUNNING:
        print(json.dumps({"status":result["status"],"model":result.get("model"),"role":result.get("role")},ensure_ascii=False),flush=True)
        time.sleep(max(5,min(120,int(cfg.get("pipeline",{}).get("poll_seconds",30)))))
        result=step(True)
    return result

def interactive(base):
    from .conversation import chat, effective_config, approve
    from requests import RequestException
    print("Discuss the voice and dataset goal. /review = analyze data, /approve REVIEW_ID = approve and run, /resume = resume the approved run, /quit = exit.")
    while True:
        try:
            message=input("You: ").strip()
        except (EOFError,KeyboardInterrupt):
            return {"status":"discussion_saved"}
        if not message:
            continue
        if message=="/quit":
            return {"status":"discussion_saved"}
        try:
            if message=="/review":
                result=run_project(effective_config(base))
                print(json.dumps(result,ensure_ascii=False,indent=2))
            elif message=="/resume":
                result=run_project(effective_config(base),True,True)
                print(json.dumps(result,ensure_ascii=False,indent=2))
            elif message.startswith("/approve "):
                cfg=effective_config(base)
                print(json.dumps(approve(cfg,message.split(maxsplit=1)[1]),ensure_ascii=False))
                result=run_project(cfg,True,True)
                print(json.dumps(result,ensure_ascii=False,indent=2))
            elif message=="/approve":
                print("Use /approve followed by the exact review_id from /review.")
            else:
                result=chat(base,message)
                print("AI:",result["reply"])
                if result["status"]=="draft_revised":
                    print(json.dumps(result["draft"],ensure_ascii=False,indent=2))
        except (ValueError,OSError,RuntimeError,ImportError,RequestException) as exc:
            print("Cannot continue:",str(exc))


def main():
    p = argparse.ArgumentParser(prog="dsauto")
    p.add_argument("command",choices=["chat","review","approve","run","plan","discover","acquire","select","status","gaps","rediscover"])
    p.add_argument("config")
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--start",action="store_true")
    p.add_argument("--loop",action="store_true",help="Poll data preparation jobs")
    p.add_argument("--message",help="One conversational turn; omit for interactive terminal mode")
    p.add_argument("--review-id",help="Exact review identifier explicitly accepted by user")
    args = p.parse_args()
    from .conversation import chat, effective_config, approve
    base=load_config(args.config)
    cfg=effective_config(base)
    if args.command=="chat":
        result=chat(base,args.message) if args.message is not None else interactive(base)
    elif args.command=="review":
        result=run_project(cfg,False,False,args.refresh)
    elif args.command=="approve":
        if not args.review_id:
            p.error("approve requires --review-id from the current review")
        result=approve(cfg,args.review_id)
        if args.start:
            print(json.dumps(result,ensure_ascii=False),flush=True)
            result=run_project(cfg,True,args.loop)
    elif args.command=="run":
        result=run_project(cfg,args.start,args.loop,args.refresh)
    elif args.command=="plan":
        from .agent import plan
        result = plan(cfg,args.refresh)
    elif args.command=="discover":
        from .mvt import discover
        result = discover(cfg,current_plan(cfg))
    elif args.command=="acquire":
        from .mvt import acquire
        result = acquire(cfg)
    elif args.command=="select":
        from .select import select
        from .pipeline import target_config
        cfg,_=target_config(cfg)
        result = select(cfg)
    elif args.command=="gaps":
        from .feedback import gaps
        result = gaps(cfg)
    elif args.command=="rediscover":
        from .feedback import search_gaps
        result = search_gaps(cfg)
    else:
        from .core import read,work
        report=work(cfg)/"data_pipeline_report.json"
        result=read(report) if report.exists() else {"status":"not_started"}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if isinstance(result,dict) and (str(result.get("status","")).startswith("blocked_") or result.get("status") in ("awaiting_approval","uncertain_native_job","interrupted_data_pipeline")):
        raise SystemExit(1)

if __name__=="__main__":
    main()
