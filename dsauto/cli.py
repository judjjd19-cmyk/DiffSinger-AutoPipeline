import argparse
import json
from .core import load_config,current_plan

def run_project(cfg,start=False,loop=False,refresh=False):
    from .pipeline import advance, RUNNING
    import time
    result=advance(cfg,start,refresh)
    while start and loop and result.get("status") in RUNNING:
        print(json.dumps({"status":result["status"],"model":result.get("model"),"role":result.get("role")},ensure_ascii=False),flush=True)
        time.sleep(max(5,min(120,int(cfg.get("optimization",{}).get("poll_seconds",30)))))
        result=advance(cfg,True)
    return result

def interactive(base):
    from .conversation import chat, effective_config, approve
    print("Discuss the voice and training goal. /review = analyze data, /approve REVIEW_ID = approve and run, /quit = exit.")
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
            elif message.startswith("/approve "):
                cfg=effective_config(base)
                print(json.dumps(approve(cfg,message.split(maxsplit=1)[1]),ensure_ascii=False))
                return run_project(cfg,True,True)
            elif message=="/approve":
                print("Use /approve followed by the exact review_id from /review.")
            else:
                result=chat(base,message)
                print("AI:",result["reply"])
                if result["status"]=="draft_revised":
                    print(json.dumps(result["draft"],ensure_ascii=False,indent=2))
        except (ValueError,FileNotFoundError) as exc:
            print("Cannot continue:",str(exc))


def main():
    p = argparse.ArgumentParser(prog="dsauto")
    p.add_argument("command",choices=["chat","review","approve","run","plan","discover","acquire","select","workflow","status","gaps","rediscover","vocoder","strategy","tune","decide","optimize"])
    p.add_argument("config")
    p.add_argument("--role",choices=["joint","acoustic","variance"],default="joint")
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--start",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--loop",action="store_true",help="Poll and advance optimize in the current process")
    p.add_argument("--message",help="One conversational turn; omit for interactive terminal mode")
    p.add_argument("--review-id",help="Exact review identifier explicitly accepted by user")
    p.add_argument("--run-id",help="Existing toolkit training run ID for decide")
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
        result = select(cfg)
    elif args.command=="workflow":
        from .mvt import workflow
        result = workflow(cfg,args.role,args.start)
    elif args.command=="gaps":
        from .feedback import gaps
        result = gaps(cfg)
    elif args.command=="rediscover":
        from .feedback import search_gaps
        result = search_gaps(cfg)
    elif args.command=="vocoder":
        from .feedback import vocoder
        result = vocoder(cfg,args.start)
    elif args.command=="strategy":
        from .strategy import strategy
        result = strategy(cfg,args.role)
    elif args.command=="tune":
        from .experiments import tune
        result = tune(cfg,args.start)
    elif args.command=="optimize":
        from .optimizer import optimize
        import time
        result = optimize(cfg,args.start)
        active = {"training_trial","resuming_trial","evaluating_trial","training_final","resuming_final","retrying_final","evaluating_final","exporting"}
        while args.start and args.loop and result.get("status") in active:
            print(json.dumps({"status":result["status"],"identity":result["identity"]}),flush=True)
            time.sleep(max(5,min(120,int(cfg.get("optimization",{}).get("poll_seconds",30)))))
            result = optimize(cfg,True)
    elif args.command=="decide":
        from .experiments import act
        from .mvt import Toolkit
        from .core import work, write
        from urllib.parse import quote
        if not args.run_id:
            p.error("decide requires --run-id")
        client = Toolkit(cfg)
        run = client.get("/training/runs/"+quote(args.run_id,safe=""))
        result = act(cfg,args.role,run,args.start)
        write(work(cfg)/"decision.json",result)
    else:
        from .mvt import status
        result = status(cfg,args.role,args.resume)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if isinstance(result,dict) and (str(result.get("status","")).startswith("blocked_") or result.get("status")=="awaiting_approval"):
        raise SystemExit(1)

if __name__=="__main__":
    main()
