import argparse
import json
from .core import load_config,current_plan

def main():
    p = argparse.ArgumentParser(prog="dsauto")
    p.add_argument("command",choices=["run","plan","discover","acquire","select","workflow","status","gaps","rediscover","vocoder","strategy","tune","decide","optimize"])
    p.add_argument("config")
    p.add_argument("--role",choices=["joint","acoustic","variance"],default="joint")
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--start",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--loop",action="store_true",help="Poll and advance optimize in the current process")
    p.add_argument("--run-id",help="Existing toolkit training run ID for decide")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.command=="run":
        from .pipeline import advance, RUNNING
        import time
        result = advance(cfg,args.start,args.refresh)
        while args.start and args.loop and result.get("status") in RUNNING:
            print(json.dumps({"status":result["status"],"model":result.get("model"),"role":result.get("role")}),flush=True)
            time.sleep(max(5,min(120,int(cfg.get("optimization",{}).get("poll_seconds",30)))))
            result = advance(cfg,True)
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
    if isinstance(result,dict) and str(result.get("status","")).startswith("blocked_"):
        raise SystemExit(1)

if __name__=="__main__":
    main()
