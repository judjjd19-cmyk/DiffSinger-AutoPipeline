import argparse
import json
from .core import load_config,current_plan

def main():
    p = argparse.ArgumentParser(prog="dsauto")
    p.add_argument("command",choices=["plan","discover","acquire","select","workflow","status","gaps","rediscover","vocoder"])
    p.add_argument("config")
    p.add_argument("--role",choices=["joint","acoustic","variance"],default="joint")
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--start",action="store_true")
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.command=="plan":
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
    else:
        from .mvt import status
        result = status(cfg,args.role,args.resume)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
