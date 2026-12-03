"""Optional supervised recording-level style classifier.
No fake technique labels, no modifications to official DiffSinger.
"""
import math
from pathlib import Path
from .core import read, write, work, digest, file_hash
from .evaluation import style_features, SCALES

def fit_and_score(cfg,plan,records):
    opts=cfg.get("technique",{})
    if not opts.get("manifest"):
        return records,{"status":"disabled","reason":"No human-annotated technique manifest"}
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, classification_report
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    manifest_path=Path(opts["manifest"]).expanduser().resolve()
    examples=read(manifest_path)
    if not isinstance(examples,list):
        raise ValueError("Technique manifest must be an array")
    group_ids={g["id"] for g in plan["groups"]}
    cache_root=work(cfg)/"technique-features"
    cache_root.mkdir(exist_ok=True)
    keys=list(SCALES)
    def vector(path,h=None):
        p=Path(path)
        h=h or file_hash(p)
        cache=cache_root/(h+".json")
        if cache.exists():
            f=read(cache)
        else:
            f=style_features(p);write(cache,f)
        return [float(f[k]) if f[k] is not None else np.nan for k in keys]
    x=[];y=[];singers=[];seen=set()
    for ex in examples:
        if ex.get("training_allowed") is not True or not ex.get("license_evidence") or not ex.get("singer"):
            raise ValueError("Technique examples require source permission and identified singer")
        if cfg.get("commercial") and ex.get("commercial_allowed") is not True:
            raise ValueError("Technique example not approved for commercial use")
        label=ex["group"]
        if label not in group_ids:
            raise ValueError("Technique label is not a current goal group: "+label)
        path=(manifest_path.parent/ex["path"]).resolve()
        h=file_hash(path)
        if h in seen:
            raise ValueError("Duplicate technique reference recording")
        seen.add(h)
        x.append(vector(path,h));y.append(label);singers.append(ex["singer"])
    classes=sorted(set(y))
    if len(classes)<2 or set(classes)!=group_ids:
        return records,{"status":"insufficient_labels","reason":"Every goal group needs annotated examples; at least two classes"}
    # No singer appears on both sides of a validation fold. No same recording duplicate.
    n=min(5,len(set(singers)),min(len({s for s,l in zip(singers,y) if l==k}) for k in classes))
    if n<2:
        return records,{"status":"insufficient_singers","reason":"Each class must occur in at least two distinct singers"}
    x=np.asarray(x,dtype=float);y=np.asarray(y);groups=np.asarray(singers)
    def model():
        return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                             StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42))
    cv=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=42)
    pred=np.empty(len(y),dtype=object);seen_rows=set()
    for train,test in cv.split(x,y,groups):
        if set(y[train])!=set(classes):
            return records,{"status":"insufficient_fold_coverage","reason":"A singer-disjoint fold lacks a training class"}
        clf=model().fit(x[train],y[train])
        pred[test]=clf.predict(x[test]);seen_rows.update(test.tolist())
    if len(seen_rows)!=len(y):
        raise RuntimeError("Incomplete held-out predictions")
    f1=float(f1_score(y,pred.tolist(),labels=classes,average="macro",zero_division=0))
    report={"status":"validated","macro_f1":f1,"folds":n,"examples":len(y),"singers":len(set(singers)),
            "per_class":classification_report(y,pred.tolist(),labels=classes,output_dict=True,zero_division=0),
            "scope":"supervised acoustic-feature baseline; not phoneme/frame technique recognition"}
    threshold=float(opts.get("min_macro_f1",0.65))
    if not 0<=threshold<=1:
        raise ValueError("min_macro_f1 must be in [0,1]")
    if f1<threshold:
        report["status"]="below_threshold";return records,report
    clf=model().fit(x,y)
    # Scoring a training reference is not out-of-sample evidence. Exclude such scores.
    scored=[]
    for r in records:
        if r["id"] in seen:
            scored.append(r);continue
        v=vector(r["path"],r["id"])
        probs=clf.predict_proba([v])[0]
        scored.append({**r,"technique_scores":dict(zip(clf.classes_.tolist(),probs.tolist()))})
    return scored,report
