"""Local CPU retrieval over source-attributed technical references."""
import math
import re
from collections import Counter
from pathlib import Path

MVT="https://github.com/Megageorgio/mVocalToolkit/blob/9d1a32cd7d2c0a6a9929c7ba46715a3b5a69bb30/"
KNOWLEDGE=[
 {"id":"acoustic","source":MVT+"src/mvocaltoolkit/training/diffsinger.py","text":"Acoustic 음향 음색 발음 모델: DiffSinger predicts acoustic features conditioned on phonemes, timing and F0. Optional energy, breathiness, voicing and tension embeddings are controlled by variance settings. Native defaults disable these four."},
 {"id":"variance","source":MVT+"src/mvocaltoolkit/training/diffsinger.py","text":"Variance 길이 음정 표현 창법: default predicts duration and pitch. Optional energy, breathiness, voicing, tension. Native backend forbids energy, breathiness and voicing together because they are coupled. Match predicted tracks with acoustic conditioning. Continuous features are not explicit vibrato, belting or falsetto labels."},
 {"id":"vocoder","source":MVT+"src/mvocaltoolkit/training/vocoder.py","text":"Vocoder 보코더 음질 데이터: native PC-NSF-HiFiGAN fine-tuning requires original 44100 Hz WAV/FLAC, mono/stereo, at least 0.5 seconds and two distinct recordings. Under ten minutes triggers a limited-data warning, not a quality guarantee. No phoneme or note labels needed. Base is CC BY-NC-SA 4.0 and explicit acceptance is required. Native full preset is 2000 GAN steps unless overridden."},
 {"id":"labels","source":MVT+"src/mvocaltoolkit/training/preparation.py","text":"자동 라벨링 음소 음표 발음 호흡 타이밍 F0: WFL-ASR generates missing phone labels. GAME estimates missing notes. RMVPE extracts pitch or matching DS F0 is preserved. TextGrid and transcriptions.csv retain timing and notes. Existing timed labels are reused by default. Real automatic labeling accuracy needs evaluation."},
 {"id":"coverage","source":"https://github.com/openvpi/MakeDiffSinger/tree/main/acoustic_forced_alignment","text":"학습 데이터 양 음소 커버리지 발음 다양성: MakeDiffSinger recommends isolated clean vocals, sample rate above 32 kHz, short phrases around 5–15 seconds, dictionary phoneme coverage and supplementation of rare phones (e.g. fewer than 20 occurrences). These are preparation recommendations, not proof of a universal minimum dataset size."},
 {"id":"specials","source":"https://github.com/openvpi/DiffSinger/blob/ba031f6f2f969373b49a926cf8b007e9ae48834f/basics/base_binarizer.py","text":"AP SP 호흡 무음 음소 누락: native binarization checks phoneme dictionary coverage. Genuine timed breath and pause intervals must be labeled; do not relabel voiced audio merely to satisfy coverage. Train/validation split must have independent recordings."},
 {"id":"quality","source":"https://github.com/Soul-AILab/SoulX-Singer-Eval","text":"가창 평가 품질 음색 일치: singing evaluation uses SingMOS-Pro, WavLM speaker similarity and pitch/timing or lyric measures. Naturalness and similarity are not ground-truth technique labels or guarantees of a good trained voice. Reference text is necessary for meaningful CER/WER."},
 {"id":"assembly","source":MVT+"src/mvocaltoolkit/training/bank_compatibility.py","text":"ONNX OpenUtau 음원 은행 조립: acoustic and variance components retain their own token IDs, encoders and speaker embeddings. A compatible vocoder must match mel and sampling configuration. Metadata inspection is not an end-to-end rendering quality test."},
]

def tokens(text):
    words=re.findall(r"[^\W_]+",text.casefold(),flags=re.UNICODE)
    counts=Counter(words)
    for word in words:
        if any("\uac00"<=c<="\ud7a3" for c in word):
            counts.update("ko:"+word[i:i+2] for i in range(len(word)-1))
    return counts

def documents(cfg):
    yield from KNOWLEDGE
    for path in cfg.get("rag",{}).get("documents",[]):
        p=Path(path).expanduser().resolve()
        if p.suffix.lower() not in (".md",".txt") or not p.is_file() or p.stat().st_size>1_000_000:
            continue
        body=p.read_text(encoding="utf-8-sig",errors="replace")
        for i,start in enumerate(range(0,len(body),850)):
            yield {"id":"doc:"+p.name+":"+str(i+1),"source":p.name+"#passage-"+str(i+1),"text":body[start:start+1050]}

def retrieve(cfg,query):
    options=cfg.get("rag",{})
    if not options.get("enabled",True):
        return []
    q=tokens(query)
    if not q:
        return []
    docs=list(documents(cfg))
    vectors=[tokens(row["text"]) for row in docs]
    df=Counter(k for v in vectors for k in v)
    scored=[]
    for row,v in zip(docs,vectors):
        score=sum((1+math.log((len(docs)+1)/(df[k]+1)))*min(n,v[k]) for k,n in q.items() if k in v)/math.sqrt(max(1,sum(v.values())))
        if score>=float(options.get("min_score",.18)):
            scored.append((score,row))
    result=[]; used=0
    limit=min(4,max(0,int(options.get("top_k",3))))
    budget=min(2800,max(0,int(options.get("max_chars",1600))))
    for score,row in sorted(scored,key=lambda p:(-p[0],p[1]["id"])):
        if len(result)>=limit or budget-used<160:
            break
        chunk=row["text"][:budget-used]
        result.append({**row,"text":chunk})
        used+=len(chunk)
    return result
