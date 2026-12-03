# DiffSinger-AutoPipeline

Runtime-independent, user-supplied-data singing-model production agent. Natural-language goal + authorized recordings → evidence-based data readiness and supplementation report → native preparation → acoustic and variance optimization → checked OpenUtau voicebank. Dataset discovery/download are optional standalone utilities, not part of the default agent.

## Install
Python 3.10+; install PyTorch appropriate for your device first.
```sh
pip install -e ".[audio,llm,quality]"
uv tool install git+https://github.com/Megageorgio/mVocalToolkit
mvt serve --no-update
```
Run the toolkit on the same machine (or shared filesystem). Install and start it separately; this project does not install engines into its own Python environment. To avoid unexpected upstream updates, pin the toolkit to an inspected commit in production.

## Default: supplied recordings to voicebank
Copy example.json outside the repository, edit the natural-language goal and register authorized source folders. Use clean isolated WAV/FLAC with identified speaker and language; specify target_speaker when several speakers are registered. No character-specific defaults. No automatic external audio collection.

```sh
dsauto chat project.json                  # interactive discussion; no training
# In chat: /review to analyze supplied audio and display the plan and review_id.
# In chat: /approve REVIEW_ID to approve that exact review and run automatically.
```

For notebooks or non-interactive environments use one-shot commands:

```sh
dsauto chat project.json --message "Describe or revise the intended voice"
dsauto review project.json                 # actual analysis, readiness and training plan
dsauto approve project.json --review-id REVIEW_ID --start --loop
```

`review` is also available as `run project.json` without `--start`. `approve` without `--start` saves the approval; `run project.json --start --loop` then executes it. New integrated runs require explicit approval of the reviewed plan and staged corpus. Previously started projects can resume with `run --start --loop` without a new approval. Conversation, reviewed selection and approval are saved under work_dir as `conversation.json`, `review.json`, and `approval.json`. A revised plan or fresh review invalidates the old approval. Training uses the reviewed selection, not a fresh LLM decision. The registered sources and permission fields cannot be changed by the model. The standalone low-level workflow/optimize commands are manual interfaces, separate from this integrated approval path.

The agent generates a plan, analyzes/allocates supplied audio, reports readiness for each model, and starts native preparation only after the requested corpus passes the configurable readiness policy. The defaults are 80% of each provisional goal-group duration and four distinct recordings per language, not universal research-backed thresholds. Missing source labels trigger native labeling rather than automatic rejection. The native dataset builder produces actual labels/dictionaries and data reports; the agent checks retained audio and explicit target phonemes, freezes holdout by **original recording**, generates the native training specs, runs both acoustic and variance optimization, evaluates/exports, then uses checked upstream component assembly. No prepared run-spec JSON or manual intermediate commands are required for the integrated flow. Native variance inference uses a generated held-out DS case when the necessary note/phoneme/target tracks exist; otherwise the report discloses native-loss-only evaluation. Set readiness.require_variance_render=true to block this fallback.

Read work/data_readiness.json for missing language/style recordings, seconds and rejected files; work/pipeline_report.json for preparation, training and export outcomes. When data is insufficient before training, add recordings to the registered folders and rerun. If preparation has already revealed insufficient data, supplement the source folders and run `review --refresh`, then approve the new review before starting; existing completed work is retained, not deleted. Changed active training projects require a new work_dir. Data/labels and model artifacts stay outside Git. Default corpus is shared by Acoustic and Variance; set pipeline.shared_corpus=false for separate authorized roles. Target-speaker metadata and clean-vocal flags are supplied by the user; automatic singer identity, separation of mixed music in this integrated path and precise style classification are not guaranteed. A compatible pretrained vocoder is used by default; custom exported vocoder can be supplied via pipeline.vocoder_export. Independent vocoder training remains optional, not automatically executed by run. Native mVocalToolkit must be running and the same filesystem accessible. Backend errors and missing data are reported rather than bypassed.

### Source example
```json
{"folder":"./authorized-vocals","speaker":"target","language":"en","roles":["acoustic","variance"],"training_allowed":true,"license_evidence":"My authorized recording set","clean_vocal":true}
```

### Optional standalone commands
```sh
dsauto plan project.json
dsauto discover project.json
dsauto acquire project.json
dsauto select project.json
dsauto gaps project.json
dsauto rediscover project.json
dsauto workflow project.json --role joint
dsauto workflow project.json --role joint --start
dsauto status project.json --role joint
dsauto status project.json --role joint --resume
```
Plan and discover do not download audio. Acquisition only accepts explicitly approved catalog IDs and recorded license evidence. Download jobs are journaled; inspect a job before retrying uncertain submissions. Source folders must be registered with explicit speaker, language, permission and permitted training roles. Catalog downloads need explicit folder/speaker metadata before selection; the tool never invents speaker identities. Re-run selection to reuse cached analysis and update coverage.

Default LLM: Qwen3.5-9B, loaded with bitsandbytes NF4 double quantization and FP16 compute on CUDA (T4 or better). Default context budget is 8192 tokens with up to 4096 generated tokens, non-thinking mode. The original official weights are downloaded and quantized at load time; disk download is not 4-bit. No silent downgrade or CPU fallback. Set llm.backend=openai for an OpenAI-compatible endpoint, including a local llama.cpp/Ollama compatible server. Keys are read from environment variables, not config. Local planner weights and CUDA cache are released before audio analysis, including the integrated runner. Set llm.quantization=none explicitly for an alternative nonquantized local model, or use llm.backend=openai with a compatible external endpoint. Actual T4 loading and inference have not been tested.

Audio analysis uses CLAP text/audio comparisons over recording windows, plus signal statistics and pYIN estimates. CLAP cosine similarities are ranking evidence, not calibrated singing-technique accuracy. Language/speaker are explicit source metadata, not inferred from CLAP. Selection uses user-budgeted target seconds and records deficiencies rather than generating fake labels. It selects whole recordings; mVocalToolkit handles segmentation and alignment. Pitch estimates are advisory, not training f0. Explicitly configure clean recordings and any separation passes. Joint workflow uses sources authorized for both acoustic and variance; separate roles produce independent workflows, not an automatically assembled bank. Vocoder-only data is staged separately from acoustic and variance. Use dsauto vocoder project.json for the upstream check and --start only with explicit base-license acceptance; the documented base is noncommercial. Coverage-driven rediscovery reports candidate metadata, not verified new samples. No RVC conversion, custom frame-level style conditioning or automatic separate-model assembly. Generated validation audio is evaluated by the optimizer below.

## Upstream projects
- [mVocalToolkit](https://github.com/Megageorgio/mVocalToolkit): dataset catalog, acquisition, source processing, alignment, segmentation, pitch/note extraction, DiffSinger training/export and persisted workflows.
- [OpenVPI DiffSinger](https://github.com/openvpi/DiffSinger): actual synthesis engine.
- [CLAP](https://huggingface.co/laion/clap-htsat-unfused): audio-text ranking.
- [librosa](https://librosa.org/): audio loading and pitch statistics.
- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B): default NF4 planning model.

Status: initial source implementation; real GPU training, model/catalog compatibility, accuracy, and mixed-language/rap support have not been verified. Existing toolkit APIs are used instead of duplicating training code. The repository is public; do not commit audio, credentials, data, or checkpoints. No notebook or training run included.

## Source registration example
A source entry in project.json requires folder, speaker, language, roles (acoustic, variance and/or vocoder), training_allowed, license_evidence, commercial_allowed when relevant, and clean_vocal for clean original vocal data. Acoustic and variance may use distinct sets. A folder with mixed singers must be registered as separately identified singer folders. Catalog approval requires id, accept_license and license_evidence. Never commit project-specific configuration or work outputs.

## Local unit tests
Run `python -m unittest discover -s tests` after installation. Tests cover planning language constraints and role-specific selection, not actual GPU model quality.

## Evidence-based strategy and bounded optimization
The LLM provides provisional priorities, not the final training decisions. Selection adds diminishing-return coverage gains from existing HTK/CSV phoneme labels and sampled pitch percentile bands. Within a language it can redistribute flexible quotas according to observed CLAP-best-match capacity and rare coverage; original target deficits remain visible. This is an advisory heuristic, not a calibrated technique classifier. Set `selection.adapt_quotas=false` to retain exact initial priorities; `selection.target_phones` can specify language-to-phone arrays for explicit target inventories. Missing labels remain unknown.

```sh
dsauto strategy project.json --role joint
dsauto workflow project.json --role joint --start
dsauto tune project.json
dsauto tune project.json --start
dsauto decide project.json --run-id EXISTING_RUN --role acoustic
dsauto decide project.json --run-id EXISTING_RUN --role acoustic --start
```

Automatic strategy (enabled by default) measures actual free VRAM and GPU capability on the toolkit host, chooses native toolkit presets and precision, enables native automatic batch limits and checkpoint-preserving bounded OOM retries. Explicit settings override defaults. Strategy is cached for consistent registration; use a new work directory for a changed run. Remote backend strategy requires disabling automatic local hardware measurement.

For standalone tuning, provide an inspected prepared toolkit run spec JSON (`tuning.spec`, absolute path), explicit positive `tuning.baseline_lr` from the resolved official overlay, optional `tuning.lr_factors` (default [0.5,1,2]) and `tuning.steps` (default 1000). Each dataset needs recording-disjoint frozen test prefixes. The runner registers one trial at a time using the strict idempotent upstream API; rerun to advance or inspect. Candidate selection requires equal completed budgets and finite native validation loss. Acoustic additionally requires the same actual ground-truth WAV references and generated samples, evaluated using mel error, pitch cents, voiced/unvoiced error, duration and clipping. Variance currently compares native validation loss only. No invented scores or RL. Trial ranking uses equal-weight ordinal ranks; perceptual quality and target-style fidelity are not established by these metrics. The legacy tune command does not start a final full run; the optimize command below does. Missing audio or mismatched holdout is an explicit blocker.

`decide --start` dispatches supported actions: resume stopped run, reselect/research corpus deficits, or start configured bounded experiments. Failed/exhausted OOM and incompatible corpus/checkpoint changes are reported for explicit repair rather than blindly retried. No unofficial DiffSinger architecture, RVC or frame-style conditioning added. Real end-to-end GPU and current backend compatibility remain untested.

## Automatic multi-parameter optimization (official DiffSinger)

```sh
dsauto optimize project.json
dsauto optimize project.json --start --loop
```

For standalone optimize only, set `optimization.spec` to an absolute path to an official prepared toolkit run spec (acoustic or variance; frozen recording-disjoint test_prefixes in every dataset). The optimizer uses the native full preset overlay, not an invented LR alias. Defaults: 10 trials, 2000 updates each, seed 42 for the search, native full final budget, two bounded fresh-run recovery attempts, export enabled. Set `trial_budget`, `trial_steps`, `final_steps`, `recovery_attempts`, `export`, `poll_seconds` as needed. The first points explore individual axes; the rest are deterministic seeded mixed configurations. Native parameters include optimizer_args.lr, lr_scheduler_args.gamma/step_size, clip_grad_norm, accumulate_grad_batches, max_batch_frames, max_batch_size and encoder dropout. Trial budgets match in optimizer updates, not necessarily audio exposure or wall time. This is bounded search, not a guarantee of global optimality, and deliberately excludes model architecture/loss/phoneme changes. The runner checks resolved native overrides and exact validation step, scores matched holdout samples, then starts a fresh full-budget run with winning settings, evaluates the selected final checkpoint, and exports ONNX. Final style metrics measure resemblance, not perceptual quality. Separate acoustic and variance specs run separately.

For variance inference evaluation optionally set `optimization.variance_holdout` with `reference_ds`, `input_ds`, `heads` (dur, pitch, energy, breathiness, voicing, tension; enabled heads only), `speaker`, `language`. Use genuinely held-out reference data; inference input must omit predicted target fields. Only native validation loss is used if the holdout is absent. The renderer predicts native DS parameters; errors compare phone durations and timed continuous tracks. Pitch combines cents, voicing mismatch and length error. Expression tracks compare native units with length error. Inputs and reference hashes are frozen.

The controller uses persisted upstream registrations and local journals to resume polling without duplicate runs. The backend handles native OOM batch reductions and checkpoint recovery; exhausted OOM or nonfinite loss on the final run trigger bounded changed-setting fresh runs in new directories. Stopped runs and recognized transient failures get one resume request. Disk, unknown, label/dictionary, incompatible checkpoint and uncertain non-idempotent render/export submissions are reported as blocked, not falsely fixed. Use a new work directory for changed corpus or configuration. An uncertain submission needs the actual upstream job ID before further polling. No deletion or automatic source edits. No promise that every failure is recoverable.

### Optional supervised style ranking

Install `pip install -e ".[audio,technique]"`. Provide `technique.manifest` as a JSON array of authorized, human-annotated recordings: path (relative to manifest), group (current plan group ID), singer, training_allowed, license_evidence, and commercial_allowed when applicable. A lightweight logistic regression on measured pitch motion, voicing, onset rate, energy range and modulation features is evaluated using singer-disjoint cross-validation. Scores affect recording ranking only if macro-F1 meets `technique.min_macro_f1` (default .65); no scores are applied to the classifier's own reference recordings. This is a recording-level baseline, not a pretrained precise technique recognizer. Without real labels it stays disabled. GTSinger's recognition benchmark requires its own preprocessed annotations and trained checkpoint; it is not falsely advertised as an integrated pretrained engine.

No notebook, audio collection, GPU training or actual training test was performed in this source-only development pass.

## Implementation status
The default agent is implemented in dsauto/pipeline.py and dsauto/readiness.py. The full source path is committed but has not been executed with an actual toolkit server or GPU. Readiness is a configurable production policy, not proof of model quality. Training/export compatibility and final audio quality require real execution. No external audio acquisition or notebook is included in the integrated command.

## Research-based source-data evaluation
The default agent now scores supplied audio with fixed specialist algorithms, not with an LLM asked to search research or invent quality scores. The LLM interprets the user goal and proposes style priorities only. Evaluation policies are implemented in source.

- [MakeDiffSinger official forced-alignment guide](https://github.com/openvpi/MakeDiffSinger/tree/main/acoustic_forced_alignment): clean unaccompanied single-singer recordings, source sample rate above 32 kHz, 5–15 second slices, dictionary phoneme coverage, supplement very rare phonemes (e.g. fewer than 20). The integrated runner defaults to max 15-second native pause-based segmentation (long phrases can exceed it). Native signal metrics use original channels and sampling rate, not upsampled/downmixed values. Missing intended dictionary phones block training; rare phones are explicitly reported. Source sampling rate is not proof of genuine bandwidth or absence of upsampling.
- [SingMOS](https://arxiv.org/abs/2406.10911), [SingMOS-Pro](https://arxiv.org/abs/2510.01812), [official predictor](https://github.com/South-Twilight/SingMOS): pinned v1.1.2 public predictor runs on sampled non-silent windows at 16 kHz; mean and lower-tail MOS influence selection. These are model predictions, not human MOS or proven measures of source training usefulness. Choose singmos_v1 for a lighter model. No research-unsupported universal MOS pass threshold is imposed; configurable min_singmos is optional.
- [SoulX-Singer-Eval](https://github.com/Soul-AILab/SoulX-Singer-Eval): separate naturalness, speaker similarity, pronunciation and melodic metrics. WavLM-base-plus-sv supplies leave-one-out within-speaker/language embedding similarity; low-tail robust outliers are advisory, not identity verification. Whisper CER/WER against authorized human reference lyrics is optional; singing ASR errors can reflect the recognizer and are not definitive pronunciation defects.
- [GTSinger](https://papers.nips.cc/paper_files/paper/2024/hash/023d2c1a17cf35b11a0cbb43a0677c91-Abstract-Datasets_and_Benchmarks_Track.html): diverse techniques and accurate phoneme alignment motivate separate coverage evidence. The existing optional supervised style classifier still needs real annotations.
- Optional DNSMOS P.835 (`pip install -e ".[noise]"`, quality.dnsmos=true) reports speech-domain signal/background/overall estimates; singing domain transfer is unvalidated. It is advisory, not a hard reject or calibrated reverb/music detector.

Quality models run sequentially with cached results per audio hash. Missing required evaluators block the integrated path with a technical error rather than inventing a score. Per-recording findings are in work/quality_report.json, and selection/readiness consume the evidence. Robust low-tail flags reduce ranking priority but do not automatically erase rare styles. The default sample-rate rule is deliberately conservative and configurable; a low source sample rate is not repaired by artificial upsampling.

For optional lyrics comparison, set quality.lyrics_manifest to an absolute path to a JSON array of objects with path (relative to manifest), language, and lyrics (human reference text). Set quality.asr_model to change the default multilingual Whisper-small. No reference means no CER/WER claim. Do not commit these private inputs. Quality dependencies must be installed in the scoring environment; actual pretrained inference and integrated GPU execution remain untested.
