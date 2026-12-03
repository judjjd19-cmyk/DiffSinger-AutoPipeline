# DiffSinger-AutoPipeline

Runtime-independent singing-model production orchestrator. Natural-language goal → evidence-based data plan → licensed dataset discovery → approved acquisition → audio analysis → coverage-aware selection → mVocalToolkit workflow.

## Install
Python 3.10+; install PyTorch appropriate for your device first.
```sh
pip install -e ".[audio,llm]"
uv tool install git+https://github.com/Megageorgio/mVocalToolkit
mvt serve --no-update
```
Run the toolkit on the same machine (or shared filesystem). Install and start it separately; this project does not install engines into its own Python environment. To avoid unexpected upstream updates, pin the toolkit to an inspected commit in production.

## Usage
Copy example.json outside the repository, edit your natural-language goal and authorized source folders. No character-specific defaults.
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

Default LLM: Qwen2.5-3B-Instruct (local Transformers, GPU FP16 if available, CPU FP32 otherwise). Set llm.backend=openai for an OpenAI-compatible endpoint, including a local llama.cpp/Ollama compatible server. Keys are read from environment variables, not config. Local model loading is released before audio analysis because commands run separately.

Audio analysis uses CLAP text/audio comparisons over recording windows, plus signal statistics and pYIN estimates. CLAP cosine similarities are ranking evidence, not calibrated singing-technique accuracy. Language/speaker are explicit source metadata, not inferred from CLAP. Selection uses user-budgeted target seconds and records deficiencies rather than generating fake labels. It selects whole recordings; mVocalToolkit handles segmentation and alignment. Pitch estimates are advisory, not training f0. Explicitly configure clean recordings and any separation passes. Joint workflow uses sources authorized for both acoustic and variance; separate roles produce independent workflows, not an automatically assembled bank. Vocoder-only data is staged separately from acoustic and variance. Use dsauto vocoder project.json for the upstream check and --start only with explicit base-license acceptance; the documented base is noncommercial. Coverage-driven rediscovery reports candidate metadata, not verified new samples. No RVC conversion, custom frame-level style conditioning, generated-audio evaluation, or automatic separate-model assembly yet.

## Upstream projects
- [mVocalToolkit](https://github.com/Megageorgio/mVocalToolkit): dataset catalog, acquisition, source processing, alignment, segmentation, pitch/note extraction, DiffSinger training/export and persisted workflows.
- [OpenVPI DiffSinger](https://github.com/openvpi/DiffSinger): actual synthesis engine.
- [CLAP](https://huggingface.co/laion/clap-htsat-unfused): audio-text ranking.
- [librosa](https://librosa.org/): audio loading and pitch statistics.
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct): default planning model.

Status: initial source implementation; real GPU training, model/catalog compatibility, accuracy, and mixed-language/rap support have not been verified. Existing toolkit APIs are used instead of duplicating training code. The repository is public; do not commit audio, credentials, data, or checkpoints. No notebook or training run included.

## Source registration example
A source entry in project.json requires folder, speaker, language, roles (acoustic, variance and/or vocoder), training_allowed, license_evidence, commercial_allowed when relevant, and clean_vocal for clean original vocal data. Acoustic and variance may use distinct sets. A folder with mixed singers must be registered as separately identified singer folders. Catalog approval requires id, accept_license and license_evidence. Never commit project-specific configuration or work outputs.

## Local unit tests
Run `python -m unittest discover -s tests` after installation. Tests cover planning language constraints and role-specific selection, not actual GPU model quality.
