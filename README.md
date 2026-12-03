# DiffSinger-AutoPipeline — dataset preparation only

Prepare user-approved singing datasets. The application does **not** train Acoustic, Variance or Vocoder models, choose a vocoder, optimize training parameters, export ONNX or assemble voicebanks.

## Install
Python 3.10+ and a device-appropriate PyTorch installation.
```sh
pip install -e ".[audio,llm,quality]"
uv tool install 'git+https://github.com/Megageorgio/mVocalToolkit@9d1a32cd7d2c0a6a9929c7ba46715a3b5a69bb30'
mvt serve --no-update
```

Copy example.json to project.json outside the repository. Register authorized source folders, language, speaker and roles. Specify target_speaker when more than one speaker is registered. Source permissions are never invented by the AI. Discovery/acquisition are optional, separate commands.

## User conversation and approval
```sh
dsauto chat project.json
```
Discuss goals and independent role durations. Use /review to evaluate actual available recordings and report gaps. Revise the draft as needed. /approve REVIEW_ID approves the exact reviewed corpus and starts dataset preparation.

For notebook cells:
```sh
dsauto chat project.json --message "Describe the desired dataset"
dsauto review project.json
dsauto approve project.json --review-id REVIEW_ID --start --loop
dsauto status project.json
```
After approval, `dsauto run project.json --start --loop` resumes data preparation. A new review requires new approval. No training starts, including on old projects. Earlier model-training outputs are not deleted.

## Dataset outputs
- Acoustic: selected audio, timed phonemes, F0, native DiffSinger CSV/DS and dictionaries. Notes need not be estimated for this role.
- Variance: selected audio, timed phonemes, word/phoneme groups, estimated or supplied notes, durations, F0, CSV/DS and dictionaries.
- Vocoder: selected clean original WAV/FLAC, unchanged native rates, waveform metadata, recording-disjoint split. No selected model, preset, training or architecture-specific mel conversion.

The final output folder is recorded in work/data_pipeline_report.json, with a manifest.json and role-specific dataset directories. Dataset-config paths are relative to the output root; native dataset.json is retained for provenance. The user can choose any subset of the three roles in pipeline.roles. selection.role_hours overrides corpus-hour budgets by role, and selection.vocoder_sample_rates is optional (empty accepts original rates). The common minimum source sample-rate quality policy remains configurable.

Existing labels and cached audio analysis are reused. Missing phone/notes/F0 labels are prepared by native mVocalToolkit (WFL-ASR, GAME, RMVPE). The data report distinguishes missing data from analyzer errors. CLAP style similarity, SingMOS and WavLM speaker similarity are evidence, not proof of exact singing technique or quality. Precise frame-level technique labels require additional annotation; the program does not fabricate them.

Default planner is Qwen3.5-9B NF4 on CUDA, or configure an OpenAI-compatible endpoint. Optional local RAG uses source-attributed technical notes and explicitly registered TXT/Markdown documents. User approval is never inferred by the LLM.

## Optional data utilities
```sh
dsauto plan project.json
dsauto discover project.json
dsauto acquire project.json
dsauto select project.json
dsauto gaps project.json
dsauto rediscover project.json
```
Acquisition requires recorded catalog permission and explicit acceptance. No automatic external data acquisition occurs in the integrated path.

Sources: [MakeDiffSinger](https://github.com/openvpi/MakeDiffSinger), [DiffSinger](https://github.com/openvpi/DiffSinger), [mVocalToolkit](https://github.com/Megageorgio/mVocalToolkit), [SingMOS](https://github.com/South-Twilight/SingMOS), [SoulX-Singer-Eval](https://github.com/Soul-AILab/SoulX-Singer-Eval).
