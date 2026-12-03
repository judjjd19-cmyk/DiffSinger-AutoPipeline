# DiffSinger-AutoPipeline — dataset preparation only

Prepare user-approved singing datasets. The application does **not** train Acoustic, Variance or Vocoder models, choose a vocoder, optimize training parameters, export ONNX or assemble voicebanks.

## Install
Python 3.10+ and a device-appropriate PyTorch installation.
```sh
pip install -e ".[audio,llm,quality]"
uv tool install 'git+https://github.com/Megageorgio/mVocalToolkit@9d1a32cd7d2c0a6a9929c7ba46715a3b5a69bb30'
mvt serve --no-update
```

Copy example.json to project.json outside the repository. Register authorized source folders, language, speaker and roles. Specify target_speaker when more than one speaker is registered. Each source declares its main language. Set source `extra_languages` only when that recording actually mixes languages; merely selecting multiple project languages does not force a multilingual aligner for every source. Source permissions are never invented by the AI. Discovery/acquisition are optional, separate commands.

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
After approval, `/resume` in the conversation or `dsauto run project.json --start --loop` resumes data preparation. A new review requires new approval. No training starts, including on old projects. Earlier model-training outputs are not deleted.

## Dataset outputs
- Acoustic: selected audio, timed phonemes, F0, native DiffSinger CSV/DS and dictionaries. Notes need not be estimated for this role.
- Variance: selected audio, timed phonemes, word/phoneme groups, estimated or supplied notes, durations, F0, CSV/DS and dictionaries.
- Vocoder: selected clean original WAV/FLAC, unchanged native rates, waveform metadata, recording-disjoint split. No selected model, preset, training or architecture-specific mel conversion.

The final output folder is recorded in work/data_pipeline_report.json, with a manifest.json and role-specific dataset directories. Dataset-config paths are relative to the output root; native dataset.json is retained for provenance. The user can choose any subset of the three roles in pipeline.roles. selection.role_hours overrides corpus-hour budgets by role, and selection.vocoder_sample_rates is optional (empty accepts original rates). The common minimum source sample-rate quality policy remains configurable.

Existing labels and cached audio analysis are reused. Missing phone/notes/F0 labels are prepared by native mVocalToolkit (WFL-ASR, GAME, RMVPE). The data report distinguishes missing data from analyzer errors. CLAP style similarity, SingMOS and WavLM speaker similarity are evidence, not proof of exact singing technique or quality. Only native DiffSinger input labels are delivered; arbitrary technique-class labels are not generated.

Default planner is Qwen3.5-9B NF4 on CUDA, or configure an OpenAI-compatible endpoint. Optional local RAG uses source-attributed technical notes and explicitly registered TXT/Markdown documents. User approval is never inferred by the LLM.

## Optional source repair and annotation refinement

Source repairs are opt-in. A review processes and evaluates the repair candidate, then freezes the selected derivative for approval. Original files remain untouched. Set `restoration.separate=true` to extract vocals from declared mixed recordings using the native mVocalToolkit separation API (BS-Roformer on NVIDIA, MDX on CPU, or a configured model). A single-speaker source declaration is still required; separation is not proof that backing singers are absent. To enable other repair operations, set their boolean in `restoration` and list the required actions in that source's `restoration` array (for example ["dereverb","denoise"]). Dereverb uses the native UVR DeEcho-DeReverb model. Denoise uses noisereduce (optional `pip install -e ".[restoration]"`), and declip uses FFmpeg's adeclip filter if available. Neither guarantees recovery of lost original samples. No indiscriminate repair of clean data. Repairs preserve original-rate provenance, and only the selected derivative is staged; cached derivatives are reused. Source timing labels are not reused after vocal separation; trusted lyrics remain available for re-alignment. Other repairs may reuse timing labels when durations match. If a later optional repair fails, the earlier successful derivative is retained and the failure is reported. Failed mixed-source extraction does not mark the mix as clean; errors are saved in restoration_report.json. The final manifest retains original and derivative hashes.

Optional `workflow.refine_boundaries=true` enables native mRefinerModel safe mode during preparation, unless explicit manual cuts or refiner settings were supplied. It was trained on Russian singing, so cross-language correction is conservative and not a guarantee. For trusted user-supplied .txt lyrics without existing timed labels, set `workflow.lyrics_alignment` to language -> native catalog model ID (e.g. {"en":"sofa-en-tgm-v1.0.0"}). The native forced aligner runs before WFL-ASR; individual unsuccessful alignments fall back to native recognition. Timed annotations are preserved. The pinned mVocalToolkit default phonemizer profiles are used where available (for example en-arpa-plus and ko-g2p); explicit workflow.phonemizer_profiles settings take precedence. The reviewed plan lists the resolved profiles, and the final dataset uses the profiles actually applied during preparation. For other languages or incompatible alphabets, provide the appropriate explicit phoneme mappings or profile. Select matching phonemizer profiles for the chosen aligner. No claim that arbitrary phone identity errors are corrected automatically without reference text.

Variance label reports contain measured phonemes/second, active articulation rate, median phone duration, breath/pause duration and note density from the final native labels. These are data diagnostics, not additional invented DiffSinger training labels or a rap classifier. Pure unpitched rap is not given fabricated pitch labels.

## Optional DiffSinger labels

The default raw datasets include timed phonemes and F0. Variance also includes phoneme groups, notes and note durations; supplied slurs are retained but are not mandatory input fields in the pinned DiffSinger binarizer. Specify optional fields separately for each role, in chat or configuration:

```json
{
  "workflow": {
    "optional_labels": {
      "acoustic": ["energy", "breathiness", "tension"],
      "variance": ["energy", "breathiness", "tension"]
    }
  }
}
```

For continuous labels, install the additional dependency set in the existing environment:

```sh
pip install -e ".[labels]"
```

The code checks out the pinned official DiffSinger source (no training weights), imports its original feature submodules in a dedicated worker without the unrelated training package initializer, and writes actual curves and timestep fields into the final DS files. The labels extra does not require Lightning. Newly extracted curves are saved individually and can be shared by Acoustic and Variance datasets with exactly matching waveform, F0 and duration inputs. WORLD is the official alternative to the VR harmonic/noise separator; this preparation path deliberately uses WORLD to avoid a separate separator checkpoint. The feature grid is 44100 Hz / hop 512 / window 2048, with the upstream smoothing setting of 0.06 s. The source waveform is not overwritten. The variance binarizer can consume supplied curves with its prefer_ds option; the acoustic binarizer normally recomputes them from waveform. All four continuous curves can be stored as data, but the downstream energy/breathiness/voicing predictors are coupled and should not all be enabled simultaneously.

The optional variance note_glide field preserves explicit source markings (none/up/down) only when note sequences and durations match unambiguously; missing score markings are reported rather than invented. It is written to both DS and the CSV read by the native variance binarizer. Key shift and speed are downstream augmentation controls, not extra raw labels. The reviewed plan includes required/optional fields, and label-report.json records extraction results and missing labels. Completed native preparation jobs, completed dataset roles and already extracted curves are reused on resume. Native preparation findings are retained in the report even if a source group yields no usable recordings. Manual segment overrides use paths relative to the registered recording folder and are remapped to the staged recording name; cuts tied to invalidated timing labels are not reused. There is no model training.

## Optional audio super-resolution (Vocoder dataset only)
Disabled by default. If needed, install the optional dependency into the existing Python environment:

```sh
pip install -e ".[audio-sr]"
```

Set `selection.audio_sr.enabled=true` and `target_rate=44100` or `48000`, or request this change in chat. Review displays the exact number and duration of restoration candidates before approval. Native recordings are preferred. Only supported mono 8/12/16/24 kHz inputs can be rescued from the low-rate filter; other source-quality rules remain in force. Unsupported sample rates (including 32 kHz) and stereo are not silently converted. If exact output rates are needed, set `selection.vocoder_sample_rates` to the requested rate. The optional restoration uses pretrained [UniverSR general audio](https://huggingface.co/woongzip1/universr-audio) (CC BY 4.0 weights, pinned MIT code) for inference to 48 kHz, followed by resampling if 44.1 kHz was requested. No model training or vocoder selection occurs. Original copies are stored in originals/, restored data in wavs/, and provenance in restoration/ and dataset.json. The generated high frequencies are not genuine recorded bandwidth. Original and derivative count as one recording and share a split. No GPU quality guarantee is implied.

## Optional data utilities
```sh
dsauto plan project.json
dsauto discover project.json
dsauto acquire project.json
dsauto select project.json
dsauto gaps project.json
dsauto rediscover project.json
```
Acquisition requires recorded catalog permission and explicit acceptance. No automatic external data acquisition occurs in the integrated path. Manual-download catalog entries are reported with their supplied URL, and failed downloads can be retried explicitly without automatically resubmitting uncertain jobs.

Sources: [MakeDiffSinger](https://github.com/openvpi/MakeDiffSinger), [DiffSinger](https://github.com/openvpi/DiffSinger), [mVocalToolkit](https://github.com/Megageorgio/mVocalToolkit), [SingMOS](https://github.com/South-Twilight/SingMOS), [SoulX-Singer-Eval](https://github.com/Soul-AILab/SoulX-Singer-Eval).
