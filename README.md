# DiffSinger-AutoPipeline

Natural-language goal → dataset planning → licensed source discovery → actual audio analysis → coverage-aware selection → DiffSinger training via mVocalToolkit.

The repository is public: do not commit voice samples, credentials, training data or checkpoints. Colab is an optional runtime, not the application.

Status: initial implementation; GPU training, multilingual phonemizer compatibility and voice quality require real execution. No fixed character-specific rules.

Upstream: [mVocalToolkit](https://github.com/Megageorgio/mVocalToolkit), [DiffSinger](https://github.com/openvpi/DiffSinger), [CLAP](https://huggingface.co/laion/clap-htsat-unfused).
