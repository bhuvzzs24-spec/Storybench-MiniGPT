# Inference distribution

The [v1.0.0 release](https://github.com/bhuvzzs24-spec/Storybench-MiniGPT/releases/tag/v1.0.0) contains a separate inference archive and its SHA-256 checksum. From the repository root, verify and extract it:

    shasum -a 256 -c Storybench-MiniGPT-v1.0.0-inference.zip.sha256
    unzip -n Storybench-MiniGPT-v1.0.0-inference.zip
    shasum -a 256 -c INFERENCE-SHA256SUMS.txt

The archive places both checkpoints, their identical tokenizer files, and the app's model-information JSON files under the expected paths:

    runs/
      fiction-v1/
        best.pt
        tokenizer.json
        summary.json
        evaluation/results.json
      fiction-sft-v1/
        best.pt
        tokenizer.json
        results.json

Each checkpoint contains the model state dictionary, configuration, and tokenizer hash. The archive also includes the model card and dataset notices. PyTorch's restricted weights-only loader reads the exported checkpoints. Optimizer state, original corpora, and training examples stay in the local training workspace.

## Rights

This release makes the original project code and trained inference artifacts publicly available. No separate open-source or model reuse license is specified. The original English stories are in the U.S. public domain, and Standard Ebooks dedicates its own contributions under CC0 1.0. Those notices apply to the corresponding source material. See the [dataset provenance and permissions](data/SHORT_FICTION.md) and [GitHub's licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).
