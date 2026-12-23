# Storybench · Tiny GPT

Storybench compares two local short-fiction models using the same story excerpt and decoding settings. The pretrained checkpoint learned from English fiction, and the second checkpoint was fine-tuned to continue excerpts in a user/assistant format.

## Install and launch

Use Python 3.11 or later with a supported PyTorch build. The measured runs used native ARM64 Python 3.13.15, PyTorch 2.14.1, tokenizers 0.23.3, FastAPI 0.143.0, and Uvicorn 0.54.0 on an Apple M2 MacBook Pro. From a fresh checkout, download the inference bundle and its checksum from the [v1.0.0 release](https://github.com/bhuvzzs24-spec/Storybench-MiniGPT/releases/tag/v1.0.0), and place both files in the project root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
shasum -a 256 -c Storybench-MiniGPT-v1.0.0-inference.zip.sha256
unzip -n Storybench-MiniGPT-v1.0.0-inference.zip
python -m tiny_gpt.web
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). In the original workspace, the existing Python environment already has the dependencies, so `python3 -m tiny_gpt.web` is sufficient. The app serves locally and runs both models on CPU. A code-only checkout needs the local artifact layout described in [inference distribution](RELEASE.md).

For development, install with `python -m pip install -r requirements-dev.txt` and run `python -m pytest -q`. The two trained-checkpoint integration tests skip on code-only checkouts. Restore the local runs to exercise the complete suite.

## Architecture and results

The decoder-only GPT has **2,590,848 trainable parameters**, four pre-normalized blocks, four attention heads, width 192, a 128-token context, and a 4,096-token byte-level BPE vocabulary. It uses learned position embeddings, tied token and output weights, and GELU feed-forward layers.

| Measurement | Observed result |
|---|---|
| CPU FP32 synthetic benchmark, after warm-up | 16,562 next-token targets/s, peak RSS 369.2 MiB |
| CPU pretraining | 9,999,872 input tokens in 10m 03s, 17,281 input tokens/s during updates, peak RSS 414.3 MiB |
| Pretrained, plain-text fiction test | Loss 4.3009, perplexity 73.76, top-1 23.92%, top-5 44.95% |
| Pretrained generation benchmark | 665.2 tokens/s, median 69.2 ms for 48 generated tokens |
| Instruction validation, pretrained → fine-tuned | Loss 4.4299 → 4.1791, perplexity 83.92 → 65.31 |
| Instruction test, pretrained → fine-tuned | Loss 4.5136 → 4.2942, perplexity 91.25 → 73.27 |

The synthetic benchmark used four CPU threads, a batch of four sequences, and 128 input tokens per sequence. Plain-text and instruction results use different conditioning and target sets. The final instruction comparison used identical frozen-model inputs and assistant labels. [Benchmark report](reports/benchmarks.md) · [Model card](MODEL_CARD.md) · [Instruction-test report](reports/instruction-test.md) · [Dataset provenance and permissions](data/SHORT_FICTION.md)

## Reproduce the final comparison

From the project root, with the prepared fiction split and both frozen checkpoints available:

```sh
python -m tiny_gpt.evaluate_instruction data/short-fiction/test.jsonl \
  runs/fiction-v1 runs/fiction-sft-v1 reports/instruction-test.json
```

For an independent rebuild, use the two pinned archive revisions and extraction command in the dataset notes. Set the destination to `data/short-fiction` in a fresh workspace. Run the CPU benchmark, pretraining, and supervised fine-tuning commands in the sections below in that order, using fresh run directories. The training scripts use seed 42. Hardware and dependency versions can affect numerical results and timing.

## Project layout

```text
tiny_gpt/           model, data prep, training, inference, evaluation, and API
tiny_gpt/web_assets/ browser HTML, CSS, and JavaScript
tests/              unit tests and local checkpoint integration tests
data/               source and rights notes, original demo fixture; corpus is local
reports/            frozen instruction-test metrics
runs/               local checkpoints, tokenizers, examples, and training logs
```

## Demo data and tokenizer

From this directory, use the existing Python environment with `tokenizers` and `pytest`.

```sh
python3 -m tiny_gpt.prepare data/sample.jsonl prepared
python3 -m pytest -q
```

The included sample contains 10 short documents. For your own corpus, supply UTF-8 JSONL with one whole document per line, each with a unique string `id` and a string `text`. Keep related excerpts in the same document. The CLI collapses exact text duplicates before deterministically assigning complete documents to roughly 80% train, 10% validation and 10% test. Each holdout gets at least one document, so three distinct documents are required. The default seed is 42.

The CLI writes `train.jsonl`, `validation.jsonl`, `test.jsonl` and `tokenizer.json` to a new directory. It fits byte-level BPE on training text only, starting with all 256 bytes. The default vocabulary target is 4,096 tokens. Small corpora may yield fewer.

```python
from pathlib import Path
from tiny_gpt.tokenizer import load_tokenizer

tokenizer = load_tokenizer(Path("prepared/tokenizer.json"))
ids = tokenizer.encode("Hello, 世界!").ids
assert tokenizer.decode(ids) == "Hello, 世界!"
```

Encoding adds BOS and EOS around a document by default. Pass `add_special_tokens=False` for raw text IDs. PAD is reserved for future batching. Use `load_tokenizer` so literal spellings of the marker tokens in the text survive a round trip.

## Transformer

Use the saved tokenizer's actual vocabulary size when creating the model. The default model has four decoder blocks and four attention heads, with width 192 and a 128-token context window.

```python
import torch
from tiny_gpt.model import GPT, GPTConfig

model = GPT(GPTConfig(vocab_size=tokenizer.get_vocab_size()))
input_ids = torch.tensor([tokenizer.encode("Hello, 世界!").ids])
logits, loss = model(input_ids, compute_loss=True)
```

Logits have shape `(batch, sequence, vocab_size)`. The optional loss uses each position's logits to predict the next token in the same sequence. Pass unpadded sequences with at least two tokens when requesting loss. Calling the model without `compute_loss=True` returns logits and `None`.

## Training

Run a smoke test on a single fixed training batch. The trainer uses AdamW and selects MPS when available, with CPU as the fallback.

```sh
python3 -m tiny_gpt.train prepared demo.pt --steps 40 --overfit-one-batch \
  --context-length 32 --batch-size 1 --learning-rate 0.003
```

Omit `--overfit-one-batch` to sample new training windows. Training and validation each have their own token stream, with BOS and EOS between documents. The trainer reports cross-entropy for the current training batch and cross-entropy and perplexity for fixed validation windows. These validation metrics are estimates from the fixed windows.

Checkpoints are saved after each evaluation and at the final step. To continue, repeat the command with the same data, checkpoint path and training settings, add `--resume`, and increase `--steps` to the new total step count. The checkpoint stores model and optimizer state, the completed step, and random generator state. Use the same device for reproducibility.

## CPU benchmark

Run `python3 -m tiny_gpt.benchmark` for a short FP32 benchmark. It starts from fresh weights with a 4,096-token vocabulary, uses synthetic sequences, and reports steady-state throughput in next-token targets per second and peak process RSS. Runtime estimates cover optimizer steps and exclude real-data preparation, validation, and checkpointing.

## Text generation

```sh
python3 -m tiny_gpt.generate demo.pt prepared/tokenizer.json \
  --prompt "The rain" --max-new-tokens 24
```

Generation defaults to greedy decoding. Use a positive `--temperature` to sample, optionally with `--top-k`, `--top-p`, and `--seed`. Setting a sampling filter by itself uses temperature 1. When both filters are active, top-p operates on the distribution left by top-k.

The CLI verifies that the tokenizer matches the checkpoint and prints the continuation. It stops at EOS or the requested token limit. Once the prompt and generated tokens exceed the model's context size, it uses the most recent tokens.

## Short-fiction dataset

`data/short-fiction/` contains the prepared O. Henry and Edgar Allan Poe corpus and its 4,096-token tokenizer. [Sources, rights, and reproduction steps](data/SHORT_FICTION.md) are documented alongside the corpus.

## Fiction pretraining

```sh
OMP_NUM_THREADS=4 python3 -m tiny_gpt.pretrain data/short-fiction runs/fiction-v1
```

The run uses CPU, AdamW at a learning rate of 0.0003, seed 42, context length 128, and batches of four. Each optimizer step processes 512 input tokens with 508 next-token targets. Training samples windows with replacement from a stream of training stories separated by the tokenizer's document markers. Every 600 steps, it measures cross-entropy and perplexity on the same 256 windows drawn evenly across the validation stream. It stops after three consecutive evaluations more than 0.005 above the best validation loss, or when it reaches the time or token budget.

The run directory contains the matching tokenizer, `metrics.jsonl`, `summary.json`, `best.pt`, and `latest.pt`. Both checkpoints store the optimizer, model configuration, and random state. To continue from `latest.pt` within the token budget, repeat the command with `--resume` and the same data and evaluation settings.

## Held-out evaluation

```sh
python3 -m tiny_gpt.evaluate data/short-fiction runs/fiction-v1 runs/fiction-v1/evaluation
```

The evaluator writes JSON and Markdown to a new directory. It compares the best checkpoint, a seeded random GPT, and an add-one-smoothed training unigram on the same test targets. It also records CPU scoring and generation timings and five fixed-prompt continuations.

## Supervised continuation fine-tuning

```sh
python3 -m tiny_gpt.finetune data/short-fiction runs/fiction-v1 runs/fiction-sft-v1
```

The command builds user/assistant examples from adjacent excerpts within each story. Training uses only training stories, validation uses only validation stories, and scoring masks the prompt and padding. It initializes from the pretrained best checkpoint and saves a separate best-validation checkpoint and paired generations.

## Storybench local app

From this project directory, run `python3 -m tiny_gpt.web` and open [Storybench](http://127.0.0.1:8765/).

The app uses the existing FastAPI and Uvicorn packages and serves plain HTML, CSS, and JavaScript locally. Both checkpoints use the same instruction template and seed 42 for comparison. Temperature zero selects greedy decoding. The JSON API serves model information at `GET /api/models` and generates both continuations at `POST /api/generate`. Per-model timing measures token generation after the model has loaded. The model information panel distinguishes held-out fiction testing from instruction validation.
