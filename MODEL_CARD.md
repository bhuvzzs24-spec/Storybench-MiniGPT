# Storybench model card

## Models and intended use

Storybench provides two local English fiction models for comparing next-token prediction and short-story continuation. The base checkpoint was pretrained from random initialization. The instruction checkpoint was initialized from that base and fine-tuned for continuing an excerpt. Both use the same tokenizer and run locally with PyTorch.

Each has **2,590,848 trainable parameters**. The decoder-only architecture has four pre-layer-normalized blocks, four causal self-attention heads, hidden width 192, GELU feed-forward layers of width 768, learned positional embeddings, tied input/output weights, and a 128-token context window. The byte-level BPE vocabulary contains 4,096 tokens, including BOS, EOS, and PAD.

## Data and training

The corpus contains 479 English short stories from the Standard Ebooks editions of O. Henry and Edgar Allan Poe. After cleaning and normalized-body deduplication, the corpus contains 6.88 MB of text. The seed-42 split assigns 385 stories to training, 47 to validation, and 47 to testing. The tokenizer was trained only on the training stories. [Dataset sources and distribution permissions](data/SHORT_FICTION.md)

| Stage | Training details |
|---|---|
| Pretraining | AdamW at 0.0003 on CPU, batch size 4, context length 128, seed 42. Randomly sampled windows from the training stream. Completed 19,531 steps and 9,999,872 processed input tokens in 603.4 seconds. Best sampled validation loss was 4.2424 (perplexity 69.57). |
| Instruction fine-tuning | CPU AdamW at 0.00005, batch size 4, seed 42. Used 4,606 training examples and 564 validation examples from separate stories. Prompt and padding targets were masked. Completed 1,800 updates in 62.5 seconds. The separate best checkpoint was selected at step 1,200. |

## Evaluation

The pretrained model's plain-text fiction test used 241,203 targets, with loss 4.3009, perplexity 73.76, top-1 accuracy 23.92%, and top-5 accuracy 44.95%. The training unigram baseline had perplexity 806.84 on those same targets.

For the final instruction test, both frozen models received the same user/assistant templates and scored 30,408 assistant targets from 564 examples across 47 test stories. The test stories were excluded from tokenizer fitting, model updates, and checkpoint selection. [Final instruction-test results](reports/instruction-test.md)

| Model | Instruction validation loss / perplexity | Instruction test loss / perplexity |
|---|---:|---:|
| Pretrained | 4.4299 / 83.92 | 4.5136 / 91.25 |
| Fine-tuned | 4.1791 / 65.31 | 4.2942 / 73.27 |

## Limitations

The models are small and were trained on a narrow corpus of two authors. They can imitate dialogue and period prose, repeat stock phrases, lose the thread of a prompt, and produce broken words or invented details. They may reproduce phrases or dated language from the corpus. Long prompts and outputs roll through a 128-token window, so earlier details can fall out of context. Instruction scores measure continuation in the trained template and domain. General instruction following, factual accuracy, and performance beyond English short fiction were not evaluated. There is no content moderation or factual verification in the local app.

[Proposed inference distribution](RELEASE.md)
