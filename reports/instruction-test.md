# Frozen instruction test

Both checkpoints were evaluated on the same 564 instruction-formatted examples from 47 held-out stories. The comparison scored 30,408 assistant next-token targets and ignored prompt and padding tokens. The example template, extraction procedure, and token masking matched instruction validation. Checkpoint selection was completed before this evaluation.

| Model | Assistant loss | Perplexity |
|---|---:|---:|
| Pretrained, step 19,531 | 4.5136 | 91.25 |
| Fine-tuned, step 1,200 | 4.2942 | 73.27 |

Fine-tuning reduced loss by 0.2194 and perplexity by 19.7% on these held-out continuations. These metrics test teacher-forced next-token prediction within the fiction domain. The [model card](../MODEL_CARD.md) describes the limitations for free-form generation.

[Raw results and artifact hashes](instruction-test.json)
