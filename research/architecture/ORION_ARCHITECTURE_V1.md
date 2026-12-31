# ORION V1 — Architecture Specification

Status: Proposed baseline — pending implementation and validation
Target: Approximately 30 million parameters
Architecture: Decoder-only Transformer

## 1. Model configuration

| Component | Value |
|---|---:|
| Transformer layers | 6 |
| Hidden dimension | 512 |
| Query attention heads | 8 |
| Key/value heads | 4 |
| Head dimension | 64 |
| Feed-forward dimension | 2304 |
| Vocabulary size | 8192 |
| Maximum context | 512 tokens |
| Initial training sequence | 256 tokens |
| Normalisation | RMSNorm |
| Position encoding | RoPE |
| Feed-forward activation | SwiGLU |
| Attention | Causal Grouped Query Attention |
| Embeddings | Tied input/output |
| Linear layer biases | Disabled |

## 2. Parameter calculation

Assumptions:
- All linear layers are bias-free.
- Query projection: 512 × 512.
- Key projection: 256 × 512.
- Value projection: 256 × 512.
- Output projection: 512 × 512.
- SwiGLU uses three projections.
- Each Transformer block has two RMSNorm vectors.
- Input and output token embeddings are tied.

Attention per block:
- Q: 512 × 512 = 262,144
- K: 256 × 512 = 131,072
- V: 256 × 512 = 131,072
- Output: 512 × 512 = 262,144
- Total: 786,432

SwiGLU per block:
- 3 × 512 × 2304 = 3,538,944

Normalisation per block:
- 2 × 512 = 1,024

Total per block:
- 4,326,400

Six blocks:
- 25,958,400

Token embedding:
- 8192 × 512 = 4,194,304

Final RMSNorm:
- 512

TOTAL:
- 30,153,216 parameters

RoPE introduces no trainable parameters.

## 3. Forward architecture

1. Token IDs enter the token embedding.
2. Embeddings pass through six Transformer blocks.
3. Each block applies pre-normalised causal GQA attention.
4. RoPE supplies positional information to queries and keys.
5. Residual connections preserve information across each block.
6. RMSNorm and SwiGLU process the feed-forward path.
7. Final RMSNorm is applied.
8. The tied embedding matrix projects hidden states to vocabulary logits.

## 4. Training strategy

Initial hardware target:
- CPU-only execution.
- Approximately 7.44 GB available system RAM.
- FP32 training.
- Microbatch size: 1.
- Gradient accumulation: 16.
- Initial sequence length: 256.
- Maximum sequence length: 512.

Optimiser:
- AdamW.
- Initial learning-rate candidate: 0.0003.
- Betas: (0.9, 0.95).
- Weight decay: 0.1.
- Gradient clipping: 1.0.
- Learning-rate schedule: warmup followed by cosine decay.
- Loss: causal next-token cross-entropy.

Training duration, total steps and final learning rate must be determined from dataset size and measured experiments.

## 5. Tokenizer

- Custom Byte-Pair Encoding tokenizer.
- Target vocabulary: 8192 tokens.
- Special tokens must include padding, unknown, beginning-of-sequence and end-of-sequence where applicable.
- Tokenizer must be trained and saved independently.
- Tokenizer version must be associated with every checkpoint.

## 6. Engineering requirements

- Deterministic configuration-driven model construction.
- Explicit tensor shape validation.
- Causal attention masking.
- Correct GQA head mapping.
- Checkpoint save and resume support.
- Training and evaluation separated.
- Reproducible random seeds.
- Automated parameter-count and shape tests.
- No silent fallback to external pretrained model weights.

## 7. Hardware limitations

This architecture is a research-scale starting model, not a claim of ChatGPT-level capability.

CPU training is expected to be slow. Actual throughput, memory consumption and convergence must be measured before choosing a large training run.

The model must not be scaled up without benchmarking the current implementation.

## 8. Implementation phases

1. Implement and test tokenizer integration.
2. Implement RMSNorm and RoPE.
3. Implement causal Grouped Query Attention.
4. Implement SwiGLU and Transformer block.
5. Assemble the complete model.
6. Verify exact parameter count.
7. Test forward and backward passes.
8. Benchmark CPU memory and tokens per second.
9. Implement training and checkpointing.
10. Begin controlled experiments.

## 9. Acceptance criteria

- Model parameter count equals 30,153,216.
- Output logits have the expected vocabulary dimension.
- Causal masking prevents access to future tokens.
- GQA dimensions are valid.
- Forward and backward passes complete without errors.
- Checkpoints can be saved and restored.
- Unit tests pass.
- CPU benchmark results are recorded.
