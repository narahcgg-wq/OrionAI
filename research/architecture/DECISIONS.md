# ORION — Architecture Decisions

## ADR-001: Decoder-only Transformer
Decision: Use an autoregressive decoder-only Transformer.
Reason: Directly supports next-token language modelling and text generation.

## ADR-002: Grouped Query Attention
Decision: Use 8 query heads and 4 key/value heads.
Reason: Reduces key/value projection size and inference cache requirements.

## ADR-003: Tied embeddings
Decision: Share token embedding and output projection weights.
Reason: Reduces parameter count and avoids duplicated vocabulary matrices.

## ADR-004: CPU-first baseline
Decision: Begin with FP32 and conservative microbatches.
Reason: Current development hardware has approximately 7.44 GB RAM and no CUDA GPU.

## ADR-005: No pretrained weights
Decision: ORION's model weights must be trained by our own training pipeline.
Reason: The objective is to develop ORION's own model rather than wrap an existing pretrained model.

## ADR-006: Architecture frozen before implementation
Decision: Keep the baseline stable until implementation tests and benchmarks provide evidence for changes.
Reason: Avoid architecture changes based on guesses.
