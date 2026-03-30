# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Sparton is a fused Triton kernel for SPLADE-style learned sparse retrieval. It replaces the MLM projection head with a single GPU kernel (`SpartonHead`) that performs transform, matmul, max-pool, ReLU, and log1p — avoiding the massive `[B, S, V]` logits tensor (e.g., 16GB in fp16 for 512x512x30522).

## Build & Install

```bash
# Requires CUDA GPU, torch>=2.7.1, triton>=3.3.1
pip install -e .
```

## Training

```bash
# Additional deps for training
pip install -U transformers datasets accelerate

# Run from the training/ directory
cd training
python train.py \
    --model_name_or_path FacebookAI/xlm-roberta-base \
    --head sparton \
    --output_dir ../output/splade-sparton \
    --per_device_train_batch_size 32 \
    --learning_rate 2e-5 \
    --num_train_epochs 3 \
    --fp16

# --head options: torch (default), compiled (torch.compile), sparton (Triton kernel)
# All three produce identical gradients — only implementation differs
```

First few training steps are slow due to Triton autotuning.

## Architecture

### Kernel (`src/sparton/sparton_kernel.py`)

The core module. Key components:

- **Forward kernels**: Two Triton kernels for the fused reduce-max-log1p-relu operation over the sequence dimension. One variant tracks argmax indices (needed for backward), the other doesn't (inference-only, slightly faster).
- **Vocabulary tiling**: `fused_sparton_fwd_with_indices` / `fused_sparton_fwd` tile the vocabulary dimension to bound temp memory. Tile size is computed by `v_tile_from_bs()` based on batch/seq size and a 64 MiB budget. Matmul per tile uses `torch.compile`'d ops.
- **Backward kernel**: `fused_sparton_bwd_kernel_with_bias` computes gradients for hidden states, embeddings, and bias using the saved argmax indices. Uses atomic adds for gradient accumulation.
- **Autograd integration**: Uses `torch.library.custom_op` to register forward/backward as custom ops (`sparton::fused_sparton_fwd`, `sparton::fused_sparton_bwd`) with fake tensor support for tracing.
- **Autotuning configs**: `get_fast_*_configs()` for curated configs, `get_slow_*_configs()` for exhaustive search. Currently using fast configs.
- **`SpartonHead`** (nn.Module): The public API. Wraps weight/bias parameters, supports `tie_weights(decoder)` to share weights with a pretrained MLM decoder.

### Training (`training/`)

- **`model.py`**: `SpladeModel` wraps a HuggingFace `AutoModelForMaskedLM`. `_get_backbone_and_head()` extracts backbone/transform/decoder for bert and roberta architectures. Three projection classes: `ProjectionPyTorch`, `ProjectionSparton`, and compiled (PyTorch with `torch.compile`).
- **`train.py`**: Uses HuggingFace `Trainer` with InfoNCE contrastive loss + L1/FLOPs regularization with linear warmup. `ContrastiveCollator` tokenizes query/doc pairs with dynamic padding (padded to multiples of 8/64). Loads swim-ir cross-lingual dataset.

### Package entry (`src/sparton/__init__.py`)

Guards import behind `torch.cuda.is_available()` — the kernel is CUDA-only.
