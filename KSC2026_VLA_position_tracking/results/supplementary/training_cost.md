# Training cost per condition

Measured on one NVIDIA RTX 3090 (24 GB) with the training configuration of the paper (batch size 8, bf16, DeepSpeed ZeRO-2),
in 300-step runs whose first 50 steps were discarded.
Peak memory: `torch.cuda.max_memory_allocated` and the maximum of `nvidia-smi` memory.used.

| Condition | Trainable LoRA params | Trainable action-generator params | Peak allocated (GiB) | Peak nvidia-smi (GiB) |
|---|---|---|---|---|
| Frozen | 0.00M | 155.2M | 10.51 | 12.31 |
| First-7 (1-7) | 1.61M | 155.2M | 14.70 | 16.52 |
| Middle-7 (11-17) | 1.61M | 155.2M | 13.35 | 15.17 |
| Last-7 (22-28) | 1.61M | 155.2M | 11.85 | 13.68 |
| All layers r2 | 0.80M | 155.2M | 15.59 | 17.42 |
| All layers r16 | 6.42M | 155.2M | 15.67 | 17.52 |

LoRA is applied to W_Q, W_K, W_V, W_O of the selected language-model layers; the vision encoder is frozen in every condition.
Peak memory depends on where LoRA sits: with LoRA in the first layers, activations of all later layers must be kept for the
backward pass, so First-7 needs more memory than Last-7 at the same parameter count.
