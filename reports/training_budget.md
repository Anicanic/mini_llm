# Training budget estimate

Config: `configs/train_120m_pilot.yaml`

| Item | Value |
|------|------:|
| Parameters | 105,241,344 (105.24M) |
| Sequence length | 1024 |
| Tokens / optimizer step | 16,384 |
| Planned tokens | 100,000,000 |
| Optimizer steps | 6,104 |
| Rough FLOPs (6NT) | 6.314e+16 |
| Est. hours @ 15500 tok/s | 1.79 |
| Model+Adam (rough GiB) | 1.18 |
| Checkpoint (rough GiB) | 0.98 |
| Packed tokens (rough GiB) | 0.37 |
| Single-GPU feasible? | True |
| DDP meaningful? | True |
| FSDP necessary? | False |

Notes: estimates only; activation memory and fragmentation not fully modeled.
