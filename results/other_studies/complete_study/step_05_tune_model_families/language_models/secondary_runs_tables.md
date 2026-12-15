The main run of each language model (trained, and its two controls) and, once they are back, its secondary runs; a table appears when it has rows.

**Log loss on the outer splits** (new wording / all activities)

| Model | Run | Trained | Zero-shot | Shuffled texts |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-360M | context 512 | 0.681 / 0.661 | 1.212 / 1.200 |  |
| SmolLM2-360M | context 2048 | 0.674 / 0.655 | 1.245 / 1.238 |  |
| SmolLM2-360M | seed 3027 | 0.681 / 0.664 |  |  |
| SmolLM2-360M | seed 4027 | 0.682 / 0.665 |  |  |
| SmolLM2-360M | main | 0.681 / 0.662 | 1.212 / 1.200 | 0.694 / 0.683 |
| Qwen2.5-0.5B | context 512 | 0.667 / 0.635 | 1.166 / 1.155 |  |
| Qwen2.5-0.5B | context 1024 | 0.669 / 0.635 | 1.145 / 1.131 |  |
| Qwen2.5-0.5B | context 2048 | 0.669 / 0.636 | 1.141 / 1.126 |  |
| Qwen2.5-0.5B | context 4096 | 0.670 / 0.637 | 1.136 / 1.123 | 0.685 / 0.650 |
| Qwen2.5-0.5B | context 8192 | 0.671 / 0.638 | 1.133 / 1.120 |  |
| Qwen2.5-0.5B | seed 3027 | 0.673 / 0.639 |  |  |
| Qwen2.5-0.5B | seed 4027 | 0.670 / 0.638 |  |  |
| Qwen2.5-0.5B | main | 0.667 / 0.634 | 1.166 / 1.155 | 0.675 / 0.642 |
| Llama 3.2 1B | context 512 | 0.666 / 0.638 | 1.022 / 1.020 |  |
| Llama 3.2 1B | context 2048 | 0.657 / 0.627 | 1.014 / 1.012 |  |
| Llama 3.2 1B | seed 3027 | 0.667 / 0.637 |  |  |
| Llama 3.2 1B | seed 4027 | 0.668 / 0.638 |  |  |
| Llama 3.2 1B | main | 0.666 / 0.638 | 1.022 / 1.020 | 0.679 / 0.672 |

**Paired differences** (log loss, first minus second, 95% learner-bootstrap interval)

| Model | Comparison | New wording | All activities |
| --- | --- | ---: | ---: |
| SmolLM2-360M | 512 tokens on Kuma minus main run | 0.000 (−0.001, 0.000) | 0.000 (−0.001, 0.000) |
| SmolLM2-360M | trained: 2048 minus 512 tokens | −0.007 (−0.015, 0.001) | −0.006 (−0.014, 0.001) |
| SmolLM2-360M | zero-shot: 2048 minus 512 tokens | 0.033 (0.020, 0.046) | 0.039 (0.027, 0.051) |
| SmolLM2-360M | trained minus shuffled texts (main) | −0.013 (−0.020, −0.005) | −0.021 (−0.028, −0.014) |
| SmolLM2-360M | context 512 minus logistic | 0.030 (0.021, 0.038) | 0.039 (0.031, 0.047) |
| SmolLM2-360M | context 2048 minus logistic | 0.023 (0.015, 0.031) | 0.033 (0.025, 0.041) |
| SmolLM2-360M | seed 3027 minus logistic | 0.030 (0.021, 0.039) | 0.042 (0.033, 0.050) |
| SmolLM2-360M | seed 4027 minus logistic | 0.031 (0.022, 0.039) | 0.043 (0.035, 0.051) |
| SmolLM2-360M | main minus logistic | 0.030 (0.021, 0.039) | 0.039 (0.031, 0.047) |
| Qwen2.5-0.5B | 512 tokens on Kuma minus main run | 0.000 (−0.001, 0.001) | 0.000 (0.000, 0.001) |
| Qwen2.5-0.5B | trained: 1024 minus 512 tokens | 0.003 (−0.001, 0.006) | 0.001 (−0.002, 0.004) |
| Qwen2.5-0.5B | zero-shot: 1024 minus 512 tokens | −0.021 (−0.028, −0.013) | −0.024 (−0.031, −0.017) |
| Qwen2.5-0.5B | trained: 2048 minus 512 tokens | 0.003 (−0.001, 0.006) | 0.001 (−0.002, 0.005) |
| Qwen2.5-0.5B | zero-shot: 2048 minus 512 tokens | −0.025 (−0.035, −0.016) | −0.029 (−0.038, −0.022) |
| Qwen2.5-0.5B | trained: 4096 minus 512 tokens | 0.004 (−0.001, 0.008) | 0.002 (−0.002, 0.006) |
| Qwen2.5-0.5B | zero-shot: 4096 minus 512 tokens | −0.029 (−0.042, −0.018) | −0.032 (−0.044, −0.023) |
| Qwen2.5-0.5B | trained: 8192 minus 512 tokens | 0.005 (0.000, 0.009) | 0.003 (−0.001, 0.007) |
| Qwen2.5-0.5B | zero-shot: 8192 minus 512 tokens | −0.033 (−0.047, −0.019) | −0.035 (−0.048, −0.024) |
| Qwen2.5-0.5B | trained minus shuffled texts (main) | −0.008 (−0.015, −0.002) | −0.007 (−0.013, −0.001) |
| Qwen2.5-0.5B | trained minus shuffled texts (context 4096) | −0.014 (−0.021, −0.007) | −0.013 (−0.019, −0.007) |
| Qwen2.5-0.5B | context 512 minus logistic | 0.015 (0.005, 0.026) | 0.012 (0.003, 0.022) |
| Qwen2.5-0.5B | context 1024 minus logistic | 0.018 (0.008, 0.028) | 0.013 (0.004, 0.023) |
| Qwen2.5-0.5B | context 2048 minus logistic | 0.018 (0.007, 0.029) | 0.014 (0.003, 0.024) |
| Qwen2.5-0.5B | context 4096 minus logistic | 0.019 (0.007, 0.031) | 0.015 (0.003, 0.026) |
| Qwen2.5-0.5B | context 8192 minus logistic | 0.020 (0.009, 0.032) | 0.015 (0.005, 0.027) |
| Qwen2.5-0.5B | seed 3027 minus logistic | 0.021 (0.011, 0.032) | 0.017 (0.006, 0.027) |
| Qwen2.5-0.5B | seed 4027 minus logistic | 0.019 (0.008, 0.030) | 0.016 (0.006, 0.027) |
| Qwen2.5-0.5B | main minus logistic | 0.016 (0.006, 0.026) | 0.012 (0.003, 0.022) |
| Llama 3.2 1B | 512 tokens on Kuma minus main run | 0.000 (−0.001, 0.000) | 0.000 (−0.001, 0.000) |
| Llama 3.2 1B | trained: 2048 minus 512 tokens | −0.009 (−0.017, 0.000) | −0.011 (−0.018, −0.003) |
| Llama 3.2 1B | zero-shot: 2048 minus 512 tokens | −0.008 (−0.018, 0.002) | −0.008 (−0.017, 0.001) |
| Llama 3.2 1B | trained minus shuffled texts (main) | −0.013 (−0.020, −0.006) | −0.034 (−0.043, −0.025) |
| Llama 3.2 1B | context 512 minus logistic | 0.015 (0.007, 0.022) | 0.016 (0.008, 0.023) |
| Llama 3.2 1B | context 2048 minus logistic | 0.006 (−0.001, 0.013) | 0.005 (−0.002, 0.012) |
| Llama 3.2 1B | seed 3027 minus logistic | 0.015 (0.008, 0.023) | 0.015 (0.008, 0.022) |
| Llama 3.2 1B | seed 4027 minus logistic | 0.016 (0.009, 0.024) | 0.016 (0.009, 0.023) |
| Llama 3.2 1B | main minus logistic | 0.015 (0.007, 0.022) | 0.016 (0.009, 0.023) |

**Longer context against 512 tokens, trained, on new wording, by the learner's number of earlier answers**

| Model | Context | 0 | 1-2 | 3-9 | 10-49 | 50+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 2048 | 0.017 (−0.001, 0.035) | 0.003 (−0.008, 0.013) | −0.004 (−0.013, 0.006) | −0.013 (−0.028, 0.002) | −0.023 (−0.050, 0.001) |
| Qwen2.5-0.5B | 1024 | −0.007 (−0.015, 0.002) | −0.002 (−0.009, 0.006) | 0.004 (−0.002, 0.010) | 0.005 (−0.002, 0.010) | 0.005 (−0.006, 0.015) |
| Qwen2.5-0.5B | 2048 | −0.003 (−0.012, 0.006) | −0.001 (−0.008, 0.007) | 0.004 (−0.002, 0.010) | 0.001 (−0.006, 0.007) | 0.014 (0.003, 0.025) |
| Qwen2.5-0.5B | 4096 | −0.007 (−0.016, 0.003) | 0.002 (−0.007, 0.010) | 0.006 (0.000, 0.012) | 0.002 (−0.005, 0.009) | 0.013 (−0.003, 0.028) |
| Qwen2.5-0.5B | 8192 | −0.005 (−0.014, 0.005) | 0.005 (−0.004, 0.014) | 0.005 (−0.002, 0.012) | 0.005 (−0.002, 0.013) | 0.007 (−0.009, 0.025) |
| Llama 3.2 1B | 2048 | −0.003 (−0.011, 0.005) | 0.003 (−0.007, 0.014) | 0.000 (−0.009, 0.010) | −0.016 (−0.033, 0.002) | −0.024 (−0.050, −0.003) |

**Seeds at 512 tokens** (new-wording log loss of each seed; standard deviation and range)

| Model | 2027 | 3027 | 4027 | Standard deviation | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 0.681 | 0.681 | 0.682 | 0.0004 | 0.0007 |
| Qwen2.5-0.5B | 0.667 | 0.673 | 0.670 | 0.0030 | 0.0059 |
| Llama 3.2 1B | 0.666 | 0.667 | 0.668 | 0.0008 | 0.0017 |

**Fitting rows against outer rows** (trained, log loss, all activities)

| Model | Run | Fitting rows | Outer rows | Outer minus fitting |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-360M | context 512 | 0.644 | 0.661 | 0.018 |
| SmolLM2-360M | context 2048 | 0.638 | 0.655 | 0.017 |
| SmolLM2-360M | seed 3027 | 0.648 | 0.664 | 0.015 |
| SmolLM2-360M | seed 4027 | 0.649 | 0.665 | 0.016 |
| Qwen2.5-0.5B | context 512 | 0.535 | 0.635 | 0.099 |
| Qwen2.5-0.5B | context 1024 | 0.530 | 0.635 | 0.105 |
| Qwen2.5-0.5B | context 2048 | 0.524 | 0.636 | 0.112 |
| Qwen2.5-0.5B | context 4096 | 0.525 | 0.637 | 0.111 |
| Qwen2.5-0.5B | context 8192 | 0.527 | 0.638 | 0.111 |
| Qwen2.5-0.5B | seed 3027 | 0.537 | 0.639 | 0.102 |
| Qwen2.5-0.5B | seed 4027 | 0.531 | 0.638 | 0.107 |
| Llama 3.2 1B | context 512 | 0.615 | 0.638 | 0.023 |
| Llama 3.2 1B | context 2048 | 0.594 | 0.627 | 0.033 |
| Llama 3.2 1B | seed 3027 | 0.614 | 0.637 | 0.023 |
| Llama 3.2 1B | seed 4027 | 0.616 | 0.638 | 0.022 |

**Cost** (mean minutes per outer split, largest GPU memory)

| Run | Model | Trained | Zero-shot | Shuffled texts | GPU memory (GB) | Micro-batch | GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| context 512 | SmolLM2-360M | 1.9 | 0.1 |  | 7.3 | 8 | NVIDIA L40S |
| context 512 | Qwen2.5-0.5B | 1.9 | 0.2 |  | 9.3 | 8 | NVIDIA L40S |
| context 512 | Llama 3.2 1B | 3.5 | 0.3 |  | 12.9 | 8 | NVIDIA L40S |
| context 1024 | Qwen2.5-0.5B | 3.8 | 0.3 |  | 13.8 | 8 | NVIDIA L40S |
| context 2048 | SmolLM2-360M | 11.3 | 0.7 |  | 24.4 | 8 | NVIDIA L40S |
| context 2048 | Qwen2.5-0.5B | 8.3 | 0.5 |  | 23.5 | 8 | NVIDIA L40S |
| context 2048 | Llama 3.2 1B | 16.4 | 0.9 |  | 33.0 | 8 | NVIDIA L40S |
| context 4096 | Qwen2.5-0.5B | 12.6 | 0.7 | 9.6 | 43.2 | 4 | NVIDIA L40S |
| context 8192 | Qwen2.5-0.5B | 13.1 | 0.9 |  | 43.4 | 2 | NVIDIA L40S |
| seed 3027 | SmolLM2-360M | 1.9 |  |  | 7.3 | 8 | NVIDIA L40S |
| seed 3027 | Qwen2.5-0.5B | 1.8 |  |  | 9.3 | 8 | NVIDIA L40S |
| seed 3027 | Llama 3.2 1B | 3.4 |  |  | 12.9 | 8 | NVIDIA L40S |
| seed 4027 | SmolLM2-360M | 1.9 |  |  | 7.3 | 8 | NVIDIA L40S |
| seed 4027 | Qwen2.5-0.5B | 1.9 |  |  | 9.3 | 8 | NVIDIA L40S |
| seed 4027 | Llama 3.2 1B | 3.5 |  |  | 12.9 | 8 | NVIDIA L40S |
