**Earlier exercises shown in the language models' prompt, by context size** (rows with at least one earlier answer; Qwen2.5-0.5B tokenizer)

| Context (tokens) | History cut | Earlier answers shown | Cut, 1-2 earlier (median shown) | Cut, 3-9 earlier (median shown) | Cut, 10-49 earlier (median shown) | Cut, 50+ earlier (median shown) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 72% | 20% | 3% (1) | 61% (4) | 100% (4) | 100% (4) |
| 1024 | 50% | 40% | 0% (1) | 11% (5) | 88% (10) | 100% (11) |
| 2048 | 25% | 63% | 0% (1) | 0% (6) | 35% (16) | 100% (23) |
| 4096 | 10% | 84% | 0% (1) | 0% (6) | 2% (17) | 95% (48) |
| 8192 | 2% | 99% | 0% (1) | 0% (6) | 0% (17) | 17% (68) |
