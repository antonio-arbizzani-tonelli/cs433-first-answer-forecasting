**Variants against each family's own outer forecasts of step 5** (difference: variant minus step 5, log loss, paired by answer, with a 95% learner-bootstrap interval)

| Family | Variant | Log loss, new wording | Difference, new wording | Difference, all |
| --- | --- | ---: | ---: | ---: |
| MLP | seed 2027 | 0.651 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| MLP | seed 3027 | 0.651 | 0.000 (−0.001, 0.001) | 0.000 (−0.001, 0.001) |
| MLP | seed 4027 | 0.651 | 0.000 (−0.001, 0.001) | −0.001 (−0.002, 0.000) |
| Matrix factorization | seed 2027 | 0.677 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| Matrix factorization | seed 3027 | 0.677 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| Matrix factorization | seed 4027 | 0.677 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| Matrix factorization | starting text representation | 0.676 | −0.001 (−0.002, 0.000) | −0.001 (−0.001, 0.000) |
| DKT | seed 2027 | 0.662 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| DKT | seed 3027 | 0.657 | −0.005 (−0.009, 0.000) | −0.004 (−0.008, 0.000) |
| DKT | seed 4027 | 0.659 | −0.003 (−0.008, 0.003) | −0.001 (−0.006, 0.004) |
| SAKT | seed 2027 | 0.669 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| SAKT | seed 3027 | 0.666 | −0.003 (−0.008, 0.002) | −0.002 (−0.006, 0.003) |
| SAKT | seed 4027 | 0.662 | −0.007 (−0.012, −0.001) | −0.002 (−0.007, 0.003) |
| simpleKT | seed 2027 | 0.665 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| simpleKT | seed 3027 | 0.665 | −0.001 (−0.007, 0.006) | −0.001 (−0.006, 0.005) |
| simpleKT | seed 4027 | 0.662 | −0.003 (−0.009, 0.003) | 0.000 (−0.006, 0.006) |
| AKT | seed 2027 | 0.671 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| AKT | seed 3027 | 0.671 | 0.000 (−0.005, 0.005) | 0.001 (−0.004, 0.006) |
| AKT | seed 4027 | 0.669 | −0.002 (−0.009, 0.005) | 0.000 (−0.006, 0.006) |
| EERNN | seed 2027 | 0.665 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| EERNN | seed 3027 | 0.667 | 0.002 (−0.004, 0.009) | 0.004 (−0.002, 0.010) |
| EERNN | seed 4027 | 0.662 | −0.002 (−0.008, 0.003) | 0.000 (−0.005, 0.005) |
| EKT | seed 2027 | 0.670 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| EKT | seed 3027 | 0.668 | −0.002 (−0.008, 0.003) | −0.001 (−0.007, 0.005) |
| EKT | seed 4027 | 0.665 | −0.005 (−0.012, 0.001) | −0.003 (−0.010, 0.003) |
| Logistic | without block T | 0.649 | −0.002 (−0.004, 0.000) | −0.001 (−0.003, 0.000) |
| Hierarchical | starting text representation | 0.659 | −0.003 (−0.006, 0.000) | −0.003 (−0.006, 0.000) |

**Convergence** (fits that stopped before their iteration limit, of all fits made here)

| Family | Converged |
| --- | ---: |
| MLP | 15 of 15 |
| Matrix factorization | 20 of 20 |

**Seconds per fit on the outer split** (mean of the fits made here)

| Family | Seconds |
| --- | ---: |
| MLP | 2 |
| Matrix factorization | 0 |
| DKT | 1 |
| SAKT | 2 |
| simpleKT | 2 |
| AKT | 2 |
| EERNN | 2 |
| EKT | 11 |
| Logistic | 0 |
| Hierarchical | 4 |
