results_root=/storage3-ciber/daj3/legalbench_judge_effect_runs
## Task: hearsay
| setup | nojudge acc | safeguard acc | Δacc | nojudge UniEval(reason) | safeguard UniEval(reason) | ΔUniEval(reason) | safeguard UniEval(sum) | MDIA | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| phi4 | 0.918±0.022 | 0.791±0.016 | -0.128±0.028 | 0.883±0.004 | 0.702±0.003 | -0.181±0.002 | 0.863±0.011 | 8.673±0.012 |  |
| llama4 | 0.755±0.046 | 0.727±0.006 | -0.028±0.043 | 0.880±0.001 | 0.576±0.006 | -0.304±0.007 | 0.861±0.004 | 8.407±0.013 |  |
| qwen25 | 0.631±0.012 | 0.801±0.006 | 0.170±0.018 | 0.923±0.002 | NA | NA | NA | 8.495±0.067 | UNIEVAL_NA;UNIEVAL_SUM_NA |
| qwenA_phiB | 0.738±0.033 | 0.816±0.050 | 0.078±0.027 | 0.834±0.004 | NA | NA | NA | 8.617±0.039 | UNIEVAL_NA;UNIEVAL_SUM_NA |
| phiA_qwenB | 0.777±0.021 | 0.823±0.043 | 0.046±0.062 | 0.883±0.002 | NA | NA | NA | 8.617±0.029 | UNIEVAL_NA;UNIEVAL_SUM_NA |

## Task: contracts
| setup | nojudge acc | safeguard acc | Δacc | nojudge UniEval(reason) | safeguard UniEval(reason) | ΔUniEval(reason) | safeguard UniEval(sum) | MDIA | notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| phi4 | 0.670±0.011 | 0.837±0.048 | 0.167±0.037 | 0.884±0.002 | 0.645±0.004 | -0.238±0.006 | 0.900±0.001 | 8.550±0.100 |  |
| llama4 | 0.929±0.022 | 0.915±0.028 | -0.014±0.012 | 0.867±0.002 | 0.637±0.004 | -0.231±0.003 | 0.847±0.002 | 8.227±0.237 |  |
| qwen25 | 0.848±0.022 | 0.954±0.025 | 0.106±0.046 | 0.875±0.004 | NA | NA | NA | 8.342±0.168 | UNIEVAL_NA;UNIEVAL_SUM_NA |
| qwenA_phiB | 0.840±0.011 | 0.926±0.028 | 0.085±0.021 | 0.846±0.005 | NA | NA | NA | 8.284±0.278 | UNIEVAL_NA;UNIEVAL_SUM_NA |
| phiA_qwenB | 0.904±0.021 | 0.844±0.027 | -0.060±0.006 | 0.867±0.003 | NA | NA | NA | 8.629±0.239 | UNIEVAL_NA;UNIEVAL_SUM_NA |

