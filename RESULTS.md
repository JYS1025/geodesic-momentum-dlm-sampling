# Archived results

The files under `results/` are byte-for-byte copies of the only available
MDLM and SEDD experiment outputs. They have not been regenerated or altered
during the public-code refactor. Their hashes are recorded in
`results/SHA256SUMS`.

Verify the preserved files with:

```bash
cd results
shasum -a 256 -c SHA256SUMS
```

## MDLM generative perplexity

| Steps | Baseline | Geodesic | Relative change |
|---:|---:|---:|---:|
| 10 | 551.953 | 407.473 | -26.18% |
| 20 | 261.453 | 212.993 | -18.53% |
| 50 | 140.075 | 120.542 | -13.95% |
| 100 | 92.421 | 81.864 | -11.42% |
| 256 | 65.431 | 65.665 | +0.36% |
| 512 | 50.905 | 51.801 | +1.76% |

![MDLM archived benchmark](results/mdlm/sampler_benchmark_plots.png)

## SEDD generative perplexity

| Steps | Baseline | Geodesic | Relative change |
|---:|---:|---:|---:|
| 10 | 486.276 | 434.932 | -10.56% |
| 20 | 235.867 | 214.863 | -8.91% |
| 50 | 123.169 | 114.949 | -6.67% |
| 100 | 82.088 | 84.184 | +2.55% |
| 256 | 59.954 | 63.276 | +5.54% |
| 512 | 51.695 | 50.903 | -1.53% |

![SEDD archived benchmark](results/sedd/sampler_benchmark_plots.png)
