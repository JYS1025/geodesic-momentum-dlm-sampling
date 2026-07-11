# Geodesic Momentum Sampling for MDLM and SEDD

Geodesic Momentum Sampling is an inference-time extension for masked discrete
diffusion language models. It recursively extrapolates categorical predictions
on the Fisher--Rao statistical manifold and inserts the resulting distribution
into an otherwise unchanged MDLM or SEDD reverse sampler.

The method requires no retraining and does not modify the model architecture,
training objective, or checkpoint format. This repository contains the
standalone sampling extension, benchmark tooling, document source, and archived
MDLM and SEDD results. It does not vendor the upstream implementation or
distribute model checkpoints.

This is an independent research extension, not an official MDLM or SEDD
release.

## Documentation

[Read the full document](https://drive.google.com/file/d/1re-c6o3uLKQngOohWAwAGgKt_6FH9b3a/preview)

The mathematically precise characterization of the method is **recursive
Fisher--Rao spherical extrapolation**. It is not presented as a probability-flow
ODE solver, and no second-order convergence claim is made.

## Method overview

At reverse index \(i\), let \(z_i\in\Delta^{V-1}\) denote a categorical
distribution for one batch element and token position:

\[
z_i =
\begin{cases}
p_{\theta,t_i}(\cdot\mid x_{t_i}), & \text{MDLM},\\[3pt]
\operatorname{Normalize}\!\left(
\widetilde q^{\mathrm{SEDD}}_{t_{i+1}\mid t_i}
\right), & \text{SEDD}.
\end{cases}
\]

The sampler:

1. maps the distribution to square-root coordinates on the unit sphere;
2. continues the spherical arc from the previous extrapolated prediction
   through the current prediction;
3. projects the continued point onto the nonnegative orthant of the sphere;
4. squares its coordinates to recover a categorical distribution.

The extrapolated coordinate is retained recursively, giving the method
persistent prediction-space momentum.

### Fisher--Rao square-root geometry

For the categorical simplex

\[
\Delta^{V-1}
=
\left\{
p\in\mathbb{R}^{V}:
p_k\geq 0,\ \sum_{k=1}^{V}p_k=1
\right\},
\]

the Fisher--Rao metric on its interior is

\[
g_p(v,w)=\sum_{k=1}^{V}\frac{v_kw_k}{p_k}.
\]

The elementwise map \(\Psi(p)=2\sqrt p\) is an isometry from the simplex
interior to the positive orthant of the sphere of radius two. The implementation
uses the equivalent unit-sphere coordinate

\[
u(p)=\sqrt p,\qquad \lVert u(p)\rVert_2=1.
\]

For \(p,q\in\operatorname{int}(\Delta^{V-1})\), the spherical angle and
Fisher--Rao distance are

\[
\omega(p,q)
=
\arccos\langle\sqrt p,\sqrt q\rangle
=
\arccos\left(\sum_k\sqrt{p_kq_k}\right),
\qquad
d_{\mathrm{FR}}(p,q)=2\omega(p,q).
\]

The distance formula extends continuously to the closed simplex, although
boundary points with zero probability are not smooth points of the
Fisher--Rao Riemannian manifold.

### Recursive spherical continuation

Let \(u_i=\sqrt{z_i}\) be the current raw coordinate and
\(\widehat u_{i-1}\) the previous extrapolated coordinate. With
\(\omega_i=\arccos\langle\widehat u_{i-1},u_i\rangle\), the update continues
spherical linear interpolation beyond its second endpoint:

\[
e_i
=
\operatorname{Slerp}
\left(\widehat u_{i-1},u_i;1+\alpha_i\right)
=
\frac{\sin(-\alpha_i\omega_i)}{\sin\omega_i}\widehat u_{i-1}
+
\frac{\sin((1+\alpha_i)\omega_i)}{\sin\omega_i}u_i.
\]

For distinct, non-antipodal points,

\[
\operatorname{Slerp}(a,b;1+\alpha)
=
\operatorname{Exp}_b\!\left[-\alpha\operatorname{Log}_b(a)\right].
\]

The unprojected update therefore follows the same great circle from \(a\)
through \(b\) for an additional fraction \(\alpha\). When \(a=b\), it is
defined by the continuous extension
\(\operatorname{Slerp}(a,a;\tau)=a\).

### Positive-orthant projection

Great-circle extrapolation can leave the nonnegative orthant. The sampler
applies

\[
\operatorname{Proj}_{+}(e)
=
\frac{[e]_+}{\lVert[e]_+\rVert_2},
\qquad
[e]_{+,k}=\max(e_k,0),
\]

and recovers the extrapolated distribution by

\[
\widehat u_i=\operatorname{Proj}_{+}(e_i),
\qquad
\widehat z_i=\widehat u_i^{\odot 2}.
\]

Whenever \(\lVert[e_i]_+\rVert_2>0\), the recovered vector is a valid
categorical distribution because it is nonnegative and
\(\sum_k\widehat z_{i,k}=\lVert\widehat u_i\rVert_2^2=1\).
This projection is a practical domain correction, not part of the exact
Fisher--Rao geodesic.

### Step coefficient and the AB2 analogy

For a descending reverse grid \(t_0>t_1>\cdots>t_N\), define
\(h_i=t_i-t_{i+1}>0\). The extrapolation coefficient is

\[
\alpha_i=c_i\frac{h_i}{2h_{i-1}},
\qquad
\alpha_0=0.
\]

The archived SEDD configuration uses \(c_i=1\). MDLM uses

\[
c_i
=
c\min\left(1,\frac{h_i}{h_{\mathrm{ref}}}\right),
\qquad
c=1,\quad h_{\mathrm{ref}}=\frac{1}{50}.
\]

For fixed \(\alpha\) and small spherical angle,

\[
\operatorname{Slerp}(a,b;1+\alpha)
=(1+\alpha)b-\alpha a+O(\omega^2).
\]

When \(c_i=1\) and \(r_i=h_i/h_{i-1}\), the leading coefficients are
\((1+r_i/2,-r_i/2)\), matching variable-step Adams--Bashforth two-step
coefficients. This is a local coefficient analogy only: the sampler
extrapolates prediction points rather than evaluating and parallel-transporting
a tangent vector field.

## Integration with MDLM and SEDD

### MDLM

MDLM predicts a clean-token distribution
\(p_{\theta,t}(\cdot\mid x_t)\). Geodesic momentum replaces it with
\(\widehat z_i\) before the absorbing reverse transition is formed. For a
masked token and reverse step \(t>s\),

\[
\widetilde q^{\mathrm{MDLM}}_{s\mid t}(k\mid x_t=\mathtt m)
=
\begin{cases}
[m(t)-m(s)]\widehat z_i(k), & k\neq\mathtt m,\\
m(s), & k=\mathtt m,
\end{cases}
\qquad
m(t)=1-e^{-\sigma(t)}.
\]

Already unmasked tokens remain unchanged. Model inputs therefore remain
discrete token indices throughout sampling.

### SEDD

SEDD forms analytic reverse-transition weights from its staggered concrete
score and transported forward kernel:

\[
\widetilde q^{\mathrm{SEDD}}_{s\mid t}
=
\mathcal{S}_{\Delta\sigma}\!\left(r_\theta(x_t,t)\right)
\odot K_{\Delta\sigma}(x_t,\cdot),
\qquad
\Delta\sigma=\sigma(t)-\sigma(s).
\]

Geodesic momentum is applied to the normalized transition, not to the score
vector itself. The squared extrapolated coordinate is then sampled with the
same categorical Gumbel-max mechanism.

## Algorithm

~~~text
Input: pretrained model, reverse grid t_0 > ... > t_N, model kind
State: discrete sample x, previous extrapolated coordinate u_hat

for i = 0, ..., N - 1:
    if MDLM:
        z_i = clean-token prediction p_theta,t_i(. | x)
    else:
        q_i = analytic SEDD transition
        z_i = Normalize(q_i)

    u_i = sqrt(z_i)
    alpha_i = c_i h_i / (2 h_{i-1}), with alpha_0 = 0

    if i == 0:
        u_hat_i = u_i
    else:
        e_i = Slerp(u_hat_{i-1}, u_i; 1 + alpha_i)
        u_hat_i = Proj_+(e_i)

    z_hat_i = u_hat_i ** 2

    if MDLM:
        insert z_hat_i into the absorbing reverse transition
        sample masked positions and copy unmasked positions
    else:
        x ~ Categorical(z_hat_i)

apply the baseline final denoising step
~~~

## Theoretical scope

The construction preserves:

- discrete model inputs;
- equality with the corresponding baseline transition at the first step,
  because \(\alpha_0=0\);
- simplex validity after a nonzero positive-orthant projection;
- the absorbing MDLM rule that already unmasked tokens remain fixed.

The method does not establish:

- a probability-flow ODE for MDLM or SEDD;
- preservation of the model's exact time marginals;
- local truncation error \(O(h^3)\) or global convergence \(O(h^2)\);
- the geometry of the full joint sequence distribution.

The prediction sequence follows a stochastic discrete path, and each token
position is treated as a separate categorical simplex. Exact zeros place
predictions on the boundary, where the Fisher--Rao metric is singular.

## Archived results

The document evaluates GPT-2 generative perplexity and unigram Jensen--Shannon
divergence at six reverse-step counts. Define

\[
\mathrm{Gain}_{\mathrm{PPL}}
=
100\frac{\mathrm{PPL}_{\mathrm{baseline}}
-\mathrm{PPL}_{\mathrm{geodesic}}}
{\mathrm{PPL}_{\mathrm{baseline}}},
\]

so positive values favor geodesic momentum.

| Model | Steps | Baseline PPL | Geodesic PPL | PPL gain |
|:---|---:|---:|---:|---:|
| MDLM | 10 | 551.953 | 407.473 | +26.18% |
| MDLM | 20 | 261.453 | 212.993 | +18.53% |
| MDLM | 50 | 140.075 | 120.542 | +13.95% |
| MDLM | 100 | 92.421 | 81.864 | +11.42% |
| MDLM | 256 | 65.431 | 65.665 | -0.36% |
| MDLM | 512 | 50.905 | 51.801 | -1.76% |
| SEDD | 10 | 486.276 | 434.932 | +10.56% |
| SEDD | 20 | 235.867 | 214.863 | +8.91% |
| SEDD | 50 | 123.169 | 114.949 | +6.67% |
| SEDD | 100 | 82.088 | 84.184 | -2.55% |
| SEDD | 256 | 59.954 | 63.276 | -5.54% |
| SEDD | 512 | 51.695 | 50.903 | +1.53% |

![Perplexity across reverse-step counts](paper/figures/quality_curves.png)

MDLM improves at 10--100 steps and approaches the baseline at higher step
counts. SEDD improves at 10--50 steps, degrades at 100--256 steps, and shows a
small improvement at 512 steps. Jensen--Shannon divergence is mixed for both
models.

The original files, additional metrics, and checksum instructions are in
[RESULTS.md](RESULTS.md).

## Repository structure

~~~text
.
├── src/geodesic_momentum_sampling/
│   ├── common.py                 # Fisher--Rao geometry and shared utilities
│   ├── mdlm.py                   # MDLM geodesic sampler
│   └── sedd.py                   # SEDD geodesic sampler
├── benchmarks/benchmark.py       # baseline/geodesic benchmark runner
├── paper/
│   ├── main.tex                  # English document
│   ├── main_ko.tex               # Korean review translation
│   ├── make_figures.py           # figure generation from archived CSV files
│   └── figures/
├── results/
│   ├── mdlm/                     # archived MDLM outputs
│   ├── sedd/                     # archived SEDD outputs
│   └── SHA256SUMS                # integrity manifest
├── tests/                        # geometry and normalization tests
├── RESULTS.md                    # archived result summary
└── THIRD_PARTY_NOTICES.md        # upstream attribution
~~~

Compiled PDF documents are local build artifacts and are excluded from Git.

## Installation

The compatibility target is:

~~~text
repository: https://github.com/kuleshov-group/mdlm
commit:     c112c526d193436838c98d81455ee51f90309470
~~~

Create the upstream environment and install this extension:

~~~bash
git clone https://github.com/kuleshov-group/mdlm.git
cd mdlm
git checkout c112c526d193436838c98d81455ee51f90309470
conda env create -f requirements.yaml
conda activate mdlm

cd /path/to/geodesic-momentum-sampling
pip install -e '.[benchmark,test]'
~~~

Checkpoints are not included. Obtain compatible checkpoints from the upstream
authors and use them under their original terms.

## Python API

### MDLM

~~~python
from geodesic_momentum_sampling import sample_with_geodesic_momentum

token_ids = sample_with_geodesic_momentum(
    model=loaded_mdlm_model,
    num_steps=50,
    c=1.0,
    use_ema=True,
)
~~~

### SEDD

~~~python
from geodesic_momentum_sampling import sample_with_geodesic_momentum_sedd

token_ids = sample_with_geodesic_momentum_sedd(
    model=loaded_sedd_model,
    num_steps=50,
    c=1.0,
    use_ema=True,
)
~~~

The model must expose the interfaces used by the MDLM Diffusion class. The SEDD
entry point additionally requires model.parameterization to equal sedd.

| Argument | Default | Meaning |
|:---|---:|:---|
| num_steps | model configuration | Number of reverse transitions |
| c | 1.0 | Global extrapolation scale |
| use_ema | True | Use available EMA parameters during sampling |
| arccos_clamp_eps | 1e-6 | Clamp margin for the spherical inner product |
| omega_small_threshold | 1e-4 | Small-angle fallback threshold |
| h_ref | 1/50 | MDLM damping reference step size |

The h_ref argument applies only to the MDLM sampler.

## Benchmarking

The benchmark runner requires a CUDA GPU, a compatible upstream checkout, and
a checkpoint.

MDLM:

~~~bash
python benchmarks/benchmark.py \
  --model-kind mdlm \
  --mdlm-root /path/to/mdlm \
  --checkpoint-path /path/to/mdlm.ckpt
~~~

SEDD:

~~~bash
python benchmarks/benchmark.py \
  --model-kind sedd \
  --mdlm-root /path/to/mdlm \
  --checkpoint-path /path/to/sedd.ckpt
~~~

The default reverse-step grid is 10, 20, 50, 100, 256, and 512. The runner
also exposes --steps, --num-samples, --seed, --geodesic-c, and --output-dir.

## Verification

Run the unit tests:

~~~bash
PYTHONPATH=src python -m pytest -q
~~~

Verify the archived results:

~~~bash
cd results
shasum -a 256 -c SHA256SUMS
~~~

Regenerate the document figure from the archived CSV files:

~~~bash
cd paper
python make_figures.py
~~~

Figure generation reads existing result files and does not run model inference.

## License and attribution

This extension is released under the Apache License 2.0. The upstream MDLM
implementation is also distributed under Apache 2.0 and remains copyright of
its respective authors. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for attribution and redistribution details.
