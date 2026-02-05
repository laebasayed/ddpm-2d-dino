# DDPM on the 2D “Dino” Dataset

**2026** · PyTorch · diffusion from scratch · 2D generative modelling

Training a **denoising diffusion probabilistic model (DDPM)** from scratch on a 2D point
cloud, then using it to generate 1000 new points that match the outline of the dataset's
"dino" shape.

The full implementation is in this repository — see [`ddpm_dino.py`](ddpm_dino.py). It is
included as code rather than as a link to a notebook.

![1000 generated points overlaid on the real dino data](results/final_results.png)

## Task

The assignment provides a tab-separated file containing 13 shape datasets of 142 (x, y)
points each. The goal is a diffusion-based generative model that produces synthetic points
matching the **dino** distribution, with two constraints:

- implement the diffusion logic yourself — forward process, training loss and sampling;
- PyTorch is allowed for tensors, autograd, optimizers and layers, but **no diffusion
  libraries** (diffusers, guided-diffusion, denoising-diffusion-pytorch).

The required output is 1000 generated points overlaid on the real samples.

## Implementation

Everything lives in one file, `ddpm_dino.py`, written as a sequence of stages.

### 1. Data

`data/Datashape.tsv` holds all 13 shapes; only the `dino` rows (142 points) are used. The
coordinates span x ∈ [22.31, 98.21] and y ∈ [2.95, 99.49], and are rescaled to
`[-1, 1]` with

```
x_norm = 2 * (x - min) / (max - min) - 1
```

so the model works on a fixed, symmetric range. The min/max are kept for denormalising
the samples afterwards.

### 2. Noise scheduler

A linear schedule over `T = 1000` steps, `β` from `1e-4` to `0.02`:

- `α_t = 1 - β_t`
- `ᾱ_t = ∏ α_i`, the cumulative product

which gives the closed-form forward process, applied in one step instead of a loop:

```
x_t = √(ᾱ_t) · x_0 + √(1 - ᾱ_t) · ε        ε ~ N(0, I)
```

`√ᾱ_t` and `√(1 - ᾱ_t)` are precomputed for all timesteps.

### 3. Time embedding

The network needs to know which noise level it is denoising. Integer timesteps are mapped
to a 64-dimensional vector with the sinusoidal embedding used in transformers:

```
emb(t) = [sin(t · ω_i), cos(t · ω_i)],    ω_i = exp(-i · ln(10000) / (half_dim - 1))
```

Nearby timesteps get similar embeddings, so the MLP can interpolate between noise levels.

### 4. Noise predictor

An MLP that takes the noisy point concatenated with its time embedding (2 + 64 = 66
inputs) and predicts the noise that was added:

```
66 → 256 → 256 → 256 → 256 → 2      (ReLU between layers, 215,042 parameters)
```

It predicts ε, not x₀ — the standard DDPM parameterisation, which keeps the regression
target at unit variance at every noise level.

### 5. Training

For each step: sample a batch of clean points, sample random timesteps, noise the points
in closed form, predict the noise, and take an MSE step:

```
L = E[ || ε - ε_θ(x_t, t) ||² ]
```

Adam, learning rate `1e-3`, batch size 64, 5000 steps. On CPU that is about 12 seconds.

![Training loss](results/training_loss.png)

### 6. Sampling

**DDPM (1000 steps).** Start from `x_T ~ N(0, I)` and walk t from T−1 down to 0:

```
x_{t-1} = 1/√α_t · (x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t)) + √β_t · z,    z ~ N(0, I)
```

with the noise term omitted at t = 0.

![Reverse diffusion](results/reverse_process.png)

**DDIM (50 steps, bonus).** The same trained network, sampled deterministically with a
subset of timesteps — no random noise, so 20× fewer network calls:

```
x_0 = (x_t - √(1-ᾱ_t) · ε_θ) / √ᾱ_t
x_{t-1} = √(ᾱ_{t-1}) · x_0 + √(1-ᾱ_{t-1}) · ε_θ
```

Measured on this machine: **0.63 s for 100 samples with DDPM (1000 steps)** versus
**0.02 s with DDIM (50 steps)** — about 25× faster. The exact ratio drifts between runs
with CPU timing noise; the magnitude does not.

### 7. Explainability (bonus)

A gradient-based check of which inputs matter at different noise levels: the magnitude of
∂ε_θ/∂x is compared for the x and y coordinates at t = 100, 500 and 900.

![Explainability](results/explainability.png)

## Results

1000 points generated with DDPM, overlaid on the 142 real dino points. The model covers
the shape rather than reproducing individual points — coverage and precision are reported
below instead of left to the eye.

![Final overlay](results/final_results.png)

| | real (142 pts) | DDPM (1000 pts) | DDIM (1000 pts) |
| --- | --- | --- | --- |
| mean x | 54.26 | 59.28 | 61.54 |
| mean y | 47.83 | 46.38 | 45.59 |
| std x | 16.71 | 18.68 | 24.60 |
| std y | 26.84 | 26.64 | 23.60 |
| x range | 22.3 – 98.2 | 13.0 – 114.5 | 5.0 – 145.2 |
| y range | 2.9 – 99.5 | −9.6 – 116.4 | −4.8 – 113.6 |

Nearest-neighbour distances in data units (smaller is better):

| Metric | DDPM | DDIM |
| --- | --- | --- |
| coverage — real → generated, mean distance | 1.24 | 1.46 |
| fraction of real points within 3.0 | 0.96 | 0.94 |
| precision — generated → real, mean distance | 4.44 | 5.80 |
| fraction of generated points within 3.0 | 0.43 | 0.40 |
| generated points inside the real bounding box | 93.1 % | 86.2 % |

The asymmetry is expected: with 142 training points and 5000 steps, the model learns the
shape of the distribution well — 96% of real points have a generated point within 3 units —
but spreads samples slightly around it rather than landing exactly on the outline.
DDPM beats DDIM on every metric, which is the usual trade-off for DDIM's speed.

## Earlier stages

| | |
| --- | --- |
| ![Original data](results/original_data.png) | ![Forward diffusion](results/forward_diffusion.png) |
| Original 142 dino points | Forward process at t = 0, 250, 500, 750, 999 |
| ![Time embeddings](results/time_embeddings.png) | ![Training loss](results/training_loss.png) |
| Sinusoidal embeddings at different timesteps | MSE training loss |

## Running it

```bash
pip install -r requirements.txt
python ddpm_dino.py
```

The script writes every figure to `results/`, plus the generated samples as
`results/generated_ddpm.csv` and `results/generated_ddim.csv` so the result can be checked
without re-training. Training and sampling take under a minute on CPU.

## Files

| Path | Contents |
| --- | --- |
| `ddpm_dino.py` | Full implementation: data, scheduler, embedding, model, training, DDPM + DDIM sampling, explainability |
| `data/Datashape.tsv` | The provided 13-shape dataset; only the `dino` rows are used |
| `results/` | Figures produced by the run, and the generated point sets |
| `requirements.txt` | PyTorch, NumPy, pandas, Matplotlib |

## Notes

- Written for the assignment's Colab workflow, and kept runnable as a plain script — the
  only change from the notebook form is that figures are saved to `results/` instead of
  displayed inline.
- No diffusion library is used anywhere; the forward process, loss and samplers are all in
  `ddpm_dino.py`.
- The optional SHAP analysis is behind a `try/except` and is skipped when `shap` is not
  installed.

## License

MIT — see [LICENSE](LICENSE). Code by Laeba Sayed, 2026.
