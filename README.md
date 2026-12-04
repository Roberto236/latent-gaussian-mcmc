# latent-gaussian-mcmc

An offline Python MCMC engine for three latent Gaussian regression models:

- Gaussian regression
- interval-censored regression
- ordinal probit regression

All three models use the same Gibbs sampler, for both single regressions and
truncated Dirichlet process mixtures.

## Requirements

Python 3.9+, NumPy and SciPy. No network access or GPU is needed.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python latent_gaussian_mcmc.py                    # small ordinal demo (1 chain)
python latent_gaussian_mcmc.py --benchmark        # 2,000 ratings, 12 components, 4 chains
python latent_gaussian_mcmc.py --reference-check  # binary probit vs. numerical quadrature
```

From Python:

```python
from latent_gaussian_mcmc import fit_ordinal, SamplerConfig

posterior = fit_ordinal(x, ratings, levels=5,
                        config=SamplerConfig(components=12, warmup=1000, draws=2000),
                        seed=1)
probs = posterior.category_probabilities([0.25, 0.75])  # (draw, load, category)
```

## Correctness check

`--reference-check` fits a one-component binary probit model to 60 synthetic
observations. It then compares posterior mean probabilities at loads 0.25 and
0.75 with a quadrature reference, and requires them to agree within 0.02.

## Roadmap

- Resume runs from a checkpoint, with draws identical to an uninterrupted run
  that uses the same seed
- A cutpoint update that integrates out the latent scores, compared with the
  current latent-score Gibbs update by ESS per second for the highest-category
  probability

## License

MIT. See [LICENSE](LICENSE).
