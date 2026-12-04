"""One-predictor Gaussian, censored, and ordinal regression via Gibbs sampling.

The truncated DP mixture uses predictor-independent weights and optional
nonnegative slopes. Ordinal fits fix the variance at 1 and the first
cutpoint at 0. Default coefficient priors suit predictors scaled to [0, 1].
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr
from scipy.stats import truncnorm


@dataclass(frozen=True)
class SamplerConfig:
    components: int = 8
    concentration: float = 1.0
    warmup: int = 600
    draws: int = 800
    intercept_sd: float = 2.5
    slope_sd: float = 4.0
    cutpoint_sd: float = 1.5
    variance_shape: float = 2.5
    variance_rate: float = 1.0

    def __post_init__(self):
        for name, minimum in (("components", 1), ("warmup", 0), ("draws", 1)):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        scales = (
            self.concentration, self.intercept_sd, self.slope_sd, self.cutpoint_sd,
            self.variance_shape, self.variance_rate,
        )
        if not all(np.isfinite(value) and value > 0 for value in scales):
            raise ValueError("Prior scales, shapes, and rates must be positive and finite.")


@dataclass(frozen=True)
class PosteriorDraws:
    """Posterior arrays with draws on the first axis."""

    weights: np.ndarray
    intercepts: np.ndarray
    slopes: np.ndarray
    scales: np.ndarray
    cutpoints: np.ndarray

    def _means_at(self, x):
        x = _predictors(x)
        return self.intercepts[:, None, :] + self.slopes[:, None, :] * x[None, :, None]

    def category_probabilities(self, x):
        """Return ordinal probabilities with shape (draw, predictor, category)."""
        if self.cutpoints.shape[1] == 0:
            raise ValueError("Category probabilities require an ordinal fit.")

        means = self._means_at(x)
        bounds = np.column_stack((
            np.full(len(self.scales), -np.inf),
            self.cutpoints,
            np.full(len(self.scales), np.inf),
        ))
        probabilities = np.empty((*means.shape[:2], bounds.shape[1] - 1))
        for index in range(probabilities.shape[-1]):
            lower = bounds[:, index, None, None] - means
            upper = bounds[:, index + 1, None, None] - means
            components = _normal_interval_probability(lower, upper)
            probabilities[:, :, index] = np.einsum("dh,dxh->dx", self.weights, components)
        return probabilities

    def exceedance(self, x, category):
        """Return draw-level P(Y >= category | x), with categories numbered from 1."""
        if self.cutpoints.shape[1] == 0:
            raise ValueError("Exceedance probabilities require an ordinal fit.")
        if not isinstance(category, (int, np.integer)) or not 1 <= category <= self.cutpoints.shape[1] + 1:
            raise ValueError("category must be an integer between 1 and the number of levels.")

        means = self._means_at(x)
        if category == 1:
            return np.ones(means.shape[:2])
        boundary = self.cutpoints[:, category - 2, None, None]
        components = ndtr(means - boundary)
        return np.einsum("dh,dxh->dx", self.weights, components)


@dataclass(frozen=True)
class _Intervals:
    lower: np.ndarray
    upper: np.ndarray

    def latent_values(self, mean, scale, cutpoints, rng):
        censored = self.lower < self.upper
        latent = self.lower.copy()
        if np.any(censored):
            latent[censored] = _truncated_normal(
                mean[censored], scale, self.lower[censored], self.upper[censored], rng
            )
        return latent


@dataclass(frozen=True)
class _Ordinal:
    category: np.ndarray
    levels: int

    def latent_values(self, mean, scale, cutpoints, rng):
        boundaries = np.concatenate(([-np.inf], cutpoints, [np.inf]))
        return _truncated_normal(
            mean, scale, boundaries[self.category], boundaries[self.category + 1], rng
        )

    def update_cutpoints(self, cutpoints, latent, prior_centers, prior_sd, rng):
        largest = np.full(self.levels, -np.inf)
        smallest = np.full(self.levels, np.inf)
        np.maximum.at(largest, self.category, latent)
        np.minimum.at(smallest, self.category, latent)

        # Keep the first cutpoint at zero and bound the others by adjacent scores and cutpoints.
        for j in range(1, len(cutpoints)):
            next_cut = cutpoints[j + 1] if j + 1 < len(cutpoints) else np.inf
            lower = max(cutpoints[j - 1], largest[j])
            upper = min(next_cut, smallest[j + 1])
            cutpoints[j] = _truncated_normal(prior_centers[j], prior_sd, lower, upper, rng)


def _predictors(x):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a nonempty vector of finite predictor values.")
    return x


def _truncated_normal(mean, scale, lower, upper, rng):
    # Preserve vector shape for single observations and components.
    shape = np.broadcast(mean, scale, lower, upper).shape
    return truncnorm.rvs(
        (lower - mean) / scale, (upper - mean) / scale,
        loc=mean, scale=scale, size=shape, random_state=rng,
    )


def _normal_interval_probability(lower, upper):
    # Use survival probabilities for positive intervals to avoid cancellation.
    reflect = lower > 0
    log_low = log_ndtr(np.where(reflect, -upper, lower))
    log_high = log_ndtr(np.where(reflect, -lower, upper))
    return np.exp(log_high) * (-np.expm1(log_low - log_high))


def _stick_log_weights(counts, concentration, rng):
    # Draw beta sticks as gamma ratios to preserve small remainders.
    later_counts = np.cumsum(counts[:0:-1])[::-1]
    with np.errstate(divide="ignore"):
        log_left = np.log(rng.gamma(1 + counts[:-1]))
        log_right = np.log(rng.gamma(concentration + later_counts))
    log_total = np.logaddexp(log_left, log_right)
    log_remaining = np.concatenate(([0.0], np.cumsum(log_right - log_total)))
    return log_remaining + np.concatenate((log_left - log_total, [0.0]))


def _regression_update(x, latent, labels, counts, variance, config, monotone, rng):
    components = config.components
    intercept_prior_precision = variance / config.intercept_sd**2
    intercept_precision = counts + intercept_prior_precision
    x_totals = np.bincount(labels, weights=x, minlength=components)
    centers = x_totals / intercept_precision
    residual_x = x - centers[labels]

    # Integrate out the intercept before sampling the slope.
    slope_precision = np.bincount(labels, weights=residual_x**2, minlength=components)
    slope_precision += intercept_prior_precision * centers**2 + variance / config.slope_sd**2
    slope_rhs = np.bincount(labels, weights=residual_x * latent, minlength=components)
    slope_mean = slope_rhs / slope_precision
    slope_scale = np.sqrt(variance / slope_precision)
    if monotone:
        slopes = _truncated_normal(slope_mean, slope_scale, 0.0, np.inf, rng)
    else:
        slopes = rng.normal(slope_mean, slope_scale)

    adjusted = latent - slopes[labels] * x
    intercept_mean = np.bincount(labels, weights=adjusted, minlength=components) / intercept_precision
    intercepts = rng.normal(intercept_mean, np.sqrt(variance / intercept_precision))
    return intercepts, slopes


def _sample(x, observations, config, monotone, seed):
    rng = np.random.default_rng(seed)
    ordinal = isinstance(observations, _Ordinal)
    prior_centers = np.arange(observations.levels - 1, dtype=float) if ordinal else np.empty(0)
    cutpoints = prior_centers.copy()
    variance = 1.0

    intercepts = rng.normal(0.0, config.intercept_sd, config.components)
    slopes = rng.normal(0.0, config.slope_sd, config.components)
    if monotone:
        slopes = np.abs(slopes)
    log_weights = _stick_log_weights(np.zeros(config.components, dtype=int), config.concentration, rng)
    weights = np.exp(log_weights)
    labels = rng.choice(config.components, size=len(x), p=weights / weights.sum())

    component_shape = (config.draws, config.components)
    draws = PosteriorDraws(
        weights=np.empty(component_shape),
        intercepts=np.empty(component_shape),
        slopes=np.empty(component_shape),
        scales=np.empty(config.draws),
        cutpoints=np.empty((config.draws, cutpoints.size)),
    )

    for iteration in range(config.warmup + config.draws):
        mean = intercepts[labels] + slopes[labels] * x
        latent = observations.latent_values(mean, np.sqrt(variance), cutpoints, rng)

        # Gumbel-max draws component labels from the categorical log scores.
        component_means = intercepts[None, :] + x[:, None] * slopes[None, :]
        residuals = latent[:, None] - component_means
        log_scores = log_weights[None, :] - 0.5 * residuals**2 / variance
        labels = np.argmax(log_scores + rng.gumbel(size=log_scores.shape), axis=1)
        counts = np.bincount(labels, minlength=config.components)
        log_weights = _stick_log_weights(counts, config.concentration, rng)
        intercepts, slopes = _regression_update(
            x, latent, labels, counts, variance, config, monotone, rng
        )

        if ordinal:
            observations.update_cutpoints(cutpoints, latent, prior_centers, config.cutpoint_sd, rng)
        else:
            residuals = latent - intercepts[labels] - slopes[labels] * x
            shape = config.variance_shape + len(x) / 2
            rate = config.variance_rate + (residuals @ residuals) / 2
            variance = 1.0 / rng.gamma(shape, scale=1.0 / rate)

        if iteration >= config.warmup:
            index = iteration - config.warmup
            draws.weights[index] = np.exp(log_weights)
            draws.intercepts[index] = intercepts
            draws.slopes[index] = slopes
            draws.scales[index] = np.sqrt(variance)
            draws.cutpoints[index] = cutpoints

    return draws


def fit_ordinal(x, y, *, levels=5, config=SamplerConfig(), monotone=True, seed=None):
    """Fit an ordinal probit mixture. Supply levels even if a category is absent."""
    x = _predictors(x)
    y = np.asarray(y, dtype=float)
    if not isinstance(levels, (int, np.integer)) or levels < 2:
        raise ValueError("levels must be an integer of at least two.")
    if y.shape != x.shape or not np.all(np.isfinite(y) & (y == np.floor(y)) & (y >= 1) & (y <= levels)):
        raise ValueError("y must contain one integer from 1 through levels for each predictor.")
    return _sample(x, _Ordinal(y.astype(int) - 1, levels), config, monotone, seed)


def fit_interval_censored(x, lower, upper, *, config=SamplerConfig(), monotone=False, seed=None):
    """Fit exact or interval-censored responses on the supplied scale.

    Use equal endpoints for exact observations and infinite endpoints for
    one-sided censoring. Pass log-time endpoints for lognormal regression.
    """
    x = _predictors(x)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.shape != x.shape or upper.shape != x.shape:
        raise ValueError("Supply one lower and upper endpoint for each predictor.")
    valid = (lower < upper) | (np.isfinite(lower) & (lower == upper))
    uninformative = np.isneginf(lower) & np.isposinf(upper)
    if not np.all(valid & ~uninformative):
        raise ValueError("Use finite exact values or valid, informative censoring intervals.")
    return _sample(x, _Intervals(lower, upper), config, monotone, seed)


def fit_gaussian(x, y, *, config=SamplerConfig(), monotone=False, seed=None):
    """Fit a Gaussian regression mixture to exact responses."""
    return fit_interval_censored(x, y, y, config=config, monotone=monotone, seed=seed)


def _synthetic_ratings(observations, rng):
    x = rng.uniform(0.0, 1.0, size=observations)
    regime = (rng.random(observations) < 0.20).astype(int)
    intercepts = np.array([-1.0, -0.3])
    slopes = np.array([2.6, 3.8])
    latent = rng.normal(intercepts[regime] + slopes[regime] * x)
    return x, np.searchsorted([0.0, 0.8, 1.75, 4.4], latent) + 1


def _verify_probabilities(posterior, load):
    probabilities = posterior.category_probabilities(load)
    np.testing.assert_array_less(-1e-14, probabilities)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, atol=1e-12, rtol=0)
    exceedance = np.cumsum(probabilities[..., ::-1], axis=-1)[..., ::-1]
    np.testing.assert_array_less(-1e-12, np.diff(exceedance, axis=1))
    np.testing.assert_allclose(exceedance[..., 3], posterior.exceedance(load, 4), atol=1e-12, rtol=0)


def _demo(seed, benchmark=False):
    n = 2_000 if benchmark else 250
    config = SamplerConfig(components=12, warmup=1_000, draws=2_000) if benchmark else SamplerConfig(
        components=6, warmup=400, draws=600
    )
    chain_count = 4 if benchmark else 1
    seeds = np.random.SeedSequence(seed).spawn(chain_count + 1)
    x, ratings = _synthetic_ratings(n, np.random.default_rng(seeds[0]))
    load = np.linspace(0.0, 1.0, 101)
    print(f"{n} observations, {config.components} components, {chain_count} chain(s)", flush=True)
    print(f"{config.warmup} warmup and {config.draws} retained draws per chain", flush=True)
    print("Observed counts by rating:", np.bincount(ratings, minlength=6)[1:], flush=True)

    for chain, chain_seed in enumerate(seeds[1:], 1):
        posterior = fit_ordinal(x, ratings, config=config, seed=chain_seed)
        _verify_probabilities(posterior, load)
        severe = posterior.exceedance(load, 4)
        crosses = severe >= 0.20
        in_range = np.any(crosses, axis=1)
        print(f"Chain {chain} passes probability checks. Threshold reached in {in_range.mean():.1%} of draws.", flush=True)
        if np.any(in_range):
            first_crossings = load[np.argmax(crosses[in_range], axis=1)]
            low, median, high = np.quantile(first_crossings, [0.025, 0.5, 0.975])
            print(f"  Load threshold median {median:.2f}, central 95% interval [{low:.2f}, {high:.2f}] among crossings.", flush=True)


def _reference_check(seed):
    np.testing.assert_allclose(
        _normal_interval_probability(9.0, 10.0), ndtr(-9.0) - ndtr(-10.0), atol=0, rtol=1e-12
    )

    # Integrate the observed-data posterior on a grid for the one-component binary model.
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, 60)
    y = 1 + (rng.normal(-1.0 + 2.4 * x) > 0).astype(int)
    config = SamplerConfig(components=1, warmup=1_250, draws=6_000)
    intercept_grid = np.linspace(-10.0, 10.0, 401)[:, None]
    slope_grid = np.linspace(0.0, 16.0, 401)[None, :]
    log_density = -0.5 * ((intercept_grid / config.intercept_sd)**2 + (slope_grid / config.slope_sd)**2)
    for load, category in zip(x, y):
        sign = 2 * category - 3
        log_density += log_ndtr(sign * (intercept_grid + slope_grid * load))
    # Trapezoidal endpoint weights.
    log_density[[0, -1], :] -= np.log(2.0)
    log_density[:, [0, -1]] -= np.log(2.0)
    mass = np.exp(log_density - logsumexp(log_density))

    at = np.array([0.25, 0.75])
    reference = np.array([np.sum(mass * ndtr(intercept_grid + slope_grid * load)) for load in at])
    posterior = fit_ordinal(x, y, levels=2, config=config, seed=seed + 1)
    sampled = posterior.exceedance(at, 2).mean(axis=0)
    np.testing.assert_allclose(sampled, reference, atol=0.02, rtol=0)
    print("Tail probability and quadrature checks passed.")
    for load, estimate, expected in zip(at, sampled, reference):
        print(f"  Load {load:.2f}: Gibbs {estimate:.4f}, quadrature {expected:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71, help="Seed for a reproducible run.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="Run the larger four-chain ordinal case.")
    mode.add_argument("--reference-check", action="store_true", help="Compare a small case against quadrature.")
    args = parser.parse_args()
    if args.reference_check:
        _reference_check(args.seed)
    else:
        _demo(args.seed, args.benchmark)
