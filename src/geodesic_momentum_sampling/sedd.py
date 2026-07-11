"""SEDD analytic-transition sampler with geodesic momentum."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from .common import (
  dynamic_alpha,
  geodesic_extrapolation,
  l2_normalize,
  normalize_probabilities,
  sample_categorical,
  sampling_model_state,
)


@torch.no_grad()
def sample_with_geodesic_momentum_sedd(
  model: Any,
  num_steps: Optional[int] = None,
  eps: float = 1e-5,
  c: float = 1.0,
  use_ema: bool = True,
  arccos_clamp_eps: float = 1e-6,
  omega_small_threshold: float = 1e-4,
) -> Tensor:
  """Generate token IDs from SEDD analytic transitions with SLERP momentum.

  Archived experiments used ``c=1.0``. The refactored public interface honors
  other supplied values while retaining identical default behavior.
  """
  if getattr(model, 'parameterization', None) != 'sedd':
    raise ValueError("SEDD geodesic sampling requires parameterization='sedd'")
  if num_steps is None:
    num_steps = int(model.config.sampling.steps)
  if num_steps <= 0:
    raise ValueError('num_steps must be positive')
  if not (0.0 < c <= 1.0):
    raise ValueError('c must be in (0, 1]')

  device = model.device
  batch_size = int(model.config.loader.eval_batch_size)
  sequence_length = int(model.config.model.length)

  with sampling_model_state(model, use_ema=use_ema):
    x_t = model._sample_prior(batch_size, sequence_length).to(device)
    timesteps = torch.linspace(1.0, float(eps), num_steps + 1, device=device)
    dt = (1.0 - float(eps)) / num_steps
    previous_hat: Optional[Tensor] = None

    for index in range(num_steps):
      t = timesteps[index] * torch.ones(batch_size, 1, device=device)
      t_next = t - dt
      current_sigma, _ = model.noise(t)
      next_sigma, _ = model.noise(t_next)
      delta_sigma = current_sigma - next_sigma

      score = model.get_score(x_t, current_sigma)
      staggered_score = model._staggered_score(score, delta_sigma)
      transition = staggered_score * model._transp_transition(
        x_t, delta_sigma)
      probabilities = normalize_probabilities(transition)

      alpha = dynamic_alpha(timesteps, index=index, c=c)
      current_raw = l2_normalize(torch.sqrt(probabilities))
      current_hat = geodesic_extrapolation(
        current=current_raw,
        previous=previous_hat,
        alpha=alpha,
        arccos_clamp_eps=arccos_clamp_eps,
        omega_small_threshold=omega_small_threshold,
      )
      x_t = sample_categorical(normalize_probabilities(current_hat.pow(2)))
      previous_hat = current_hat

    if getattr(model.config.sampling, 'noise_removal', False):
      t = timesteps[-1] * torch.ones(batch_size, 1, device=device)
      x_t = model._denoiser_update(x_t, t)

    return x_t


@torch.no_grad()
def decode_with_geodesic_momentum_sedd(
  model: Any,
  **sampling_kwargs: Any,
) -> list[str]:
  """Generate and decode text with the model tokenizer."""
  token_ids = sample_with_geodesic_momentum_sedd(model, **sampling_kwargs)
  return model.tokenizer.batch_decode(token_ids)
