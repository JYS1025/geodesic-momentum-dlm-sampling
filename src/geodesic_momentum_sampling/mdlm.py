"""Recursive geodesic momentum sampling for MDLM-style models.

The sampler is an inference-only extension to the Apache-2.0 MDLM reference
implementation. Model inputs remain discrete token indices; extrapolation is
performed only on square-root probability coordinates.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import Tensor

from .common import (
  dynamic_alpha,
  geodesic_extrapolation,
  l2_normalize,
  sample_categorical,
  sampling_model_state,
  simplex_probabilities,
)


@torch.no_grad()
def sample_with_geodesic_momentum(
  model: Any,
  num_steps: Optional[int] = None,
  eps: float = 1e-5,
  c: float = 1.0,
  use_ema: bool = True,
  arccos_clamp_eps: float = 1e-6,
  omega_small_threshold: float = 1e-4,
  h_ref: float = 1.0 / 50.0,
) -> Tensor:
  """Generate token IDs using MDLM reverse transitions and geodesic momentum."""
  if num_steps is None:
    num_steps = int(model.config.sampling.steps)
  if num_steps <= 0:
    raise ValueError('num_steps must be positive')
  if not (0.0 < c <= 1.0):
    raise ValueError('c must be in (0, 1]')
  if h_ref <= 0.0:
    raise ValueError('h_ref must be positive')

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
      sigma_t, _ = model.noise(t)
      sigma_next, _ = model.noise(t_next)
      if sigma_t.ndim > 1:
        sigma_t = sigma_t.squeeze(-1)
      if sigma_next.ndim > 1:
        sigma_next = sigma_next.squeeze(-1)

      h_current = float((timesteps[index] - timesteps[index + 1]).item())
      c_dynamic = c * min(1.0, h_current / h_ref)
      alpha = dynamic_alpha(timesteps, index=index, c=c_dynamic)

      probabilities = simplex_probabilities(model.forward(x_t, sigma_t))
      current_raw = l2_normalize(torch.sqrt(probabilities.clamp_min(1e-20)))
      current_hat = geodesic_extrapolation(
        current=current_raw,
        previous=previous_hat,
        alpha=alpha,
        arccos_clamp_eps=arccos_clamp_eps,
        omega_small_threshold=omega_small_threshold,
      )
      probabilities_hat = current_hat.pow(2)
      probabilities_hat = probabilities_hat / probabilities_hat.sum(
        dim=-1, keepdim=True).clamp_min(1e-12)

      move_chance_t = (1.0 - torch.exp(-sigma_t))[:, None, None]
      move_chance_next = (1.0 - torch.exp(-sigma_next))[:, None, None]
      transition = probabilities_hat * (move_chance_t - move_chance_next)
      transition[:, :, model.mask_index] = move_chance_next[:, :, 0]

      sampled = sample_categorical(transition)
      copy = (x_t != model.mask_index).to(x_t.dtype)
      x_t = copy * x_t + (1 - copy) * sampled
      previous_hat = current_hat

    if getattr(model.config.sampling, 'noise_removal', False):
      t = timesteps[-1] * torch.ones(batch_size, 1, device=device)
      sigma = model.noise(t)[0]
      if sigma.ndim > 1:
        sigma = sigma.squeeze(-1)
      x_t = model.forward(x_t, sigma).argmax(dim=-1)

    return x_t


@torch.no_grad()
def decode_with_geodesic_momentum(
  model: Any,
  **sampling_kwargs: Any,
) -> list[str]:
  """Generate and decode text with the model tokenizer."""
  token_ids = sample_with_geodesic_momentum(model, **sampling_kwargs)
  return model.tokenizer.batch_decode(token_ids)
