"""Shared geometry and model-state utilities for geodesic sampling."""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import torch
from torch import Tensor


def sample_categorical(probs: Tensor) -> Tensor:
  """Sample categorical indices with the Gumbel-max construction."""
  gumbel_norm = 1e-10 - (torch.rand_like(probs) + 1e-10).log()
  return (probs / gumbel_norm).argmax(dim=-1)


def l2_normalize(x: Tensor, eps: float = 1e-12) -> Tensor:
  """Normalize the final axis with a protected denominator."""
  return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def simplex_probabilities(model_output: Tensor) -> Tensor:
  """Map logits or log probabilities to normalized simplex coordinates."""
  probs = torch.softmax(model_output, dim=-1)
  return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def normalize_probabilities(x: Tensor, eps: float = 1e-12) -> Tensor:
  """Clamp numerical negatives and normalize the final axis."""
  x = x.clamp_min(0.0)
  return x / x.sum(dim=-1, keepdim=True).clamp_min(eps)


def dynamic_alpha(timesteps: Tensor, index: int, c: float) -> float:
  """Return c * h_current / (2 * h_previous), or zero at the first step."""
  if index == 0:
    return 0.0
  h_previous = float((timesteps[index - 1] - timesteps[index]).item())
  h_current = float((timesteps[index] - timesteps[index + 1]).item())
  return c * h_current / max(2.0 * h_previous, 1e-12)


def geodesic_extrapolation(
  current: Tensor,
  previous: Optional[Tensor],
  alpha: float,
  arccos_clamp_eps: float,
  omega_small_threshold: float,
) -> Tensor:
  """Extrapolate sqrt-simplex coordinates and retract to the positive sphere.

  This intentionally preserves the numerical convention used for the archived
  experiments: dot products are clamped away from +/-1 before ``acos`` and
  negative extrapolated coordinates are removed before renormalization.
  """
  if previous is None or alpha == 0.0:
    return current

  dot = (previous * current).sum(dim=-1, keepdim=True)
  dot = torch.clamp(
    dot,
    -1.0 + arccos_clamp_eps,
    1.0 - arccos_clamp_eps,
  )
  omega = torch.acos(dot)
  sin_omega = torch.sin(omega).clamp_min(1e-12)

  coefficient_previous = torch.sin(-alpha * omega) / sin_omega
  coefficient_current = torch.sin((1.0 + alpha) * omega) / sin_omega
  extrapolated = (
    coefficient_previous * previous
    + coefficient_current * current
  )

  use_current = omega < omega_small_threshold
  extrapolated = torch.where(use_current, current, extrapolated)
  return l2_normalize(torch.relu(extrapolated))


@contextmanager
def sampling_model_state(model: Any, use_ema: bool) -> Iterator[None]:
  """Temporarily select evaluation/EMA state and restore it on exit."""
  backbone_was_training = model.backbone.training
  noise_was_training = model.noise.training
  model.backbone.eval()
  model.noise.eval()

  ema_is_active = bool(use_ema and getattr(model, 'ema', None))
  parameters = lambda: itertools.chain(  # noqa: E731
    model.backbone.parameters(), model.noise.parameters())
  if ema_is_active:
    model.ema.store(parameters())
    model.ema.copy_to(parameters())

  try:
    yield
  finally:
    if ema_is_active:
      model.ema.restore(parameters())
    model.backbone.train(backbone_was_training)
    model.noise.train(noise_was_training)
