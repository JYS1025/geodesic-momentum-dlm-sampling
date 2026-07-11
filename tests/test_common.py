import torch

from geodesic_momentum_sampling.common import (
  dynamic_alpha,
  geodesic_extrapolation,
  normalize_probabilities,
)


def test_dynamic_alpha_on_uniform_grid():
  timesteps = torch.linspace(1.0, 0.0, 11)
  assert dynamic_alpha(timesteps, index=0, c=1.0) == 0.0
  assert abs(dynamic_alpha(timesteps, index=1, c=1.0) - 0.5) < 1e-6


def test_probability_normalization():
  values = torch.tensor([[[-1.0, 1.0, 3.0]]])
  probabilities = normalize_probabilities(values)
  assert torch.all(probabilities >= 0)
  assert torch.allclose(probabilities.sum(dim=-1), torch.ones(1, 1))


def test_zero_alpha_keeps_current_coordinates():
  current = torch.tensor([[[0.6, 0.8]]])
  previous = torch.tensor([[[0.8, 0.6]]])
  output = geodesic_extrapolation(
    current=current,
    previous=previous,
    alpha=0.0,
    arccos_clamp_eps=1e-6,
    omega_small_threshold=1e-4,
  )
  assert torch.equal(output, current)
