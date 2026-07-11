"""Compare MDLM/SEDD baselines with geodesic momentum samplers.

This script depends on a separate checkout of the MDLM reference repository;
no MDLM source files are vendored here.
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import hydra
import lightning as L
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / 'src'
if str(SOURCE_ROOT) not in sys.path:
  sys.path.insert(0, str(SOURCE_ROOT))

from geodesic_momentum_sampling import (  # noqa: E402
  sample_with_geodesic_momentum,
  sample_with_geodesic_momentum_sedd,
)


def set_seed(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def token_histogram(
  texts: Iterable[str],
  tokenizer,
  max_examples: int = 512,
  max_length: int = 256,
) -> np.ndarray:
  counts = np.zeros(tokenizer.vocab_size, dtype=np.float64)
  for index, value in enumerate(texts):
    if index >= max_examples:
      break
    token_ids = tokenizer(
      value,
      add_special_tokens=False,
      truncation=True,
      max_length=max_length,
      return_attention_mask=False,
      return_token_type_ids=False,
    )['input_ids']
    if token_ids:
      counts += np.bincount(token_ids, minlength=tokenizer.vocab_size)
  counts += 1e-12
  return counts / counts.sum()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
  midpoint = 0.5 * (p + q)
  return float(0.5 * (
    np.sum(p * np.log(p / midpoint))
    + np.sum(q * np.log(q / midpoint))))


@torch.no_grad()
def lm_perplexity(
  texts: list[str],
  eval_model,
  eval_tokenizer,
  device: torch.device,
  batch_size: int,
  max_length: int,
) -> float:
  total_nll = 0.0
  total_tokens = 0.0
  for start in range(0, len(texts), batch_size):
    encoded = eval_tokenizer(
      texts[start:start + batch_size],
      return_tensors='pt',
      return_token_type_ids=False,
      return_attention_mask=True,
      truncation=True,
      padding=True,
      max_length=max_length,
    )
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    logits = eval_model(
      input_ids=input_ids,
      attention_mask=attention_mask,
    ).logits
    nll = F.cross_entropy(
      logits[:, :-1, :].transpose(1, 2),
      input_ids[:, 1:],
      reduction='none',
    )
    shifted_mask = attention_mask[:, 1:]
    total_nll += (nll * shifted_mask).sum().item()
    total_tokens += shifted_mask.sum().item()
  return float(math.exp(total_nll / max(total_tokens, 1.0)))


def import_mdlm(mdlm_root: Path):
  required = ['configs/config.yaml', 'main.py', 'dataloader.py', 'utils.py']
  missing = [name for name in required if not (mdlm_root / name).exists()]
  if missing:
    raise FileNotFoundError(
      f'Invalid MDLM checkout at {mdlm_root}; missing: {missing}')
  sys.path.insert(0, str(mdlm_root))
  return (
    importlib.import_module('dataloader'),
    importlib.import_module('main'),
  )


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser()
  parser.add_argument('--model-kind', choices=['mdlm', 'sedd'], required=True)
  parser.add_argument(
    '--mdlm-root',
    type=Path,
    default=os.environ.get('MDLM_ROOT'),
    help='Checkout of kuleshov-group/mdlm at commit c112c526.',
  )
  parser.add_argument('--checkpoint-path', required=True)
  parser.add_argument('--backbone', default='dit')
  parser.add_argument('--steps', type=int, nargs='+', default=[10, 20, 50, 100, 256, 512])
  parser.add_argument('--num-samples', type=int)
  parser.add_argument('--eval-batch-size', type=int)
  parser.add_argument('--model-length', type=int, default=1024)
  parser.add_argument('--geodesic-c', type=float, default=1.0)
  parser.add_argument('--disable-ema', action='store_true')
  parser.add_argument('--reference-dataset', default='wikitext')
  parser.add_argument('--reference-config', default='wikitext-2-raw-v1')
  parser.add_argument('--reference-split', default='validation[:512]')
  parser.add_argument('--reference-text-field', default='text')
  parser.add_argument('--eval-model-name', default='gpt2')
  parser.add_argument('--eval-model-batch-size', type=int, default=4)
  parser.add_argument('--seed', type=int, default=1)
  parser.add_argument('--output-dir', type=Path)
  parser.add_argument('--extra-override', nargs='*', default=[])
  return parser


def main(args: argparse.Namespace) -> None:
  if args.mdlm_root is None:
    raise ValueError('Pass --mdlm-root or set MDLM_ROOT.')
  if not torch.cuda.is_available():
    raise RuntimeError('A CUDA GPU is required for this benchmark.')

  mdlm_root = args.mdlm_root.expanduser().resolve()
  dataloader, mdlm_main = import_mdlm(mdlm_root)
  num_samples = args.num_samples or (16 if args.model_kind == 'mdlm' else 32)
  eval_batch_size = args.eval_batch_size or (32 if args.model_kind == 'mdlm' else 16)
  output_dir = args.output_dir or PROJECT_ROOT / 'outputs' / args.model_kind
  output_dir.mkdir(parents=True, exist_ok=True)

  set_seed(args.seed)
  L.seed_everything(args.seed)
  predictor = 'ddpm_cache' if args.model_kind == 'mdlm' else 'analytic'
  overrides = [
    'mode=sample_eval',
    f'eval.checkpoint_path={args.checkpoint_path}',
    'data=openwebtext-split',
    'model=small',
    f'model.length={args.model_length}',
    f'sampling.predictor={predictor}',
    f'sampling.steps={max(args.steps)}',
    f'loader.eval_batch_size={eval_batch_size}',
    'sampling.num_sample_batches=1',
    f'backbone={args.backbone}',
    'eval.compute_generative_perplexity=False',
  ]
  if args.model_kind == 'sedd':
    overrides.extend(['parameterization=sedd', 'time_conditioning=True'])
  overrides.extend(args.extra_override)

  with hydra.initialize_config_dir(
    version_base=None,
    config_dir=str(mdlm_root / 'configs'),
  ):
    config = hydra.compose(config_name='config', overrides=overrides)

  tokenizer = dataloader.get_tokenizer(config)
  model = mdlm_main._load_from_checkpoint(config=config, tokenizer=tokenizer)
  device = torch.device('cuda')
  model = model.to(device).eval()
  if getattr(model, 'ema', None):
    model.ema.move_shadow_params_to_device(device)
  if args.disable_ema:
    model.ema = None
  if args.model_kind == 'sedd' and model.parameterization != 'sedd':
    raise ValueError('The loaded checkpoint is not configured for SEDD.')

  dataset_kwargs = {
    'path': args.reference_dataset,
    'split': args.reference_split,
  }
  if args.reference_config:
    dataset_kwargs['name'] = args.reference_config
  reference_dataset = load_dataset(**dataset_kwargs)
  reference_texts = [
    row[args.reference_text_field]
    for row in reference_dataset
    if row.get(args.reference_text_field, '').strip()
  ]
  reference_histogram = token_histogram(reference_texts, tokenizer)

  eval_tokenizer = AutoTokenizer.from_pretrained(args.eval_model_name)
  if eval_tokenizer.pad_token is None:
    eval_tokenizer.pad_token = eval_tokenizer.eos_token
  eval_model = AutoModelForCausalLM.from_pretrained(
    args.eval_model_name).to(device).eval()

  def baseline(steps: int) -> Tensor:
    previous_sampler = model.sampler
    try:
      model.sampler = predictor
      return model.restore_model_and_sample(num_steps=steps)
    finally:
      model.sampler = previous_sampler

  def geodesic(steps: int) -> Tensor:
    function = (
      sample_with_geodesic_momentum
      if args.model_kind == 'mdlm'
      else sample_with_geodesic_momentum_sedd
    )
    return function(
      model=model,
      num_steps=steps,
      c=args.geodesic_c,
      use_ema=not args.disable_ema,
    )

  results = []
  for steps in args.steps:
    for sampler_name, sampler in [('baseline', baseline), ('geodesic', geodesic)]:
      generated_texts = []
      seconds_per_sample = []
      batch_count = math.ceil(num_samples / eval_batch_size)
      for batch_index in range(batch_count):
        set_seed(args.seed + 1000 * (steps + 1) + batch_index)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        token_ids = sampler(steps)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        seconds_per_sample.append(elapsed / max(token_ids.shape[0], 1))
        generated_texts.extend(model.tokenizer.batch_decode(token_ids))
      generated_texts = generated_texts[:num_samples]

      results.append({
        'sampler': sampler_name,
        'steps': steps,
        'num_samples': len(generated_texts),
        'lm_ppl': lm_perplexity(
          generated_texts,
          eval_model,
          eval_tokenizer,
          device,
          args.eval_model_batch_size,
          args.model_length,
        ),
        'js_divergence': js_divergence(
          token_histogram(generated_texts, tokenizer), reference_histogram),
        'time_per_sample_sec_mean': float(np.mean(seconds_per_sample)),
        'time_per_sample_sec_std': float(np.std(seconds_per_sample)),
      })
      print(results[-1])

  frame = pd.DataFrame(results).sort_values(['steps', 'sampler'])
  frame.to_csv(output_dir / 'sampler_benchmark_results.csv', index=False)
  for metric, filename in [
    ('lm_ppl', 'pivot_lm_ppl.csv'),
    ('js_divergence', 'pivot_js_divergence.csv'),
    ('time_per_sample_sec_mean', 'pivot_time_per_sample.csv'),
  ]:
    frame.pivot(index='steps', columns='sampler', values=metric).to_csv(
      output_dir / filename)

  sns.set_theme(style='whitegrid')
  figure, axes = plt.subplots(1, 3, figsize=(18, 5))
  for axis, metric, title in zip(
    axes,
    ['lm_ppl', 'js_divergence', 'time_per_sample_sec_mean'],
    ['LM Perplexity', 'Unigram JS Divergence', 'Time / Sample'],
  ):
    sns.lineplot(
      data=frame,
      x='steps',
      y=metric,
      hue='sampler',
      style='sampler',
      marker='o',
      ax=axis,
    )
    axis.set_title(title)
  figure.tight_layout()
  figure.savefig(output_dir / 'sampler_benchmark_plots.png', dpi=180)
  plt.close(figure)


if __name__ == '__main__':
  main(build_parser().parse_args())
