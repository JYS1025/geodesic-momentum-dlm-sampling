# Third-party notices

## MDLM

This project is designed as an inference-time extension to:

> Simple and Effective Masked Diffusion Language Models
>
> Subham Sekhar Sahoo et al.
>
> https://github.com/kuleshov-group/mdlm
> https://arxiv.org/abs/2406.07524

The compatibility target is MDLM commit
`c112c526d193436838c98d81455ee51f90309470`.

The MDLM source is licensed under the Apache License, Version 2.0, and carries
the notice `Copyright 2024 Cornell University`. No MDLM model, dataloader,
training, or configuration source files are distributed in this repository.
The sampler calls public methods and follows the reverse-transition interfaces
defined by MDLM.

## SEDD

The SEDD-compatible path follows the analytic score/transport sampling
interface included in MDLM and described in:

> Score Entropy Discrete Diffusion
>
> Aaron Lou, Chenlin Meng, Stefano Ermon
>
> https://arxiv.org/abs/2310.16834

Checkpoints and datasets are not included.
