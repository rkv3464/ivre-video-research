# Architecture and mathematical baseline

## Data flow

```text
prompt UTF-8 bytes -> embedding + prompt position/type --+
brand style bytes -> embedding + style position/type ----+-> cross-attention context
brand colors -> ordered RGB + masks -> palette MLP ------+
                                                          |
random t -> sinusoidal embedding -> MLP -> residual FiLM   |
                                                          v
clean B,C,T,H,W -> Gaussian forward noise -> 3D convolutional encoder
       -> spatially downsampled features -> 3D residual blocks
       -> space-time queries attend to conditioning tokens
       -> 3D residual blocks -> decoder + encoder skips -> predicted epsilon

inference: seeded Gaussian clip -> guided DDIM iterations -> RGB video -> Y4M
```

A 3D convolution uses adjacent time slices, and brand/text attention queries cover all spatiotemporal bottleneck positions. The U-Net never runs an independent image generator per frame. Downsampling is spatial only (factor four); temporal resolution is preserved. No latent codec, retrieval system, stock footage or external API is involved. Prompt and style streams share a learned byte embedding vocabulary (PAD=0, BOS=1, EOS=2, bytes=3–258), with distinct learned type/position parameters. The ordered palette is a 20-value vector: 5×(R,G,B,present). Brand ID is not a model feature.

## Diffusion objective

Let x0 be the normalized real clip, epsilon be independent Gaussian noise, t be a uniformly sampled discrete timestep, and alpha_bar[t] be the cosine-schedule cumulative signal retention. The training input is:

```text
x_t = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * epsilon
loss = mean((epsilon - model(x_t, t, prompt, brand))^2)
```

AdamW updates the denoiser and all conditioning weights; gradients are clipped to global norm 1. The code uses random clip sampling with replacement, step-local RNG, configurable joint condition dropout, float32 and no hidden downloads. Dropping both condition streams and the palette replaces them with a learned null token. This teaches conditional and unconditional denoising in one model.

At inference, compute conditioned and null predictions, then:

```text
eps_guided = eps_null + guidance_scale * (eps_cond - eps_null)
x0_pred = clip((x_t - sqrt(1-a_t)*eps_guided)/sqrt(a_t), -1, 1)
eps_consistent = (x_t - sqrt(a_t)*x0_pred) / sqrt(1-a_t)
x_prev = sqrt(a_prev)*x0_pred + sqrt(1-a_prev)*eps_consistent
```

A deterministic DDIM trajectory uses decreasing sampled timesteps, and the last iteration emits the clipped clean estimate. Guidance 1 uses the conditional branch only; 0 is unconditional. Guidance jointly controls text/brand rather than independently controlling each. With the same seed/checkpoint/runtime/device, repeatability is intended but not guaranteed across hardware, versions or CUDA nondeterministic kernels.

## Engineering choices and limitations

- Fixed clip shape from checkpoint config. No multi-shot generation, learned audio, speech, motion extrapolation, temporal latent compression, upscaler, logo overlay, exact type rendering, text-aware pretrained encoder, full temporal self-attention, multi-GPU support, AMP, EMA or production scheduler.
- Baseline: approximate 3,072 bottleneck locations per clip (8×16×24), 325 context tokens (192+2 prompt, 128+2 style, one palette). Cross-attention cost grows with video size and text length; full 3D convolution also grows with spatial/temporal volume.
- Group normalization and 3D convolution give a simple modest starting point, not an assurance of temporal coherence, semantics or realistic imagery.
- Pixel diffusion is costly for HD videos; directly increasing width, height and frames is not a viable long-term production strategy. Use a learned video autoencoder followed by latent diffusion after baseline validation.
- No architecture performance numbers have been measured; no model runtime was available during delivery.
