# Plan from research baseline to professional marketing video

## What it takes to learn

The repository implements the small architecture and entry points, but contains no learned weights, real training run, download or quality benchmark. A trained-from-scratch text encoder requires substantial aligned captions and footage, including varied products, scenes and motion. A handful of clips or a two-step smoke run cannot establish realism. Brand identity/style control requires balanced and labeled variations; a model may ignore the palette or memorize correlated content.

### Compute and data planning (unbenchmarked, not commitments)

| Stage | Indicative starting point | Go/no-go evidence |
|---|---|---|
| Plumbing | Tiny config 2×8×8, 4 synthetic clips, 1–2 steps, CPU | All PyTorch tests execute, finite gradients, checkpoint/reload, seeded sampled video |
| Learning check | 8×64×96, dozens to hundreds of licensed short clips, hundreds–thousands of steps; one existing GPU | Loss trends, overfit tiny subset, conditional outputs beat null, no shape/memory failure |
| Research pilot | 1k–10k+ diverse rights-cleared clips, roughly 10k–100k optimizer steps as initial experimentation, batch 1–4 and validated splits | Generalization and conditioning hold on withheld sources; compare ablations |
| Quality scaling | Larger diverse licensed corpus (potentially hundreds of thousands to millions of clips, not a sufficient target by itself); latent video architecture, larger text representation and compute cluster | Measured quality, cost, throughput, rights and safety gates |

These are engineering planning ranges only, not verified budgets, guarantees or precise hardware requirements. For the baseline, start by profiling an existing CUDA GPU with roughly 12–24 GB VRAM, batch 1, float32; actual memory depends on kernels, shape and optimizer. CPU may be impractically slow for the default config. No cloud allocation, GPU benchmark, estimate of training time or spending was performed. Profile real hardware first, recording peak memory and median step seconds, then estimate GPU-hours as steps × measured seconds per step × GPU count / 3600. Account separately for validation, sample generation, preprocessing, checkpointing and reruns. The current implementation trains on one device only. A multi-GPU plan requires code changes, not an option switch.

## Experimental protocol

1. Validate every manifest and frames. Review licenses/consents, source grouping, near-duplicate removal, balanced product categories, brand styles, camera movements and lighting. Preserve versions and immutable splits; retain a truly unseen test set with external brand/product-held-out controls.
2. Run the tiny full-stack unittest suite with PyTorch; resolve failures before training on any real corpus.
3. Overfit a handful of authorized clips to test learnability and check prompt/brand/palette perturbations with fixed seeds. Test null vs conditional, shuffled captions, shuffled palettes. Confirm nontrivial temporal differences that are consistent with requested movement.
4. Train the pilot with periodic checkpoints. Record exact configuration, software/hardware versions, manifest hash, dataset version, seed, training/eval MSE, peak memory, actual times and failure counts. Restore checkpoints on held-out validation without tuning test set. Detect memorization with nearest-neighbor comparisons from a licensed corpus.
5. Evaluate the selected checkpoint with a pre-registered prompt suite and 4–8 seeds per prompt, stratified by scenes, brands, motions, lighting and products. Include prompt-only/brand-only ablations and guidance sweeps. Evaluate validation then freeze and evaluate the untouched test split.
6. Have trained human raters blindly compare checkpoint versions, annotate failure modes and approve only outputs with documented brand permissions and rights. Use reviewer agreement and uncertainty intervals; do not claim success from cherry-picked frames.
7. Consider quality scaling only after the baseline learns. Use a from-scratch video autoencoder on reviewed content for latent compression; measure reconstruction details and motion. Upgrade text representation, temporal attention, training strategy, EMA, AMP, distributed training and memory-efficient attention. Check any third-party code/data/model license before use; no Wan or Seedance. Expand aspect ratios, clip duration, controlled camera motion, product-reference conditioning and color fidelity. Add exact logo/typography only as deterministic, brand-approved postprocessing with explicit assets. Production delivery requires separate infrastructure, governance and content-safety review.

## Metrics

**Implemented:** held-out conditional epsilon MSE from fixed checkpoint and seeded random noise/timesteps, aggregated per clip over repeats with fixed evaluation batch size. Report batch size, seed, repeats, split, both checkpoint and manifest hashes. No generation-based quality score is implemented. Epsilon MSE is a training diagnostic; it is not a measure of advertising effectiveness, video appearance, prompt alignment or safety.

**To implement and validate with licensed/calibrated tools later:**

- Video distribution realism: a consistently configured FVD or other video-feature distance with sufficient sample size; report feature model, data and sampling protocol. No downloads or metric models are part of this release.
- Text-video semantic alignment using a reviewed frozen text/video feature evaluator and human judgments.
- Temporal consistency, flicker, motion naturalness, object identity persistence, camera trajectory and motion boundary artifacts; use motion-aware comparisons rather than adjacent-frame difference alone (static video can cheat).
- Brand adherence: color palette target vs output composition under lighting variation (e.g. Lab distances on intended regions); separate human style ratings from naive color match. Palette proximity can be achieved without realistic imagery.
- Exact product/packaging/claims, objects, logo and text fidelity, legal clearance, privacy, artifact review, and nearest-neighbor memorization audit.
- Latency, throughput, peak memory, storage and failure rates.

### Suggested blind human rubric (1–5)

| Dimension | 1 | 3 | 5 |
|---|---|---|---|
| Visual realism | broken/unrecognizable | plausible but artifacts | photographic, believable |
| Motion | static/warped | partly coherent | purposeful smooth motion |
| Prompt alignment | unrelated | key subject present | matches action, framing, light |
| Brand style | contradictory | some requested cues | coherent, controlled aesthetic |
| Product consistency | unstable | minor drift | identity stable across frames |
| Ad usability | unusable | needs substantial edits | professionally usable with clearance |

Example provisional acceptance criteria for a future evaluation, not current results: median >=4 on each dimension, >=90% of approved outputs without critical artifacts, zero known rights/claim/privacy violations in sampled reviewed outputs. Choose thresholds with IVRE's actual brand/legal stakeholders and enforce per category, with uncertainty and reviewer agreement. Product or logo errors, fabricated claims, unsafe content or missing clearance are vetoes even if mean metrics are high.

## Known limitations and safety

No prompt/content filter, asset-rights verifier, watermark detector, safety classifier, exact brand locking, audio, multi-shot continuity, text rendering, automated editing, latent VAE, high-resolution renderer or quality guarantee. No inference benchmark, pretraining, convergence, realism or real data evaluation performed. Data consent and commercial rights cannot be inferred from manifest fields. A research checkpoint must remain internal until validated.
