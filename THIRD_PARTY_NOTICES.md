# Third-party code, dependencies and assets

## Scope of the MIT license

The MIT license in [LICENSE](LICENSE) is retained for this standalone
project's source and accompanying documentation. This repository includes
no vendored third-party implementations, compiled dependencies, pretrained
model weights, footage, audio, external datasets, graphics, or generated
video files. Examples use fictional labels and placeholder rights records;
the synthetic fixture generator is original project code.

The code implements established research methods, including U-Net
architectures, denoising diffusion, cosine noise schedules, DDIM sampling
and classifier-free guidance. These are methodological acknowledgments,
not claims of ownership or permission to reproduce third-party source.

## External components (not distributed here)

| Component | Purpose | Distribution status |
|---|---|---|
| Python 3.10+ / standard library | Runtime, CLI, tests, local file operations | Not bundled |
| PyTorch (`torch>=2.5,<3`) | Optional for contract checks; required for neural model execution | Dependency only, not bundled |
| setuptools (`>=68`) | Build backend for packaging | Build dependency only, not bundled |
| FFmpeg / optional libx264 encoder | Example offline preprocessing or transcoding | Optional external tools, not called by the model or bundled |
| JSON Schema 2020-12 | Documented schema dialect referenced by public specification URL | Local schema documents only; no validator distributed |

Each external component (including transitive dependencies and optional
encoder builds) is governed by its own applicable license and notices.
The MIT project license does not grant rights to them. Verify the actual
license and notice files accompanying the versions and artifacts you use
before redistributing binaries, wheels, containers or derivative bundles.
The exact transitive dependency set, version-specific license texts and
vulnerability status have not been verified in this source-only, offline
review; no dependencies were installed or fetched for the audit.

No rights to the IVRE name or other trademarks, future model weights,
training footage or generated outputs are granted by this software
license. Review dataset, commercial, consent and brand permissions
separately before collecting training material or using any outputs.
