# Licensed data and manifest v1

No footage, weights, external dataset or scraped data is supplied. All future data collection requires explicit authorization and a documented, reviewed basis for both commercial use and ML training. A content license alone may not authorize model training. Record the actual permission evidence, not guesses or automatically assigned flags. For footage with human subjects, verify consent/releases, privacy, rights in music, location, props, logos, likenesses and contract restrictions; exclude or separately review sensitive content and minors. The implemented validator requires attestations, **not** proof of legal rights. Maintain the evidence register outside the model and set flags only after review.

## Folder contract

```text
data-root/
  clips/
    clip-001/
      000000.ppm
      000001.ppm
      ...
      000007.ppm
```

Every clip is a contiguous single shot, exactly the configured number of RGB frames, ordered by time, fixed FPS and geometry. Each file uses the byte format: ASCII header `P6\nWIDTH HEIGHT\n255\n` followed by exactly width × height × 3 bytes of interleaved uint8 RGB, row-major top-to-bottom. No comments, alternate header whitespace, sidecars, extra files or trailing bytes. Convert and crop/resample source video offline before creating the manifest; choose one constant geometry/FPS for the run. Never use variable FPS timestamps as if frames were uniformly sampled. Retain original assets and preprocessing provenance in an immutable reviewed snapshot.

Optional example for a locally available FFmpeg and a reviewed input clip:

```sh
mkdir -p data-root/clips/clip-001
ffmpeg -i /local/licensed/input.mov -an -vf "fps=8,scale=96:64:force_original_aspect_ratio=increase,crop=96:64" \
  -frames:v 8 -start_number 0 -pix_fmt rgb24 data-root/clips/clip-001/%06d.ppm
```

Use the validator to catch noncanonical output or clips shorter than 8 frames. This example command was not executed; no FFmpeg executable was available. For more complex shots, choose trim/crop explicitly to preserve the product and avoid unrelated scene changes.

## JSONL fields

One object per line, UTF-8. Blank lines ignored. See `schemas/dataset-record.schema.json` and the brand schema.

| Field | Contract |
|---|---|
| schema_version | integer 1 |
| clip_id | unique portable identifier |
| source_group | group all variants, exports, overlapping cuts and augmentations of a source shoot/asset; must stay within one split |
| split | train, val or test |
| frames_dir | portable relative path under explicit root, containing exactly the expected files |
| frame_count / width / height / fps | exact config integers |
| prompt | descriptive action, subject, framing, camera motion and lighting; obey UTF-8 byte budget |
| brand.brand_id | tracking identifier |
| brand.style | concise actionable visual direction within byte budget |
| brand.palette | 1–5 distinct ordered #RRGGBB values, primary first |
| rights.source | provenance identifier or human-readable source |
| rights.license | reviewed license/agreement name |
| rights.evidence_ref | internal reference to permission evidence |
| rights.training_allowed | true only after authorization reviewed |
| rights.commercial_use_allowed | true only after authorization reviewed |
| rights.consent_reviewed | true only after applicable consent/release/privacy review |

Avoid claim-heavy brand adjectives without visual grounding; write what is visible: lighting, camera motion, subject, materials, framing, composition. Palette colors must match the rights-cleared footage's visual treatment. Keep brand/caption alignment strong, but avoid inadvertently placing sensitive metadata in captions.

Validator rejects malformed/duplicate-key JSON, unknown/missing fields, invalid IDs, geometry, UTF-8 limits, unsafe paths or escaping symlinks, mismatched file sets, malformed PPM, duplicate clip IDs/directories, unreviewed rights and source_group leakage. It cannot identify near-duplicate footage from differently named groups, verify licenses, spot-prompt errors or audit people/brand safety; perform additional human review and content-based deduplication. Hardlinks/copies can evade directory-level checks. Run all preprocessing in a trusted local environment; do not mutate files while training.

Set aside brand-held-out and product-held-out tests in addition to source-group splits. The current validator cannot enforce brand-held-out split policy; use an external split design and audit. Do not tune on the final test split.
