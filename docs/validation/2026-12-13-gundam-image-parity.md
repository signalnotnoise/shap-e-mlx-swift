# Gundam image parity — 2026-12-13

## Scope and inputs

This is one local diagnostic run, not a benchmark or a claim about all image inputs. The supplied Gundam Barbatos product image is a square AVIF. Its SHA-256 is `52f0d17d1c68670fed3a6f7022d8dbda42b5da5179053596be16d1df57c4aa29`. The image and multi-megabyte tensor/mesh artifacts are not committed.

- Upstream OpenAI Shap-E: `50131012ee11c9d2617f3886c10f000d3c7a3b43`.
- Python reference: Torch 2.11.0 on CPU, NumPy 2.4.4, Pillow 12.2.0, float32 inference.
- Swift: pinned MLX Swift 0.31.3, macOS GPU execution.
- Bundle provenance records exporter commit `8ab95d13140fa617a50f4f7ccf7a56fec9768ef2` and the same upstream model checkpoint hashes.
- Sampling: 101 steps, guidance 2, sigma min 0.002, sigma max 160, Heun, no churn, clipped denoised predictions, grid 256 cubed.
- NumPy seed 656823 generates the shared NCT noise tensor. Both samplers receive the same transposed/flattened noise scaled by 160. This does not reproduce the application's MLX noise stream solely by matching the integer seed.

## Method

The existing external `dump_image_swift_parity.py` harness supplies raw RGB pixels, normalized CLIP input, CLIP grid, one latent/timestep pair, and the upstream image-transformer prediction. The Swift `--image-parity` command consumes these files. CLIP and transformer comparisons use shared normalized pixels, separately from the CoreGraphics-versus-PIL preprocessing comparison.

For the full Python reference, use upstream `GaussianToKarrasDenoiser` and `sample_heun` with `get_sigmas_karras(101, 0.002, 160)`. Supply the upstream CLIP grid in NCL layout, concatenate a zero unconditional grid, and guide clipped predictions as `uncond + 2 * (cond - uncond)`. Apply `diffusion.unscale_out_dict` to the final sample. Project it through upstream `decoder.bottleneck_to_params`, evaluate the STF field on upstream `volume_query_points` at 256 cubed, and extract the padded field with upstream `marching_cubes`.

The first Swift run uses its native preprocessing for sampling. The second adds `--image-parity-shared-grid`, feeding the exact upstream CLIP grid into sampling. Both runs use query batches of 8192; Python field evaluation uses 4096. Keep output directories separate so the two reports are not overwritten.

```bash
ShapECLI --image-parity --bundle "$BUNDLE" --parity-dir "$DUMPS" \
  --steps 101 --guidance 2 --grid 256 --query-batch 8192

ShapECLI --image-parity --image-parity-shared-grid \
  --bundle "$BUNDLE" --parity-dir "$SHARED_DUMPS" \
  --steps 101 --guidance 2 --grid 256 --query-batch 8192
```

## Component results

All four comparisons pass the existing external harness thresholds. Preprocessing is not byte-identical because CoreGraphics and PIL resize differently.

| Comparison | Correlation | Mean absolute error | Maximum absolute error |
| --- | ---: | ---: | ---: |
| CLIP input, native preprocessing | 0.99814 | 0.018279 | 1.0806 |
| CLIP grid, shared normalized input | approximately 1 | 0.000011570 | 0.0025511 |
| Image300M, upstream grid | approximately 1 | 0.00000086437 | 0.000020742 |
| Image300M, Swift grid from shared normalized input | approximately 1 | 0.0000017672 | 0.000034213 |

## Native end-to-end result

Final-latent correlation is 0.980143, with mean absolute error 0.079590. Field correlation is 0.887761, with mean absolute error 0.033672. Positive-field occupancy intersection-over-union is 0.663486. These differences include preprocessing and cannot by themselves identify a sampler bug.

Upstream extraction produces 185,346 vertices and 370,688 faces in seven connected components. Native Swift extraction produces 188,620 vertices and 377,228 faces in ten components. Its CPU and Metal counts agree, with no boundary edges, non-manifold edges, or invalid faces. Closed topology does not imply a single coherent object: disconnected pieces can each be closed.

## Shared-grid end-to-end result

With the same upstream CLIP grid and initial noise, downstream agreement is near numerical precision:

| Comparison | Correlation | Mean absolute error | Maximum absolute error |
| --- | ---: | ---: | ---: |
| Final latent | 0.999999999346 | 0.000010746 | 0.00118890 |
| STF field | 0.999999993220 | 0.000004135 | 0.00347722 |

Positive-field occupancy intersection-over-union is 0.999943214 (99.9943%). Shared-grid Swift meshes contain 185,354 vertices and 370,704 faces, versus upstream's 185,346 and 370,688. Small field differences near the zero isosurface can change triangle counts; this is not bit-exact mesh equality. CPU and Metal extraction agree on counts and report closed, manifold meshes without invalid faces.

## Interpretation and limits

The upstream Python and native Swift meshes both visibly lose head/torso detail and produce melted armor and disconnected pieces. This case supports a Shap-E reconstruction limitation rather than a major Swift sampling or decoder defect. Native CoreGraphics/PIL preprocessing differences do affect the final sample: sharing the upstream grid removes almost all downstream numerical disagreement. This does not establish parity for every image, seed, or platform, or reproduce the user's application noise stream.

The comparison renders are neutral geometry views without generated vertex colors. Connectivity and manifold checks alone cannot measure visual quality. No production preprocessing change was made as part of this experiment, and no weight-memory savings were measured.

## Associated validation

The macOS package suite passed 49 tests with the real BPE/bundle environment supplied, with no skipped tests. Nine Python fetch-weight/documentation-helper tests passed. macOS CLI and generic iOS runtime builds passed. Documentation anchors were verified separately. These results apply to the working-tree changes accompanying this report; the graph's historical `verified_commit` remains unchanged.
