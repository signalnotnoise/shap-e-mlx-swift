# Batched slab streaming validation — 2026-12-15

## Scope

Implementation is isolated on `feature/batched-slab-streaming`, based on local `832a7fb`. No primary-checkout changes, package version bump, push, or release are part of this work.

Batches larger than one evaluate disjoint spatial slabs with all variations in the MLX batch dimension. A slab owns eight X cells in the padded lattice, shares one sample plane with its successor, and pads only the exterior. Query coordinates remain chunked; the query budget is divided across variations to avoid multiplying MLP activation memory. One-item extraction retains the dense path. Meshes are stitched by global grid-edge identity, not position rounding. CPU and Metal interpolate against full-grid coordinates. Colors are evaluated after stitching in original row order.

The full-field diagnostic API still returns a dense field. Final mesh storage, sorting, and the edge-to-vertex dictionary scale with output size; only SDF and marching-cubes intermediates are bounded by slab depth. At grid 257 and depth 8, each padded slab has at most 9 × 259 × 259 samples per variation, plus a shared boundary plane. The last slab owns two cells (258 total padded X cells), so this measurement exercises an uneven final slab.

## Method

- Apple M3 Max, 36 GB unified memory; local Xcode 27 / Swift 6.4, MLX Swift 0.33.1.
- Release Xcode test builds with `ENABLE_TESTABILITY=YES`, sequential test execution, fresh process per benchmark case.
- Full local runtime bundle; prompt "a red chair", guidance 15, eight diffusion steps, independent seeds 734469 onward. Batch 2 uses seeds 734469 and 734470; batch 4 also uses 734471 and 734472.
- Grid 257, 16,384 total SDF query-point budget. Slabs use 8,192 points per variation for batch 2 or 4,096 for batch 4; colors retain the 16,384-point per-row limit.
- The `dense` control uses the prior per-row extraction path in the same binary, via the internal `slabDepth: nil` test override. CPU/MLX means the existing MLX marching-cubes implementation, not a promise that all its operations execute on the CPU. Metal means the custom two-pass shader implementation.
- MLX cache limit is 256 MiB in every benchmark. Timing covers extraction and colors, excluding sampling and projection. MLX peak allocation is reset immediately before extraction. RSS is sampled every 10 ms during extraction; it does not include every GPU allocation and is not total unified-memory footprint. Do not add the two memory metrics together.
- One measurement per final configuration; no statistical speedup claim. An initial per-variation query-budget trial was superseded by the shared-budget implementation and is excluded from final results.
- Benchmark JSON and mesh dumps live under `/tmp/shap-e-slab-benchmarks`, outside the repository. The opt-in test documents the environment variables needed to reproduce them in the testing wiki.

## Results

Values are decimal GB, not GiB. Each cell is one run.

| Batch | MC backend | Dense seconds | Slab seconds | Dense MLX peak GB | Slab MLX peak GB | Dense sampled RSS GB | Slab sampled RSS GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | CPU/MLX | 13.86 | 14.15 | 6.960 | 0.274 | 1.649 | 1.952 |
| 2 | Metal | 13.11 | 13.28 | 0.315 | 0.274 | 1.961 | 1.954 |
| 4 | CPU/MLX | 27.51 | 30.81 | 6.962 | 0.283 | 1.951 | 1.981 |
| 4 | Metal | 28.36 | 27.61 | 0.317 | 0.283 | 1.984 | 2.005 |

CPU/MLX peak allocation falls about 96%; Metal peak falls 11–13%. CPU/MLX time changes by +2% for batch 2 and +12% for batch 4; Metal changes by +1% and -3%. These single runs do not establish a general speedup. Sampled RSS does not consistently improve; the slab implementation adds output-sized Swift vertex, face, edge-map, and sorting storage. MLX peak allocation is not total process or unified-memory usage.

## Equivalence and checks

All 12 final slab row comparisons (batch 2 and 4, both backends) match the dense CPU reference after canonicalizing triangle order and cyclic rotation while preserving winding. Vertex mappings are bijective. CPU/MLX slab vertices and RGBA values match exactly in these runs. Metal slab maximum position distance is 2.15e-7 world units, and maximum RGBA component error is 1.40e-5. Every compared mesh has zero boundary edges and zero non-manifold edges. Dense Metal controls also agree within those bounds.

Analytic tests cover depths 1, 4, 8, and 32, shared-plane sample coverage, sphere and exterior-crossing plane surfaces, empty/full fields, short final slabs, and monotonic phase ordering. Interruption tests stop query evaluation and stop Metal between its count and extraction submissions. No UIKit background transition was driven on a device.

Final Release suite: 58 tests executed, 57 passed, zero failures, and one intentional skip (`testExtractionBenchmark`, exercised separately in all eight final benchmark configurations). Real tokenizer, preview/color, independent text/image seed, and slab parity tests were enabled. All 10 Python tests passed. The macOS CLI and generic iOS runtime builds passed. iOS was a compile check with signing disabled, not a device or background-transition test. visionOS was not rebuilt for this feature. Documentation verification covers 241 nodes, and `git diff --check` passes.

## Limitations

- These are finite synthetic cases and one real-weight prompt with four seeds, not a proof of parity for every field, seed, or grid size. Floating-point batching may affect near-zero field crossings on other inputs.
- The performance matrix is local, single-run evidence, not a general speed guarantee. Slabs add per-slab meshing and host-side stitching overhead.
- The raw mesh, edge dictionary, sorting, and color buffers remain output-sized. Dense diagnostic APIs and the explicit dense coordinate cache are unchanged.
- RSS is sampled and excludes some GPU accounting; neither metric alone establishes total unified-memory savings.
- Public signatures, single-item extraction selection, independent seed ordering, color channel representation, and the grid cap are unchanged. No UI changes, push, release, or primary-checkout edits were made.



## Public strategy selection

The follow-up API exposes `MeshExtractionStrategy.fullVolume` (default) and `.slabStreaming(depth: 8)` on all generation overloads and `extractMeshes`. The benchmarks above explicitly select their strategy; they do not imply slab streaming is the default. Single-item extraction remains full-volume.

Public API follow-up validation: the full Release suite executed 59 tests with one intentional benchmark skip. Its only failure was the newly added single-item Metal comparison assuming CPU vertex order. After making that comparison bijective and order-independent for geometry, oriented faces, and RGBA, all five enabled slab tests passed in a focused rerun (one benchmark skipped). Combined coverage: 58 passing tests, one intentional skip. Ten Python tests and the documentation verifier also passed. The API change was built on macOS; the earlier iOS compile result above predates this API follow-up.

## Lifetime and generation coverage follow-up

Finalization now resets each consumed CPU accumulator, and renderer packaging pops each completed MLX geometry slot in variation order. This removes references to already-consumed source geometry; the current conversion still overlaps source and destination storage. Peak memory has not been remeasured for this follow-up.

The focused Release slab suite passed its five previously enabled tests (including real-weight batches 1/2/4); the benchmark remained intentionally skipped. The new end-to-end test initially assumed every preview had colors, then was corrected to validate absent colors for empty previews. Its rerun passed for text, MLX-image and CGImage inputs with both strategies, final progress totals, preview/final geometry and color equivalence, and retained preview access. All six enabled slab tests therefore passed across those runs. Ten Python tests, documentation verification (242 nodes), and whitespace checks passed.

## Direct Metal buffer and slab copy follow-up, 2026-12-16

Repeated all eight configurations after the lifetime fixes, contiguous Z-span copies, nonpositive-slab skip, single-pass global vertex welding and host-side slab face packaging. The same Release build ran in fresh test processes with the method above. The new output directory is `/tmp/shape-opt-grid257`. Each value represents one run, in seconds or decimal GB.

| Batch | MC backend | Dense seconds | Slab seconds | Dense MLX peak GB | Slab MLX peak GB | Dense sampled RSS GB | Slab sampled RSS GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | CPU/MLX | 13.41 | 13.84 | 6.960 | 0.259 | 2.002 | 1.866 |
| 2 | Metal | 13.16 | 13.07 | 0.315 | 0.259 | 2.001 | 1.986 |
| 4 | CPU/MLX | 27.31 | 27.52 | 6.962 | 0.263 | 2.052 | 2.005 |
| 4 | Metal | 26.02 | 26.02 | 0.317 | 0.263 | 1.333 | 1.886 |

Peak MLX allocation fell about 96% for CPU/MLX and 17–18% for Metal relative to the current dense controls. Batch-four Metal RSS increased by about 0.55 GB. These single measurements do not establish an overall RSS reduction or a general speedup.

All 24 row records including controls matched the dense CPU/MLX reference under a bijective vertex mapping with identical oriented triangles. Maximum vertex distance was 2.15e-7 and maximum absolute channel difference was 1.40e-5. No boundary or nonmanifold edges were found.

The full macOS Release suite passed 61 tests with the separate benchmark skipped. All eight benchmark invocations passed. Generic iOS compilation, ten Python tests and documentation checks passed. Metal was available and exercised locally. The no-device skip path was inspected but was not run on a machine without Metal.

## PR 7 foreground and cancellation follow-up

Both Metal extraction strategies now check foreground state and Swift task cancellation before submitting each pass. The macOS Debug suite ran 63 tests with 55 passes and eight optional skips. The new tests cancel a task from the final volume callback and separately inject a foreground error before each Metal command submission. Neither interrupted submission appended geometry. Shared output reads remain scoped to completed buffers.

Generic iOS and visionOS device builds passed. Xcode could not connect to the simulator service hub on either platform, so the simulator attempts were stopped before tests ran. Xcode rejected the package's tool-hosted test target on a physical iPhone because it requires a host app. No physical visionOS destination was available. Real app background and resume transitions remain unverified. A foreground check cannot prevent a state change after a GPU command has been submitted.
