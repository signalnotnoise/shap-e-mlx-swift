# Memory and performance

## Cache limit

`ShapECLI` sets MLX `Memory.cacheLimit` in three places:

| Mode | Bytes | Source |
| --- | --- | --- |
| `--parity` | `512 * 1024 * 1024` | `Sources/ShapECLI/main.swift:266` |
| `--ab-mesh` | `768 * 1024 * 1024` | `Sources/ShapECLI/main.swift:441` |
| `--image-parity` | `768 * 1024 * 1024` | `Sources/ShapECLI/ImageParity.swift:98` |

`ShapERuntime` does not set `cacheLimit`. Callers that are not `ShapECLI` keep MLX's own default. This repository does not document that default.

## Batching

`generate` defaults `queryBatchSize` to 65536 and `gridSize` to 128 (`ShapERuntime.swift#ShapERuntime.generate`). `STFMeshRenderer.extractMeshes` uses the same query-batch default (`STFMeshRenderer.swift#STFMeshRenderer.extractMeshes`) and rejects a grid smaller than 2.

The single-prompt `generate` always uses CPU marching cubes (`ShapERuntime.swift:246`). Metal is available on the batch overload (`ShapERuntime.swift#ShapERuntime.generate`) and on `ShapECLI --ab-mesh`.

Partial previews inside the batch sampler also force CPU marching cubes. The comment is `ShapERuntime.swift:326`.

## Preview and final colors

For both text and image generation, `STFMeshRenderer.swift#STFMeshRenderer.extractMeshes` evaluates each color chunk, including the last short chunk, and stores the assembled RGBA bytes in the mesh. The runtime forwards previews and returns final meshes without reading those bytes back into a temporary Swift array. Calling `ShapERuntime.swift#ShapEMeshResult.colorsArray` copies four floats per colored vertex on demand.

## M3 Max red chair

These numbers are copied from `README.md:114-135`. They are one local measurement, not a CI assertion.

- Machine: Apple M3 Max, 14 CPU cores (10 performance, 4 efficiency), 30 GPU cores, 36 GB unified memory. macOS 27.3 (26C5047e), Xcode 27.0 (27A5252f), Swift 6.4.
- Command: Release `ShapECLI --ab-mesh` with `--seed 7 --steps 64 --grid 64`, prompt `a red chair`, guidance left at the CLI default 15. Bundle path in the README is `~/.cache/shap-e-mlx`. mlx-swift 0.31.3.
- `/usr/bin/time -l`: 39.42 s real, 1.29 s user, 2.19 s sys. Peak memory footprint 5,489,169,280 bytes. Maximum resident set size 5,856,296,960 bytes.
- CPU and Metal meshes matched: 9,882 vertices, 19,684 faces, closed, 0 boundary edges.
- Metal marching cubes 0.052 s. CPU marching cubes 0.816 s.
- The README's shaded preview is `docs/red-chair.png`, 768 by 768, neutral gray, -90 degrees about X because the mesh is Z-up. `powermetrics` was not run. The README says it needs root, so there is no GPU-utilization percentage.

`README.md:118` also records `xcodebuild test -scheme ShapERuntime-Package` on that machine: 40 tests, 0 failures, three CLIP tokenizer tests skipped until the vocabulary file was supplied, then those three passed.

Nothing in `Sources/` hardcodes 9,882 vertices or 39.42 seconds.

The synchronous foreground guard in `STFMeshRenderer.swift#throwIfMetalNotPermitted` checks cancellation on the calling thread. On iOS and visionOS it reads UIKit application state on the main actor: `MainActor.assumeIsolated` when already on the main thread, or `DispatchQueue.main.sync` otherwise. Mesh extraction remains nonisolated.

## Weight ownership and remaining copies

Text300M and Image300M retain MLX weights and scalar configuration, while their source artifacts are local to loading (`Text300MTransformer.swift#Text300MTransformer`, `Image300MTransformer.swift#Image300MTransformer`, `ShapERuntime.swift#ShapERuntime`). Source bytes can be released once no other references retain those artifacts. Loading still temporarily holds both source bytes and converted weights.

The CLIP text embedder and decoder projector retain only inference metadata and MLX weights (`ClipTextEmbedder.swift#ClipTextEmbedder`, `DecoderParamsProjector.swift#DecoderParamsProjector`). `ShapERuntime` also releases its decoder artifact after initialization. The CLIP image embedder still retains its artifact alongside MLX weights (`ClipImageEmbedder.swift#ClipImageEmbedder`). Direct byte conversion removes intermediate Swift arrays but does not eliminate that remaining source-byte retention. Retaining mapped bytes does not imply every page stays physically resident.

Mesh extraction still converts MLX values through Swift arrays into `RuntimeTensor` bytes (`STFMeshRenderer.swift#STFMeshRenderer.extractMeshes`). The new `MLXRuntimeTensor` loader does not change that path. No weight-memory reduction was measured. Real-weight image component and sampling comparisons are recorded in [the Gundam validation report](../validation/2026-12-13-gundam-image-parity.md).

On iOS, each image request evaluates the CLIP grid into independent CPU bytes, releases the vision encoder and clears unused MLX buffers before loading Image300M. Only the current request holds image diffusion weights. Other platforms cache both image models.

## Final text geometry preparation

In v0.2.1, final text generation wraps the renderer's materialized mesh bytes without calling `mlxVertices()` or `mlxFaces()` solely to discard the resulting arrays. These accessors construct new MLX arrays; they do not cache arrays in the returned mesh. The `resolving` progress phase remains for client compatibility. Image generation and partial previews retain their existing geometry evaluation.

## Variation memory

Each generation call encodes its text or input images once. The sampler receives repeated embedding bytes and independent noise per seed. No prompt cache survives the request.

With `meshExtraction: .slabStreaming(depth: 8)`, batches larger than one evaluate X slabs across every variation in one native MLX batch, for both final meshes and previews. The default `.fullVolume` retains one full field at a time per variation. Slab depth must be positive; depths larger than the padded cell count are bounded to that count. Both strategies support either marching-cubes backend. Query coordinates are still generated from absolute indices in chunks, and the SDF query-point budget is divided across variations (`max(1, queryBatchSize / batchSize)` positions per row). This avoids multiplying the previous per-query MLP activation footprint by the variation count. If the batch itself exceeds the point budget, one point per row is the minimum. Color queries keep the original per-row limit. The dense single-item extraction path is unchanged. Only explicit calls to the dense coordinate API populate its cache; the full-field API still returns all requested rows.

Each query copies contiguous Z spans to the same padded offset in each variation. Once the shared plane has been saved, a slab with no positive sample skips marching cubes. Metal receives the host field directly, with bounding-box values read once per extraction. It emits vertex triples and global edge IDs into shared buffers. A single edge map per variation handles both local and cross-slab welding. Slab faces stay in host memory through result packaging.

Each slab owns disjoint padded-grid cells and shares its final sample plane with the next slab. Only the six exterior faces are padded with -1. Both marching-cubes backends interpolate using the full lattice, then stitch by global grid-edge IDs. Final vertices are sorted by global edge ID (the dense CPU ordering); Metal triangle order remains unspecified. No coordinate rounding or tolerance-based welding is used. SDF storage is bounded by batch × (slab depth + 1) × (grid + 2)², plus one shared plane per variation, one query output, and backend temporaries. Output geometry and its edge map still grow with total mesh size.

All SDF samples are evaluated once. Volume progress counts slab query chunks; the terminal meshing notification follows all slabs, and color progress retains its final-row behavior. Cancellation/foreground checks run before slab queries and each row’s extraction; Both full-volume and slab Metal paths check again before the count and extraction submissions. A check cannot stop an already committed command buffer. The CPU reads shared vertex and edge buffers only after extraction completes successfully and holds both buffers through welding. Colors are evaluated per row after stitching, preserving mesh order and the existing channel layout.

`testVariationsMatchIndependentSeeds` runs with `SHAP_E_SLAB_TEST_BUNDLE` and `SHAP_E_BPE` pointing to full weights and vocabulary. It checks text and image batch order, face indices, positions and RGBA against single-seed CPU marching cubes.

The implementation and grid-257 batch-2/batch-4 comparisons are recorded in [the slab validation report](../validation/2026-12-15-batched-slabs.md).

### Choosing an extraction strategy in v0.4.0

All text and image `generate` overloads and `STFMeshRenderer.extractMeshes` accept `meshExtraction: MeshExtractionStrategy = .fullVolume` (`STFMeshRenderer.swift#MeshExtractionStrategy`). Existing callers retain full-volume behavior. To opt in:

```swift
let meshes = try await runtime.generate(
    prompt: "a red chair",
    batchSize: 4,
    meshExtraction: .slabStreaming(depth: 8)
)
```

Use `.fullVolume` explicitly for the baseline or `.slabStreaming()` for the default depth of eight cells. The strategy does not change denoising, projection, seeds, backend selection, or the per-row color pass. Single-item extraction stays full-volume under either strategy. Invalid depths throw `STFRendererError.invalidSlabDepth` even for single-item requests; generation validates before embedding or sampling.

Slab finalization releases each row’s CPU accumulator and edge map immediately after constructing its MLX geometry. The renderer consumes completed geometry in variation order using a reversed array and `popLast()`, so already-packaged rows no longer remain retained in the batch source array. The current row still requires temporary overlap during conversion to result bytes; unprocessed rows and returned results remain live.
