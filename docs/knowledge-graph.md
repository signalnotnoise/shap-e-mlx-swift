# Knowledge graph

Verified source commit: `7ed124d1a9b408a84d3b96f0df66c53dd48b3de6` on `main`.

That SHA is the commit recorded when the graph was measured. `scripts/verify_docs.py` does not ask git whether this commit is an ancestor of `HEAD`. It checks the cited lines in the working tree.

[v0.4.0](https://github.com/signalnotnoise/shap-e-mlx-swift/releases/tag/v0.4.0) adds opt-in slab streaming for batches. See [artifact ownership migration](wiki/02-Weights-and-Bundle.md) for source-breaking changes.

Machine-readable index: [knowledge-graph.json](knowledge-graph.json).

## Dataflow

```mermaid
flowchart TD
  prompt[Text prompt] --> tok[ClipSimpleTokenizer]
  tok --> textEnc[ClipTextEmbedder]
  textEnc -->|repeat embedding| samp[KarrasSampler plus Text300MTransformer]
  samp --> latent["latent batch by dLatent"]
  latent --> proj[DecoderParamsProjector]
  proj -->|selected full-volume or slab strategy| stf[STFMeshRenderer]
  coords[XYZ coordinates per query chunk] --> stf
  stf --> cpu[MarchingCubes.extract]
  stf --> metal[MetalMarchingCubes]
  cpu --> mesh[MeshResult]
  metal --> mesh
  mesh --> obj[MeshExport.writeOBJ]
  image[CGImage] --> prep[ImageProcessor]
  prep --> vision[ClipImageEmbedder]
  vision -->|repeat grid| imageTx[Image300MTransformer]
  imageTx --> samp
```

`dLatent` and `nCtx` are bundle metadata (`RuntimeArtifactBundle.swift:157-158`), not literals in the sampler.

Preview and final meshes carry their RGBA bytes in the mesh result. Callers can request a Swift array with `ShapERuntime.swift#ShapEMeshResult.colorsArray`.

## Where to find things

| Task | Location |
| --- | --- |
| Tokenizer | `Sources/ShapERuntime/Models/embeddings/ClipSimpleTokenizer.swift:29`, `Sources/ShapERuntime/ClipBPELocation.swift#ClipBPELocation` |
| Text encoder | `Sources/ShapERuntime/Models/embeddings/ClipTextEmbedder.swift#ClipTextEmbedder.embedText` |
| Diffusion sampling | `Sources/ShapERuntime/KarrasSampler.swift:316`, `Sources/ShapERuntime/Text300MTransformer.swift#Text300MTransformer.predict` |
| Latent decoding | `Sources/ShapERuntime/DecoderParamsProjector.swift#DecoderParamsProjector.project`, `Sources/ShapERuntime/STFMeshRenderer.swift#STFMeshRenderer.nerstfForward` |
| Marching cubes, CPU and Metal share the same edge IDs | `Sources/ShapERuntime/MarchingCubes.swift#MarchingCubes.extract`, `Sources/ShapERuntime/MetalMarchingCubes.swift#MetalMarchingCubes.setup`, `Sources/ShapERuntime/MCTable.swift#MC_TABLE` |
| Mesh export | `Sources/ShapERuntime/MeshExport.swift#MeshExport.writeOBJ`, `Sources/ShapERuntime/MeshTopology.swift:22-112` |
| CLI and A/B mesh | `Sources/ShapECLI/main.swift#runMeshAB`, `Sources/ShapECLI/main.swift#resolveBPE` |
| MLX-backed tensor loading | `Sources/ShapERuntime/MLXRuntimeTensor.swift#MLXRuntimeTensor`, `Sources/ShapERuntime/RuntimeArtifactBundle.swift#RuntimeArtifactBundle.loadFamilyMLXTensors` |
| Weights fetch and verify | `scripts/fetch_weights.py:34-61`, `scripts/fetch_weights.py:180-218` |
| Tests | `Tests/ShapERuntimeTests/RuntimeBundleFixture.swift:3-25`, `Tests/ShapERuntimeTests/ShapEMeshResultArrayTests.swift#ShapEMeshResultArrayTests`, `run_tests.sh:17-20` |
| CI and manifest | `Package.swift:1-22`, `.github/workflows/ci.yml:42-54`, `Package.resolved:4-11` |

More detail: [wiki/01-Architecture-and-Dataflow.md](wiki/01-Architecture-and-Dataflow.md), [wiki/02-Weights-and-Bundle.md](wiki/02-Weights-and-Bundle.md), [wiki/03-Build-CI-and-Testing.md](wiki/03-Build-CI-and-Testing.md), [wiki/04-Memory-and-Performance.md](wiki/04-Memory-and-Performance.md).

The synchronous foreground guard in `STFMeshRenderer.swift#throwIfMetalNotPermitted` checks cancellation on the calling thread. On iOS and visionOS it reads UIKit application state on the main actor: `MainActor.assumeIsolated` when already on the main thread, or `DispatchQueue.main.sync` otherwise. Mesh extraction remains nonisolated.

Text/image transformers retain MLX weights and scalar metadata instead of source artifacts. The CLIP text embedder and decoder projector also release their artifacts; the CLIP image embedder still retains its artifact. `asMLXLazy` avoids the Swift scalar-array intermediate but still copies bytes into MLX storage. See [tensor loading](wiki/02-Weights-and-Bundle.md#runtime-tensor-loading) and [weight ownership](wiki/04-Memory-and-Performance.md#weight-ownership-and-remaining-copies).

On iOS, each image request evaluates the CLIP grid into independent CPU bytes, releases the vision encoder and clears unused MLX buffers before loading Image300M. Only the current request holds image diffusion weights. Other platforms cache both image models.

The image-parity CLI can isolate downstream sampling with `--image-parity-shared-grid` (`ImageParity.swift#ImageParityDump.run`). See [the real-image validation report](validation/2026-12-13-gundam-image-parity.md).

In v0.2.1, final text generation wraps the materialized mesh bytes without creating and discarding MLX vertex/face arrays. Image generation and partial previews retain their geometry evaluation.

v0.4.0 requires Swift tools 6.3 and MLX Swift `"0.33.1"..<"0.34.0"`, pinned to 0.33.1. CI verifies the compiler minimum and serializes MLX tests. Earlier benchmark and parity reports retain their original dependency versions.

Opt-in batched slab extraction uses `BatchedSlabMesher.swift#BatchedSlabMesher`, `SlabPlan`, and `SlabMeshAccumulator`. CPU edge IDs are translated to full-grid IDs and Metal emits full-grid IDs directly into the shared vertex stream. Both paths stitch by exact edge identity; one-item extraction retains the dense path.

See [batched slab validation](validation/2026-12-15-batched-slabs.md) for the real-weight comparison method and limitations.

`STFMeshRenderer.swift#MeshExtractionStrategy` selects `.fullVolume` (default) or `.slabStreaming(depth:)` through all public generation overloads and the renderer.

Slab accumulators release source storage during finalization; renderer geometry slots are consumed as results are packaged. End-to-end strategy tests cover text and both image overloads, including partial previews.

Independent-seed and slab generation tests share the full-bundle opt-in described in [Build, CI and testing](wiki/03-Build-CI-and-Testing.md). Tokenizer tests also support text-only installations.

Full-volume and slab Metal marching cubes both use the foreground guard before each command submission. Interrupted submissions leave shared output unread.
