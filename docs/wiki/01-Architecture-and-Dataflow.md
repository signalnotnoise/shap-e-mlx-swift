# Architecture and dataflow

Library product `ShapERuntime` (`Package.swift:12-15`). The end-to-end type is `ShapERuntime` (`ShapERuntime.swift#ShapERuntime`).

## Text path

1. `init(modelBundleURL:bpeVocabularyURL:)` loads the manifest, CLIP tokenizer, CLIP text embedder, Text300M, the Karras denoiser, the decoder projector, and the STF renderer (`ShapERuntime.swift#ShapERuntime.init`). Image families are not loaded here (`ShapERuntime.swift:156`).
2. `ClipSimpleTokenizer` reads `bpe_simple_vocab_16e6.txt.gz` (`ClipSimpleTokenizer.swift:29`). `encode` is `ClipSimpleTokenizer.swift:76`. `tokenize` is `ClipSimpleTokenizer.swift:99`.
3. `ClipTextEmbedder.embedText` tokenizes, runs the causal text transformer, pools at the end-of-text index, projects, and L2-normalizes (`ClipTextEmbedder.swift#ClipTextEmbedder.embedText` and `ClipTextEmbedder.swift:244-256`). For variations, encode the prompt once and repeat the output along the batch axis. Guided text sampling also encodes the empty prompt once unless the input is already empty.
4. `Text300MTransformer.predict` checks latent `[B, inputChannels, T]`, timesteps `[B]`, and CLIP `[B, clipFeatureDim]`, and returns `[B, outputChannels, T]` (`Text300MTransformer.swift#Text300MTransformer.predict`). The convenience initializer defaults `nHeads` to 16 and infers width, layers, and channel counts from tensors (`Text300MTransformer.swift#Text300MTransformer.init`).
5. `KarrasSampler` (`KarrasSampler.swift:316`) drives `GaussianToKarrasDenoiser` (`KarrasSampler.swift:72`). `ShapERuntime` builds the latent shape as `(batchSize, transformer.dLatent)` (`ShapERuntime.swift#ShapERuntime.generate`). `ImageParity.swift:200-201` describes stored latents as token-major `[B, tokens*channels]` versus component input `[B, channels, tokens]`.
6. `DecoderParamsProjector.project` accepts `[B, D]` (`DecoderParamsProjector.swift:179-190`) and emits one tensor per decoder parameter.
7. `STFMeshRenderer.extractMeshes` defaults to full-volume extraction per variation. Opting into `meshExtraction: .slabStreaming()` evaluates spatial slabs across batches larger than one, stitches each mesh by global grid-edge identity, and colors each completed row (`STFMeshRenderer.swift#STFMeshRenderer.extractMeshes`). `nerstfForward` is `STFMeshRenderer.swift#STFMeshRenderer.nerstfForward`.

`generate(prompt:)` returns one mesh and passes `useMetalMarchingCubes: false` (`ShapERuntime.swift#ShapERuntime.generate`). The `batchSize` overload can set the Metal flag (`ShapERuntime.swift#ShapERuntime.generate`).

## Image path

`generate(image: CGImage)` calls `ImageProcessor.processCLIPImage` (`ShapERuntime.swift:434`). That function returns float32 `[1, 224, 224, 3]` (`ImageProcessor.swift:21-26`). `generate(image: MLXArray)` documents the same layout (`ShapERuntime.swift:458-459`).

`ensureImagePipeline` stages `ClipImageEmbedder` before `Image300MTransformer` per request on iOS and caches both on first use elsewhere (`ShapERuntime.swift#ShapERuntime.ensureImagePipeline`). Image variations repeat the encoded grid in input order. The stub fixture has no `clip_vision` or `image300m` (`Tests/ShapERuntimeTests/Fixtures/README.md:20-22`).

## Marching cubes and export

CPU: `MarchingCubes.extract` (`MarchingCubes.swift#MarchingCubes.extract`). The comment at `MarchingCubes.swift#MarchingCubes.extract` states SDF `[X, Y, Z]`, bbox min `[3]`, bbox size `[3]`, verts `[V, 3]`, faces `[F, 3]`.

The 256-case table is `MC_TABLE` (`MCTable.swift#MC_TABLE`). `LookupTable` maps each consecutive corner pair to one edge ID in either orientation, then stores three IDs per triangle and a validity mask (`MarchingCubes.swift#LookupTable`).

Metal: `MetalMarchingCubes` loads `countTriangles` and `extractMesh` from `Bundle.module` (`MetalMarchingCubes.swift:48-53`) and uploads `LookupTable.shared` (`MetalMarchingCubes.swift:60-61`). The second pass writes consecutive vertex triples and full-grid edge IDs. The host consumes the shared buffers directly and welds each vertex into the destination mesh. Kernels read `numTrisTable` (`Sources/ShapERuntime/MarchingCubes.metal:67-68`).

`MeshExport.writeOBJ` writes `v x y z` or `v x y z r g b`, and 1-based `f` records (`MeshExport.swift#MeshExport.writeOBJ`). `MeshTopology` reports boundary and non-manifold edges (`MeshTopology.swift:22-112`). The CLI A/B path calls both backends from `runMeshAB` (`main.swift#runMeshAB`).

This package does not call TripoSR. There is no second mesh stack in `Sources/`.

## Tensor ownership

Text and image transformers copy `nCtx` and `dLatent` into their configurations and retain converted MLX weights, rather than the source artifacts (`Text300MTransformer.swift#Text300MTransformer`, `Image300MTransformer.swift#Image300MTransformer`). `ShapERuntime` uses local text/image artifacts during initialization and reads latent dimensions from the corresponding transformer during generation (`ShapERuntime.swift#ShapERuntime`). The artifact types remain loading containers.

`MLXRuntimeTensor` is a separate MLX-backed representation with computed shape, dtype, and element count (`MLXRuntimeTensor.swift#MLXRuntimeTensor`). The existing generation pipeline still returns byte-backed `RuntimeTensor` values in `MeshResult`; the new representation has not replaced mesh storage (`RuntimeCoreTypes.swift#MeshResult`).

The CLIP text embedder exposes read-only `contextLength` instead of retaining its artifact. The decoder projector copies `latentCtx`, `lnEps`, and latent-warp settings, and the runtime uses a local decoder artifact (`ClipTextEmbedder.swift#ClipTextEmbedder`, `DecoderParamsProjector.swift#DecoderParamsProjector`, `ShapERuntime.swift#ShapERuntime`).
