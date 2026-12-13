# Crate architecture diagrams

These diagrams cover workspace crates and the GPU execution path:

- `rivet-core.lini` — tensor storage, layouts, dtypes, and operations.
- `rivet-data.lini` — datasets, storage, sampling, and runtime primitives.
- `rivet-vision.lini` — image datasets, transforms, batching, and loaders.
- `rivet-python.lini` — PyO3 bindings and Python interoperability.

- `rivet-gpu.lini` — CUDA context, streams, module loading, and kernel launch grids.

Regenerate the SVG outputs in `docs/static/arch` with:

```bash
./docs/arch-lini/generate.sh
```
