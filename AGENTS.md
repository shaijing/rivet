# Repository guidelines

- Implement features in the public Rust API and expose the same behavior
  through PyO3 in the same change. Python bindings delegate to Rust.
- Scope Cargo commands to the required packages and targets. Avoid full
  workspace builds. Prefer maturin for Python extensions.
- Use `crate::` for local imports and re-exports, `$crate::` in macros, and
  direct dependency names such as `rivet_pjrt::` across crates. Separate
  standard library, third-party, Rivet, and local imports with blank lines,
  in that order. Preserve public re-exports.

## Task guides

- [Development workflow](docs/workflow.md) covers build commands, Rust
  import examples, boundary checks, and local reference repositories.
- Follow [Tensor and vision performance checks](docs/perf/vision-regression.md)
  before merging tensor construction or vision transform changes. Run the
  worker sweep for scheduling, batching, or image conversion placement changes.
