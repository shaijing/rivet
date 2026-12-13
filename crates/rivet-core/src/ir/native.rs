//! Private ABI between Rivet's C emitter and its CPU runtime. Only compiler
//! output from the same validated program may enter this module. No public
//! path accepts a source string, library path or entry point from a caller.
use super::{TensorSpec, compiled::Donation};
use crate::{
    CpuStorage, DType, Error, Result, Storage, Tensor,
    autograd::no_grad,
    cpu_backend::buffer::{AlignedBufferBuilder, CPU_STORAGE_ALIGNMENT},
};
use libloading::Library;
use std::{ffi::c_void, fs, path::PathBuf, process::Command};
use tempfile::TempDir;

type Entry = unsafe extern "C" fn(*const *const c_void, *const *mut c_void, *mut u8);

#[derive(Debug)]
pub(super) struct Kernel {
    entry: Entry,
    // The function address is valid only while the loader owns this mapping.
    _library: Library,
    // Unix can unlink a loaded shared object immediately. Windows needs to
    // release the library first, hence the declaration order of these fields.
    #[cfg(windows)]
    _directory: TempDir,
}

fn compile(source: &str, shared: bool) -> Result<(TempDir, PathBuf)> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("rivet-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    let directory = builder.tempdir().map_err(|e| {
        Error::Compilation(format!("cannot create private compiler directory: {e}"))
    })?;
    let path = directory
        .path()
        .canonicalize()
        .map_err(|e| Error::Compilation(format!("cannot resolve compiler directory: {e}")))?;
    fs::write(path.join("kernel.c"), source)
        .map_err(|e| Error::Compilation(format!("cannot write generated C source: {e}")))?;
    let filename = if shared { "kernel.so" } else { "kernel.o" };
    let mut clang = Command::new("clang");
    clang
        .current_dir(&path)
        .env("TMPDIR", &path)
        .args([
            "-std=c11",
            "-O3",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-fPIC",
        ])
        .arg(if shared { "-shared" } else { "-c" })
        .args(["kernel.c", "-o", filename]);
    if shared {
        // Fail at link time rather than leaving a lazy unresolved symbol
        // that could terminate the host process on the first invocation.
        #[cfg(target_os = "linux")]
        clang.arg("-Wl,-z,defs,-z,now");
        clang.arg("-lm");
    }
    let output = clang
        .output()
        .map_err(|e| Error::Compilation(format!("cannot start clang: {e}")))?;
    if !output.status.success() {
        return Err(Error::Compilation(format!(
            "clang failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok((directory, path.join(filename)))
}

/// Export the same kernel as a relocatable object for the host target.
pub(super) fn compile_object(source: &str) -> Result<Vec<u8>> {
    let (directory, path) = compile(source, false)?;
    let object = fs::read(path)
        .map_err(|e| Error::Compilation(format!("cannot read compiled object: {e}")))?;
    directory
        .close()
        .map_err(|e| Error::Compilation(format!("cannot remove compiler files: {e}")))?;
    if object.is_empty() {
        return Err(Error::Compilation("clang emitted an empty object".into()));
    }
    Ok(object)
}

enum Output {
    F32(AlignedBufferBuilder<f32>),
    F64(AlignedBufferBuilder<f64>),
}

impl Output {
    fn allocate(spec: &TensorSpec) -> Result<Self> {
        if !spec.device.is_cpu() {
            return Err(Error::DeviceMismatch);
        }
        let count = spec.shape.checked_elem_count()?;
        match spec.dtype {
            DType::F32 => Ok(Self::F32(AlignedBufferBuilder::new(count)?)),
            DType::F64 => Ok(Self::F64(AlignedBufferBuilder::new(count)?)),
            dtype => Err(Error::UnsupportedDTypeForOp { op: "jit", dtype }),
        }
    }

    fn ptr(&mut self) -> *mut c_void {
        match self {
            Self::F32(buffer) => buffer.as_mut_ptr().cast(),
            Self::F64(buffer) => buffer.as_mut_ptr().cast(),
        }
    }

    /// # Safety
    /// The kernel must have initialized every element and released all
    /// mutable accesses to this allocation before the buffer is published.
    unsafe fn finish(self, spec: &TensorSpec) -> Result<Tensor> {
        match self {
            Self::F32(mut buffer) => {
                // SAFETY: full initialization is guaranteed by the caller.
                unsafe { buffer.assume_initialized() };
                Tensor::from_aligned_buffer(buffer.finish()?, &spec.shape, &spec.device)
            }
            Self::F64(mut buffer) => {
                // SAFETY: full initialization is guaranteed by the caller.
                unsafe { buffer.assume_initialized() };
                Tensor::from_aligned_buffer(buffer.finish()?, &spec.shape, &spec.device)
            }
        }
    }
}

// AlignedBufferBuilder guarantees this alignment for nonempty allocations.
// Give the zero-workspace case a valid aligned address without allocating.
const _: () = assert!(CPU_STORAGE_ALIGNMENT.is_multiple_of(64));
#[repr(C, align(64))]
struct EmptyScratch(u8);

impl Kernel {
    /// Build and load an internal whole-array kernel.
    ///
    /// # Safety
    /// The source must come from the trusted emitter, with no user-supplied
    /// code, initializers or finalizers. If present, rivet_run must have
    /// exactly the ABI of Entry and be safe for concurrent invocations on
    /// separate output and scratch allocations. The caller must preserve
    /// its matching input, output and workspace plan for every subsequent run.
    pub(super) unsafe fn compile(source: &str) -> Result<Self> {
        let (directory, path) = compile(source, true)?;
        // SAFETY: this module loads only the just-linked host binary from
        // our private directory. The emitter generates no initializers or
        // finalizers, and the path is absolute to avoid loader search paths.
        let library = unsafe { Library::new(&path) }
            .map_err(|e| Error::Compilation(format!("cannot load compiled kernel: {e}")))?;
        // SAFETY: the emitter defines rivet_run with exactly the C ABI of
        // Entry. The owning library lives in the same Kernel as this pointer.
        let entry = *unsafe { library.get::<Entry>(c"rivet_run") }
            .map_err(|e| Error::Compilation(format!("missing rivet_run entry point: {e}")))?;
        #[cfg(not(windows))]
        directory
            .close()
            .map_err(|e| Error::Compilation(format!("cannot remove compiler files: {e}")))?;
        Ok(Self {
            entry,
            _library: library,
            #[cfg(windows)]
            _directory: directory,
        })
    }

    /// The program validates its input signature before calling this
    /// method, then attaches differentiation history to the returned values.
    /// Inputs include the constant operands in the order used by the emitter.
    ///
    /// # Safety
    /// All input and output counts, shapes and dtypes must match the compiled
    /// signature exactly. The kernel must stay within the supplied buffers,
    /// read only initialized data, write each output in full, leave the
    /// non-donated inputs untouched, and retain no pointers. For donation,
    /// inputs omits one slot. The kernel must allow exact aliasing between
    /// this slot and its sole output, reading each element only before that
    /// element is overwritten. Every scratch access must satisfy its type's
    /// alignment and fit within scratch_bytes.
    pub(super) unsafe fn run(
        &self,
        inputs: &[Tensor],
        outputs: &[TensorSpec],
        scratch_bytes: usize,
        donor: Option<Donation>,
    ) -> Result<Vec<Tensor>> {
        let mut owners = Vec::new();
        let mut read = Vec::with_capacity(inputs.len());
        for input in inputs {
            if !input.device().is_cpu() {
                return Err(Error::DeviceMismatch);
            }
            if !matches!(input.dtype(), DType::F32 | DType::F64) {
                return Err(Error::UnsupportedDTypeForOp {
                    op: "jit",
                    dtype: input.dtype(),
                });
            }
            // Avoid even cloning a handle on the contiguous inference path.
            // For tracked inputs, detach only the private numerical view.
            let dense = if input.is_contiguous() && !input.requires_grad() {
                input
            } else {
                owners.push(no_grad(|| input.contiguous())?);
                owners.last().expect("just inserted a dense input")
            };
            let view = dense.cpu_view()?;
            // cpu_view validates storage bounds and normalizes empty offsets.
            read.push(view.base.wrapping_add(view.byte_offset).cast::<c_void>());
        }

        let mut owned = donor.map(Donation::into_parts);
        let mut buffers = Vec::new();
        let write = if let Some((slot, tensor)) = &mut owned {
            // Derive BOTH pointers from one exclusive mutable borrow.
            // No shared Rust reference to this storage crosses the FFI call.
            let ptr = match &mut tensor.storage {
                Storage::Cpu(CpuStorage::F32(data)) => {
                    data.as_mut_slice().as_mut_ptr().cast::<c_void>()
                }
                Storage::Cpu(CpuStorage::F64(data)) => {
                    data.as_mut_slice().as_mut_ptr().cast::<c_void>()
                }
                _ => {
                    return Err(Error::UnsupportedDTypeForOp {
                        op: "run_donated",
                        dtype: tensor.dtype,
                    });
                }
            };
            read.insert(*slot, ptr.cast_const());
            vec![ptr]
        } else {
            buffers = outputs
                .iter()
                .map(Output::allocate)
                .collect::<Result<Vec<_>>>()?;
            buffers.iter_mut().map(Output::ptr).collect::<Vec<_>>()
        };
        let mut scratch = AlignedBufferBuilder::<u8>::new(scratch_bytes)?;
        let mut empty = EmptyScratch(0);
        let workspace = if scratch_bytes == 0 {
            &raw mut empty.0
        } else {
            scratch.as_mut_ptr()
        };

        // SAFETY: the caller uses the validated program's exact input and
        // output specs and scratch plan. Ordinary input pointers are read-only
        // and held by inputs or owners. The only allowed overlap is a checked
        // exact donation held in owned. The CPU call completes synchronously,
        // before conversion back to an immutable tensor. Loops stay in bounds,
        // initialize scratch before reading it and write every result element.
        // No zero-sized buffer is accessed and no pointer escapes the call.
        unsafe { (self.entry)(read.as_ptr(), write.as_ptr(), workspace) };
        if let Some((_, tensor)) = owned {
            return Ok(vec![tensor.into_tensor()]);
        }
        buffers
            .into_iter()
            .zip(outputs)
            .map(|(buffer, spec)| {
                // SAFETY: rivet_run has completed all writes to this buffer.
                unsafe { buffer.finish(spec) }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    // Keep this ABI probe independent of code generation. Exercise mixed
    // element types, the last scratch byte and a third, empty destination.
    const PROBE: &str = r#"
        #include <stdint.h>
        void rivet_run(const void *const *inputs, void *const *outputs, unsigned char *scratch) {
            const float *x = inputs[0];
            const double *y = inputs[1];
            float *p = outputs[0];
            double *q = outputs[1];
            volatile unsigned char *last = scratch + 64;
            *last = (uintptr_t)scratch % 64 == 0;
            for (int i = 0; i < 4; ++i) {
                p[i] = 2 * x[i];
                q[i] = y[i] + x[i] + *last;
            }
        }
    "#;

    #[test]
    fn offset_and_strided_inputs_write_aligned_independent_results() -> Result<()> {
        // SAFETY: PROBE is the fixed, reentrant translation unit above.
        let kernel = unsafe { Kernel::compile(PROBE)? };
        let x = Tensor::from_slice(&[-7f32, 1., 2., 3., 4., -9.], 6, &Device::Cpu)?
            .narrow(0, 1, 4)?
            .require_grad()?;
        let y = Tensor::from_slice(&[10f64, 20., 30., 40.], [2, 2], &Device::Cpu)?.t()?;
        let outputs = [
            TensorSpec::of(&x),
            TensorSpec::of(&y),
            TensorSpec::new([0, 4], DType::F32, Device::Cpu)?,
        ];
        let inputs = [x, y];
        let evaluate = || -> Result<Vec<Tensor>> {
            // SAFETY: PROBE reads four F32 and four F64 values, initializes
            // both four-element outputs, ignores the empty result, and uses
            // only byte 64 of a fresh 65-byte workspace.
            unsafe { kernel.run(&inputs, &outputs, 65, None) }
        };
        let (first, second) = std::thread::scope(|scope| {
            let job = scope.spawn(evaluate);
            let local = evaluate();
            (local, job.join().expect("native worker"))
        });
        let first = first?;
        let second = second?;
        for result in [&first, &second] {
            assert_eq!(result[0].to_vec::<f32>()?, [2., 4., 6., 8.]);
            assert_eq!(result[1].to_vec::<f64>()?, [12., 33., 24., 45.]);
            assert_eq!(result[2].dims(), [0, 4]);
            for output in &result[..2] {
                assert!(output.is_contiguous() && !output.requires_grad());
                assert!(
                    output
                        .storage_base_ptr()
                        .addr()
                        .is_multiple_of(CPU_STORAGE_ALIGNMENT)
                );
            }
        }
        assert!(!first[0].same_storage(&second[0]));
        assert!(inputs[0].requires_grad() && inputs[0].grad()?.is_none());
        Ok(())
    }

    #[test]
    fn object_export_and_compilation_diagnostics() -> Result<()> {
        let object = compile_object(PROBE)?;
        assert!(!object.is_empty());
        #[cfg(target_os = "linux")]
        assert!(object.starts_with(b"\x7fELF"));
        let failure = compile_object("#error invalid_kernel");
        assert!(
            matches!(failure, Err(Error::Compilation(message)) if message.contains("invalid_kernel"))
        );
        // SAFETY: this fixed translation unit has no entry point or hooks.
        let missing = unsafe { Kernel::compile("int no_entry(void) { return 0; }") };
        assert!(
            matches!(missing, Err(Error::Compilation(message)) if message.contains("rivet_run"))
        );
        Ok(())
    }
}
