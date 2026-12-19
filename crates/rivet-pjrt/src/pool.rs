//! Reuse PJRT-owned output storage without changing the process allocator.
//! The CPU plugin accepts donated parameters, not a destination pointer.
//! Give each eligible result a private, otherwise unused parameter. XLA
//! assigns its storage to the result, even on the first (cold) execution.

use std::{
    collections::VecDeque,
    fmt::Write,
    sync::{Arc, Mutex},
};

use ryft_pjrt::{Buffer, BufferSpecification, ExecutionInput};

use crate::{BufferSpec, PjrtClient, PjrtDevice, PjrtExecutable, Result};

/// Minimum CPU output size for reuse. Avoid extra PJRT arguments for tiny operations.
pub const MIN_REUSE_BYTES: usize = 64 * 1024;
const DEFAULT_LIMIT: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default)]
pub struct CpuPoolInfo {
    pub capacity_bytes: usize,
    pub cached_bytes: usize,
    pub hits: usize,
    pub misses: usize,
    pub donations: usize,
}

struct Entry {
    spec: BufferSpec,
    bytes: usize,
    buffer: Buffer<'static>,
}

struct Pool {
    idle: VecDeque<Entry>,
    info: CpuPoolInfo,
}

static POOL: Mutex<Pool> = Mutex::new(Pool {
    idle: VecDeque::new(),
    info: CpuPoolInfo {
        capacity_bytes: DEFAULT_LIMIT,
        cached_bytes: 0,
        hits: 0,
        misses: 0,
        donations: 0,
    },
});

impl Pool {
    fn trim(&mut self, limit: usize) -> Vec<Entry> {
        let mut evicted = Vec::new();
        while self.info.cached_bytes > limit {
            let entry = self.idle.pop_front().expect("cached byte count");
            self.info.cached_bytes -= entry.bytes;
            evicted.push(entry);
        }
        evicted
    }

    fn take(&mut self, spec: &BufferSpec) -> Option<Buffer<'static>> {
        let Some(i) = self.idle.iter().rposition(|e| &e.spec == spec) else {
            self.info.misses += 1;
            return None;
        };
        let entry = self.idle.remove(i)?;
        self.info.cached_bytes -= entry.bytes;
        self.info.hits += 1;
        Some(entry.buffer)
    }
}

pub(super) fn record_donations(count: usize) {
    POOL.lock().unwrap().info.donations += count;
}

pub(super) fn recycle(spec: &BufferSpec, buffer: Buffer<'static>) {
    let Ok(bytes) = spec.byte_len() else { return };
    let mut pool = POOL.lock().unwrap();
    let Some(limit) = pool.info.capacity_bytes.checked_sub(bytes) else {
        return;
    };
    let evicted = pool.trim(limit);
    pool.info.cached_bytes += bytes;
    pool.idle.push_back(Entry {
        spec: spec.clone(),
        bytes,
        buffer,
    });
    drop(pool);
    // PJRT destructors can run callbacks. Never call them under the lock.
    drop(evicted);
}

impl PjrtClient {
    /// Process-wide CPU pool statistics. Only idle output storage counts.
    pub fn cpu_pool_info() -> CpuPoolInfo {
        POOL.lock().unwrap().info
    }

    /// Set the idle byte budget. Zero flushes the pool and disables retention.
    pub fn set_cpu_pool_capacity(bytes: usize) {
        let mut pool = POOL.lock().unwrap();
        pool.info.capacity_bytes = bytes;
        let evicted = pool.trim(bytes);
        drop(pool);
        drop(evicted);
    }

    /// Compile a Rivet-generated static entry point with private destinations.
    /// Pass zero for outputs already assigned to explicit donors.
    #[doc(hidden)]
    pub fn compile_generated(
        &self,
        text: &str,
        sizes: impl Iterator<Item = usize>,
    ) -> Result<PjrtExecutable> {
        if self.device() == PjrtDevice::Cpu
            && let Some((module, indices)) = destinations(text, sizes)
            && let Ok(mut exe) = self.compile_stablehlo(&module)
            && let Some(n) = exe.inputs.len().checked_sub(indices.len())
            && indices
                .iter()
                .enumerate()
                .all(|(k, &i)| exe.outputs.get(i) == Some(&exe.inputs[n + k]))
        {
            exe.inputs.truncate(n);
            exe.destinations = indices;
            return Ok(exe);
        }
        self.compile_stablehlo(text)
    }

    pub(super) fn destination(&self, spec: &BufferSpec) -> Result<ExecutionInput<'static>> {
        let cached = POOL.lock().unwrap().take(spec);
        let buffer = match cached {
            Some(buffer) => buffer,
            None => self.client.uninitialized_buffer(
                BufferSpecification::new(spec.dtype.element(), spec.dimensions()),
                self.client.lookup_device(self.id)?,
            )?,
        };
        Ok(ExecutionInput {
            buffer: Arc::new(buffer),
            donatable: true,
        })
    }
}

// Restrict rewriting to the flat static signature emitted by Rivet.
// The reserved names must be absent from the body: no operation may read
// the initial contents of a recycled or uninitialized destination.
fn destinations(text: &str, sizes: impl Iterator<Item = usize>) -> Option<(String, Vec<usize>)> {
    // Eligibility must not depend on the live budget at compilation time.
    // Already compiled executables may outlive changes to that budget.
    let indices: Vec<_> = sizes
        .enumerate()
        .filter_map(|(i, bytes)| {
            (MIN_REUSE_BYTES..=DEFAULT_LIMIT)
                .contains(&bytes)
                .then_some(i)
        })
        .collect();
    if indices.is_empty() || text.contains("%rivet_dst") {
        return None;
    }
    let (head, rest) = text.split_once("@main(")?;
    let (args, tail) = rest.split_once(") -> (")?;
    let (results, _) = tail.split_once(')')?;
    let types: Vec<_> = results.split(',').map(str::trim).collect();
    let mut module = format!("{head}@main({args}");
    for (k, &i) in indices.iter().enumerate() {
        let ty = types.get(i)?;
        if !ty.starts_with("tensor<") || !ty.ends_with('>') {
            return None;
        }
        if k != 0 || !args.trim().is_empty() {
            module.push_str(", ");
        }
        write!(
            module,
            "%rivet_dst{i}: {ty} {{tf.aliasing_output = {i} : i32}}"
        )
        .ok()?;
    }
    write!(module, ") -> ({tail}").ok()?;
    Some((module, indices))
}

#[cfg(test)]
mod tests {
    use crate::pool::*;

    #[test]
    fn cpu_pool_preserves_live_handles_and_reuses_the_same_address() -> Result<()> {
        let client = PjrtClient::cpu()?;
        let exe = client.compile_generated(
            r#"module {
func.func @main(%x: tensor<16384xi32>) -> (tensor<16384xi32>) {
    %y = stablehlo.add %x, %x : tensor<16384xi32>
    return %y : tensor<16384xi32>
}
}"#,
            std::iter::once(MIN_REUSE_BYTES),
        )?;
        assert_eq!(exe.inputs().len(), 1);
        assert_eq!(exe.destinations, [0]);
        let x = client.put_bytes(&3i32.to_ne_bytes().repeat(16384), exe.inputs()[0].clone())?;
        let run = || exe.run_buffers(std::slice::from_ref(&x));
        let first = run()?;
        let held = first[0].clone();
        drop(first);
        held.block_until_ready()?;
        let second = run()?;
        second[0].block_until_ready()?;
        // SAFETY: compare completed, live PJRT addresses without dereferencing.
        let address = unsafe { held.inner().unsafe_pointer()? };
        assert_ne!(address, unsafe { second[0].inner().unsafe_pointer()? });
        drop(held);
        let third = run()?;
        third[0].block_until_ready()?;
        // SAFETY: the new handle is live and its producer is complete.
        assert_eq!(address, unsafe { third[0].inner().unsafe_pointer()? });
        assert_eq!(third[0].to_bytes()?, 6i32.to_ne_bytes().repeat(16384));
        Ok(())
    }
}
