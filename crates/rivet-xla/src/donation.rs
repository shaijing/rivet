//! Compile a distinct, explicitly aliased entry point for each donation set.

use std::borrow::Cow;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use rivet_pjrt::{PjrtBuffer, PjrtDevice, PjrtExecutable};

use crate::{Error, Result, XlaBuffer, XlaExecutable};

impl XlaExecutable {
    // Uploads and packed views end their lifetime at this launch. Exact
    // device inputs remain borrowed regardless of their reference counts.
    pub(super) fn run_temporaries(
        &self,
        buffers: Vec<Cow<'_, PjrtBuffer>>,
    ) -> Result<Vec<PjrtBuffer>> {
        if self.plan.is_some()
            && self.executable.device() == PjrtDevice::Cpu
            && buffers.iter().any(|b| matches!(b, Cow::Owned(_)))
        {
            let mut aliases = vec![None; buffers.len()];
            let mut used = vec![false; self.outputs.len()];
            let mut donors = Vec::new();
            for (i, b) in buffers.iter().enumerate() {
                if let Cow::Owned(b) = b
                    && b.can_donate()
                    && b.spec().byte_len()? >= rivet_pjrt::MIN_REUSE_BYTES
                    && let Some(j) = self.match_output(b, &mut used)
                {
                    aliases[i] = Some(j);
                    donors.push(i);
                }
            }
            // An optional alias may fail to compile. Fall back before any
            // handle is consumed. Never retry after a submitted execution.
            if !donors.is_empty()
                && let Ok(exe) = self.aliased(&aliases)
            {
                let inputs = buffers.into_iter().map(Cow::into_owned).collect();
                return Ok(exe.run_buffers_donating(inputs, &donors)?);
            }
        }
        Ok(self
            .executable
            .run_refs(buffers.iter().map(|b| b.as_ref()))?)
    }

    /// Consume only selected handles. Validation and compilation failures leave
    /// all inputs usable. Once submitted, donors stay consumed even on error.
    pub fn run_buffers_donating(
        &self,
        inputs: &mut [XlaBuffer],
        donate_argnums: &[usize],
    ) -> Result<Vec<XlaBuffer>> {
        if donate_argnums.is_empty() {
            return self.run_buffers(inputs);
        }
        if inputs.len() != self.inputs.len() {
            return Err(Error::Arity {
                expected: self.inputs.len(),
                actual: inputs.len(),
            });
        }
        let mut donors = vec![false; inputs.len()];
        for &i in donate_argnums {
            if i >= inputs.len() || donors[i] {
                return Err(Error::Donation(i, "invalid or duplicate index"));
            }
            donors[i] = true;
        }
        let mut aliases = vec![None; inputs.len()];
        let mut used = vec![false; self.outputs.len()];
        for (i, x) in inputs.iter().enumerate() {
            let b = x.buffer()?;
            if !x.matches(&self.client.target) || b.spec() != &self.executable.inputs()[i] {
                return Err(Error::BufferInput(i));
            }
            if !donors[i] {
                continue;
            }
            if !b.can_donate() {
                return Err(Error::Donation(
                    i,
                    "shared buffer, weak observer or read-only external memory",
                ));
            }
            aliases[i] = Some(
                self.match_output(b, &mut used)
                    .ok_or(Error::Donation(i, "no matching output"))?,
            );
        }
        let executable = self.aliased(&aliases)?;
        let buffers = inputs
            .iter_mut()
            .zip(donors)
            .map(|(x, donate)| {
                if donate {
                    x.inner.take().expect("validated donor")
                } else {
                    x.inner.as_ref().expect("validated input").clone()
                }
            })
            .collect();
        Ok(executable
            .run_buffers_donating(buffers, donate_argnums)?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    // Like JAX, assign each matching result at most once, in signature
    // order. Device and row-major input layout are validated separately.
    fn match_output(&self, b: &PjrtBuffer, used: &mut [bool]) -> Option<usize> {
        let j = self
            .executable
            .outputs()
            .iter()
            .enumerate()
            .position(|(j, s)| !used[j] && s == b.spec())?;
        used[j] = true;
        Some(j)
    }

    fn aliased(&self, aliases: &[Option<usize>]) -> Result<Arc<PjrtExecutable>> {
        let mut key = Sha256::new();
        key.update(b"rivet:donate\0");
        key.update(self.module_key);
        for alias in aliases {
            key.update([alias.is_some() as u8]);
        }
        self.client
            .cache
            .get(&(key.finalize().into(), Default::default()), || {
                let module = alias_module(&self.module, aliases)?;
                let client = &self.client.target.client;
                if self.plan.is_none() {
                    return Ok(client.compile_stablehlo(&module)?);
                }
                let sizes = self.outputs.iter().enumerate().map(|(i, s)| {
                    if aliases.contains(&Some(i)) {
                        0
                    } else {
                        s.shape.elem_count().saturating_mul(s.dtype.size_in_bytes())
                    }
                });
                Ok(client.compile_generated(&module, sizes)?)
            })
    }
}

// Rivet exports a flat list of dense tensor arguments. Reject richer MLIR
// signatures instead of modifying existing argument attributes or layouts.
fn alias_module(text: &str, aliases: &[Option<usize>]) -> Result<String> {
    let invalid = || Error::Signature("donation requires a plain @main tensor signature");
    let (prefix, rest) = text.split_once("@main(").ok_or_else(invalid)?;
    if !["func.func", "func.func public"]
        .iter()
        .any(|decl| prefix.trim_end().ends_with(decl))
    {
        return Err(invalid());
    }
    let (args, suffix) = rest.split_once(')').ok_or_else(invalid)?;
    let mut args: Vec<_> = args.split(',').map(str::to_owned).collect();
    if args.len() != aliases.len() {
        return Err(invalid());
    }
    for (arg, alias) in args.iter_mut().zip(aliases) {
        let (name, ty) = arg.split_once(':').ok_or_else(invalid)?;
        if !name.trim().starts_with('%')
            || !ty.trim().starts_with("tensor<")
            || !ty.trim().ends_with('>')
            || ty.contains(['{', '}'])
        {
            return Err(invalid());
        }
        if let Some(j) = alias {
            arg.push_str(&format!(" {{tf.aliasing_output = {j} : i32}}"));
        }
    }
    Ok(format!("{prefix}@main({}){suffix}", args.join(",")))
}
