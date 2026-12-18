//! Compile a distinct, explicitly aliased entry point for each donation set.
use crate::{Error, Result, XlaBuffer, XlaExecutable};
use sha2::{Digest, Sha256};

impl XlaExecutable {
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
            if !b.is_unique() {
                return Err(Error::Donation(i, "shared buffer"));
            }
            let j = self
                .executable
                .outputs()
                .iter()
                .enumerate()
                .position(|(j, s)| !used[j] && s == b.spec())
                .ok_or(Error::Donation(i, "no matching output"))?;
            used[j] = true;
            aliases[i] = Some(j);
        }

        let mut key = Sha256::new();
        key.update(b"rivet:donate\0");
        key.update(self.module_key);
        for &flag in &donors {
            key.update([flag as u8]);
        }
        let executable = self
            .client
            .cache
            .get(&key.finalize().into(), || -> Result<_> {
                let module = alias_module(&self.module, &aliases)?;
                Ok(self.client.target.client.compile_stablehlo(&module)?)
            })?;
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
