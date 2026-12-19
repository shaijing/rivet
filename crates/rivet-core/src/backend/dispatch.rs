//! Concrete primitive calls enter here after transform selection.

use crate::Result;
use crate::tensor::ops::Eager;

pub(crate) trait Execute<I, P>: Eager<I, P> {
    fn execute(self, inputs: I, params: P) -> Result<Self::Output>;
}

impl<Op, I, P> Execute<I, P> for Op
where
    Op: Eager<I, P> + crate::ir::IrRegistration,
    I: crate::tensor::ops::PrimitiveInputs,
    Op::Ir: super::xla::CompileRule<Op, I, P>,
{
    #[inline]
    fn execute(self, inputs: I, params: P) -> Result<Self::Output> {
        use crate::backend::xla::CompileRule;
        if let Some(device) = inputs.primary_device() {
            let location = *device;
            let id = self.id();
            if location.is_host() {
                if id.primitive().host_dtypes.is_empty() {
                    return Err(crate::Error::UnsupportedBackendOperation { op: id.name() });
                }
                return self.eager(inputs, params);
            }
            if super::xla::compiles(id, location) {
                return Op::Ir::compile_and_run(location, self, inputs, params);
            }
            // Scalar results and stateful factories compose tensor operations.
            // Never reroute a compiled kernel to a second implementation.
            if id.primitive().kind == crate::OpKind::Kernel
                && (id.primitive().lowering.is_some()
                    || super::xla::supported_dtypes(id, location).is_empty())
            {
                return Err(crate::Error::UnsupportedBackendOperation { op: id.name() });
            }
        }
        // Metadata, explicit transfers and decompositions
        // retain their typed implementations. Composite children reenter bind.
        self.eager(inputs, params)
    }
}
