use rivet_core::{DType, Device, Error, ExactOutput, Tensor, TensorElement};

use crate::TextEncoding;
use crate::errors::{TextResult, invalid};
use crate::{PaddingDirection, PaddingParams, PaddingStrategy};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LabelMode {
    /// Preserve all-or-none per-sample class labels; mixed batches are rejected.
    #[default]
    Sample,
    /// Explicitly omit source labels.
    None,
    /// Unshifted token targets; the model performs the causal shift. Padding
    /// targets use ignore_index, determined by attention mask, never by token id.
    CausalLm { ignore_index: i64 },
}

#[derive(Clone, Debug)]
pub struct TextBatch {
    pub input_ids: Tensor,
    pub attention_mask: Tensor,
    pub token_type_ids: Tensor,
    pub position_ids: Tensor,
    pub labels: Option<Tensor>,
    pub lengths: Vec<usize>,
    pub source_indices: Vec<usize>,
}
/// Dtypes of the model fields. Existing batches default to i64 for every field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextBatchDTypes {
    pub input_ids: DType,
    pub attention_mask: DType,
    pub token_type_ids: DType,
    pub position_ids: DType,
    pub labels: DType,
}

impl Default for TextBatchDTypes {
    fn default() -> Self {
        Self {
            input_ids: DType::I64,
            attention_mask: DType::I64,
            token_type_ids: DType::I64,
            position_ids: DType::I64,
            labels: DType::I64,
        }
    }
}

impl TextBatchDTypes {
    pub(crate) fn validate(self) -> TextResult<()> {
        for (name, dtype) in [
            ("input_ids", self.input_ids),
            ("token_type_ids", self.token_type_ids),
            ("position_ids", self.position_ids),
            ("labels", self.labels),
        ] {
            if !matches!(dtype, DType::I32 | DType::I64) {
                return Err(invalid(format!("{name} dtype must be int32 or int64")));
            }
        }
        if !matches!(self.attention_mask, DType::U8 | DType::I32 | DType::I64) {
            return Err(invalid(
                "attention_mask dtype must be uint8, int32 or int64",
            ));
        }
        Ok(())
    }
}

impl TextBatch {
    /// Collate rectangular encodings into CPU i64 tensors.
    pub fn collate(
        encodings: &[TextEncoding],
        labels: &[Option<i64>],
        source_indices: Vec<usize>,
        mode: LabelMode,
    ) -> TextResult<Self> {
        Self::collate_with_options(
            encodings,
            labels,
            source_indices,
            mode,
            None,
            TextBatchDTypes::default(),
        )
    }

    /// Write padding and model fields directly to their final aligned storage.
    pub fn collate_with_options(
        encodings: &[TextEncoding],
        labels: &[Option<i64>],
        source_indices: Vec<usize>,
        mode: LabelMode,
        padding: Option<&PaddingParams>,
        dtypes: TextBatchDTypes,
    ) -> TextResult<Self> {
        dtypes.validate()?;
        let rows = encodings.len();
        if labels.len() != rows || source_indices.len() != rows {
            return Err(invalid(
                "encodings, labels and source indices must have equal row counts",
            ));
        }
        let width = match padding {
            Some(padding) => {
                let len = match padding.strategy {
                    PaddingStrategy::BatchLongest => {
                        encodings.iter().map(TextEncoding::len).max().unwrap_or(0)
                    }
                    PaddingStrategy::Fixed(len) => len,
                };
                crate::tokenizer::padded_length(len, padding.pad_to_multiple_of)?
            }
            None => encodings.first().map_or(0, TextEncoding::len),
        };
        for encoding in encodings {
            encoding.validate()?;
            match padding {
                None if encoding.len() != width => {
                    return Err(invalid(
                        "ragged text batch; configure dynamic or fixed padding",
                    ));
                }
                Some(_) if encoding.len() > width => {
                    return Err(invalid(
                        "fixed padding length is shorter than an encoding; configure truncation explicitly",
                    ));
                }
                _ => {}
            }
        }
        let labeled_rows = labels.iter().filter(|label| label.is_some()).count();
        if mode == LabelMode::Sample && labeled_rows != 0 && labeled_rows != rows {
            return Err(invalid(
                "a classification batch must have labels on every sample or none",
            ));
        }
        if matches!(mode, LabelMode::CausalLm { .. }) && labeled_rows != 0 {
            return Err(invalid(
                "causal LM collation requires unlabeled source samples",
            ));
        }

        let fields = PaddedRows {
            encodings,
            width,
            left: padding.is_some_and(|padding| padding.direction == PaddingDirection::Left),
        };
        let pad_id = padding.map_or(0, |padding| i64::from(padding.pad_id));
        let pad_type = padding.map_or(0, |padding| i64::from(padding.pad_type_id));
        let input_ids = fields.write(dtypes.input_ids, pad_id, |e, i, _| {
            i64::from(e.input_ids[i])
        })?;
        let attention_mask = fields.write(dtypes.attention_mask, 0, |e, i, _| {
            i64::from(e.attention_mask[i])
        })?;
        let token_type_ids = fields.write(dtypes.token_type_ids, pad_type, |e, i, _| {
            i64::from(e.token_type_ids[i])
        })?;
        let position_ids = fields.write(dtypes.position_ids, 0, |e, i, position| {
            if e.attention_mask[i] == 0 {
                0
            } else {
                let value = *position;
                *position += 1;
                value
            }
        })?;
        let labels = match mode {
            LabelMode::None => None,
            LabelMode::Sample if labeled_rows == 0 => None,
            LabelMode::Sample => Some(if dtypes.labels == DType::I64 {
                Tensor::from_exact_iter(
                    labels.iter().map(|label| label.expect("validated labels")),
                    [rows],
                    &Device::Cpu,
                )?
            } else {
                Tensor::from_exact_try_iter(
                    labels
                        .iter()
                        .map(|label| cast::<i32>(label.expect("validated labels"))),
                    [rows],
                    &Device::Cpu,
                )?
            }),
            LabelMode::CausalLm { ignore_index } => {
                Some(fields.write(dtypes.labels, ignore_index, |e, i, _| {
                    if e.attention_mask[i] == 0 {
                        ignore_index
                    } else {
                        i64::from(e.input_ids[i])
                    }
                })?)
            }
        };
        Ok(Self {
            input_ids,
            attention_mask,
            token_type_ids,
            position_ids,
            labels,
            lengths: encodings
                .iter()
                .map(TextEncoding::sequence_length)
                .collect(),
            source_indices,
        })
    }
}

struct PaddedRows<'a> {
    encodings: &'a [TextEncoding],
    width: usize,
    left: bool,
}

impl PaddedRows<'_> {
    fn write(
        &self,
        dtype: DType,
        pad: i64,
        value: impl Fn(&TextEncoding, usize, &mut i64) -> i64,
    ) -> rivet_core::Result<Tensor> {
        let shape = [self.encodings.len(), self.width];
        match dtype {
            DType::I64 => Tensor::from_exact_writer(shape, &Device::Cpu, |out| {
                self.fill::<i64>(out, pad, &value)
            }),
            DType::I32 => Tensor::from_exact_writer(shape, &Device::Cpu, |out| {
                self.fill::<i32>(out, pad, &value)
            }),
            DType::U8 => Tensor::from_exact_writer(shape, &Device::Cpu, |out| {
                self.fill::<u8>(out, pad, &value)
            }),
            _ => Err(Error::UnsupportedDType {
                dtype,
                op: "text collation",
            }),
        }
    }

    fn fill<T: TensorElement + TryFrom<i64>>(
        &self,
        out: &mut ExactOutput<T>,
        pad: i64,
        value: &impl Fn(&TextEncoding, usize, &mut i64) -> i64,
    ) -> rivet_core::Result<()> {
        for encoding in self.encodings {
            let padding = self.width - encoding.len();
            if self.left && padding != 0 {
                out.extend_repeated(cast::<T>(pad)?, padding)?;
            }
            let mut position = 0;
            for index in 0..encoding.len() {
                out.write_next(cast::<T>(value(encoding, index, &mut position))?)?;
            }
            if !self.left && padding != 0 {
                out.extend_repeated(cast::<T>(pad)?, padding)?;
            }
        }
        Ok(())
    }
}

fn cast<T: TensorElement + TryFrom<i64>>(value: i64) -> rivet_core::Result<T> {
    T::try_from(value).map_err(|_| Error::IntegerOutOfRange {
        value,
        dtype: T::DTYPE,
    })
}
