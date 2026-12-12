//! Numeric-only persistence. Files are always decoded into owned storage.
//! Serialization visits logical elements, never the parent bytes of a crop.
use super::Tensor;
use crate::{DType, Device, Error, Result, Shape, Storage, WithDType};
use py_literal::Value;
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize_to_file};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use zip::{CompressionMethod, ZipArchive, ZipWriter, write::SimpleFileOptions};

type Archive = BTreeMap<String, Tensor>;

fn format_error(message: impl std::fmt::Display) -> Error {
    Error::TensorFormat(message.to_string())
}

// The caller holds the contiguous tensor alive for the entire write.
fn bytes(x: &Tensor) -> Result<Cow<'_, [u8]>> {
    let (start, end) = x
        .layout()
        .contiguous_offsets()
        .ok_or(Error::StorageOutOfBounds)?;
    let Storage::Cpu(storage) = x.storage();
    let data: &[u8] = numeric_type!(x.dtype(), |T| {
        let typed = T::cpu_storage_as_slice(storage)?;
        bytemuck::cast_slice(typed.get(start..end).ok_or(Error::StorageOutOfBounds)?)
    });
    if cfg!(target_endian = "little") || x.dtype().size_in_bytes() == 1 {
        return Ok(Cow::Borrowed(data));
    }
    let mut data = data.to_vec();
    for word in data.chunks_exact_mut(x.dtype().size_in_bytes()) {
        word.reverse();
    }
    Ok(Cow::Owned(data))
}

fn decode(data: &[u8], shape: Shape, dtype: DType, big: bool, fortran: bool) -> Result<Tensor> {
    let count = shape.checked_elem_count()?;
    let size = dtype.size_in_bytes();
    if count.checked_mul(size) != Some(data.len()) {
        return Err(format_error(
            "payload size does not match the declared shape and dtype",
        ));
    }
    // Decode directly into the aligned allocation, even for unaligned inputs.
    let tensor = numeric_type!(dtype, |T| {
        let elems = data.chunks_exact(size).map(|chunk| {
            let word = chunk.try_into().expect("chunk width is the dtype size");
            if big {
                T::from_be_bytes(word)
            } else {
                T::from_le_bytes(word)
            }
        });
        Tensor::from_exact_iter(
            elems,
            if fortran {
                Shape::from(shape.dims().iter().rev().copied().collect::<Vec<_>>())
            } else {
                shape.clone()
            },
            &Device::Cpu,
        )?
    });
    if fortran {
        tensor.permute(&(0..shape.rank()).rev().collect::<Vec<_>>())
    } else {
        Ok(tensor)
    }
}

fn atomic_write(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent).map_err(Error::TensorIo)?;
    write(file.as_file_mut())?;
    file.persist(path)
        .map_err(|err| err.error)
        .map_err(Error::TensorIo)?;
    Ok(())
}

const MAGIC: &[u8] = b"\x93NUMPY";
const MAX_HEADER: usize = 1 << 20;

fn write_npy(x: &Tensor, out: &mut impl Write) -> Result<()> {
    let desc = match x.dtype() {
        DType::U8 => "|u1",
        DType::U32 => "<u4",
        DType::I16 => "<i2",
        DType::I32 => "<i4",
        DType::I64 => "<i8",
        DType::F16 => "<f2",
        DType::F32 => "<f4",
        DType::F64 => "<f8",
        DType::BF16 => {
            return Err(format_error(
                "NPY has no portable bfloat16 descriptor; use SafeTensors",
            ));
        }
    };
    let dims = x.dims().iter().map(|n| format!("{n},")).collect::<String>();
    let mut header =
        format!("{{'descr': '{desc}', 'fortran_order': False, 'shape': ({dims}), }}").into_bytes();
    if header.len() + 64 > MAX_HEADER {
        return Err(format_error("NPY header exceeds 1 MiB"));
    }
    let version = if header.len() + 64 <= usize::from(u16::MAX) {
        1
    } else {
        2
    };
    let offset = if version == 1 { 10 } else { 12 };
    header.resize(
        (offset + header.len() + 1).next_multiple_of(64) - offset - 1,
        b' ',
    );
    header.push(b'\n');
    out.write_all(MAGIC).map_err(Error::TensorIo)?;
    out.write_all(&[version, 0]).map_err(Error::TensorIo)?;
    out.write_all(&(header.len() as u32).to_le_bytes()[..offset - 8])
        .map_err(Error::TensorIo)?;
    out.write_all(&header).map_err(Error::TensorIo)?;
    let x = x.contiguous()?;
    out.write_all(&bytes(&x)?).map_err(Error::TensorIo)?;
    Ok(())
}

fn read_npy(data: &[u8]) -> Result<Tensor> {
    if !data.starts_with(MAGIC) {
        return Err(format_error("missing NPY magic"));
    }
    let mut cursor = &data[MAGIC.len()..];
    let mut version = [0; 2];
    cursor.read_exact(&mut version).map_err(format_error)?;
    let mut len = [0; 4];
    match version {
        [1, 0] => cursor.read_exact(&mut len[..2]).map_err(format_error)?,
        [2 | 3, 0] => cursor.read_exact(&mut len).map_err(format_error)?,
        _ => return Err(format_error("unsupported NPY version")),
    }
    let len = u32::from_le_bytes(len) as usize;
    if len > MAX_HEADER || len > cursor.len() {
        return Err(format_error("invalid NPY header length"));
    }
    let (header, payload) = cursor.split_at(len);
    // Numeric arrays need one dictionary and one flat shape tuple. Reject
    // nested structures before invoking the Python literal parser.
    if header
        .iter()
        .filter(|&&c| matches!(c, b'{' | b'(' | b'['))
        .count()
        != 2
        || !header.ends_with(b"\n")
    {
        return Err(format_error("expected a flat numeric NPY header"));
    }
    let header = std::str::from_utf8(header)
        .map_err(format_error)?
        .trim()
        .parse::<Value>()
        .map_err(format_error)?;
    let fields = header
        .as_dict()
        .ok_or_else(|| format_error("expected NPY dictionary"))?;
    if fields.len() != 3 {
        return Err(format_error("expected exactly three NPY fields"));
    }
    let get = |name: &str| {
        fields
            .iter()
            .find_map(|(k, v)| (k.as_string().map(String::as_str) == Some(name)).then_some(v))
            .ok_or_else(|| format_error(format!("missing {name}")))
    };
    let fortran = get("fortran_order")?
        .as_boolean()
        .ok_or_else(|| format_error("invalid storage order"))?;
    let dims = get("shape")?
        .as_tuple()
        .ok_or_else(|| format_error("invalid NPY shape"))?
        .iter()
        .map(|n| {
            n.as_integer()
                .and_then(|i| usize::try_from(i).ok())
                .ok_or_else(|| format_error("invalid NPY dimension"))
        })
        .collect::<Result<Vec<_>>>()?;
    let desc = get("descr")?
        .as_string()
        .ok_or_else(|| format_error("invalid NPY descriptor"))?;
    let (endian, kind) = desc
        .split_at_checked(1)
        .ok_or_else(|| format_error("invalid dtype"))?;
    let big = match endian {
        ">" => true,
        "<" => false,
        "=" => cfg!(target_endian = "big"),
        "|" if matches!(kind, "b1" | "u1") => false,
        _ => return Err(format_error("invalid byte order")),
    };
    let dtype = match kind {
        "u1" | "b1" => DType::U8,
        "u4" => DType::U32,
        "i2" => DType::I16,
        "i4" => DType::I32,
        "i8" => DType::I64,
        "f2" => DType::F16,
        "f4" => DType::F32,
        "f8" => DType::F64,
        _ => return Err(format_error(format!("unsupported NPY dtype {desc}"))),
    };
    let x = decode(payload, dims.into(), dtype, big, fortran)?;
    if kind == "b1" { x.to_mask() } else { Ok(x) }
}

impl Tensor {
    /// Load an NPY file into owned CPU storage. Pickled data is unsupported.
    pub fn read_npy(path: impl AsRef<Path>) -> Result<Self> {
        read_npy(&fs::read(path).map_err(Error::TensorIo)?)
    }

    /// Accept a borrowed snapshot, including a caller-owned read-only mapping.
    pub fn from_npy_bytes(data: &[u8]) -> Result<Self> {
        read_npy(data)
    }

    pub fn write_npy(&self, path: impl AsRef<Path>) -> Result<()> {
        #[cfg(feature = "autograd")]
        self.check_detached("write_npy")?;
        atomic_write(path.as_ref(), |file| write_npy(self, file))
    }

    pub fn write_npz(path: impl AsRef<Path>, tensors: &Archive, compressed: bool) -> Result<()> {
        #[cfg(feature = "autograd")]
        for t in tensors.values() {
            t.check_detached("write_npz")?;
        }
        atomic_write(path.as_ref(), |file| {
            let mut zip = ZipWriter::new(file);
            let method = if compressed {
                CompressionMethod::Deflated
            } else {
                CompressionMethod::Stored
            };
            for (name, x) in tensors {
                if name.is_empty() || name.contains(['/', '\\', '\0']) {
                    return Err(format_error("NPZ keys must be nonempty file names"));
                }
                let options = SimpleFileOptions::default()
                    .compression_method(method)
                    .large_file(x.logical_bytes() >= u32::MAX as usize - MAX_HEADER);
                zip.start_file(format!("{name}.npy"), options)
                    .map_err(format_error)?;
                write_npy(x, &mut zip)?;
            }
            zip.finish().map_err(format_error)?;
            Ok(())
        })
    }

    pub fn read_npz(path: impl AsRef<Path>) -> Result<Archive> {
        let mut zip =
            ZipArchive::new(File::open(path).map_err(Error::TensorIo)?).map_err(format_error)?;
        let mut tensors = Archive::new();
        for index in 0..zip.len() {
            let entry = zip.by_index(index).map_err(format_error)?;
            let name = entry
                .name()
                .map_err(format_error)?
                .strip_suffix(".npy")
                .ok_or_else(|| format_error("expected .npy archive member"))?
                .to_owned();
            let size = entry.size();
            let mut data = Vec::new();
            entry
                .take(size.saturating_add(1))
                .read_to_end(&mut data)
                .map_err(Error::TensorIo)?;
            if data.len() as u64 != size {
                return Err(format_error("inconsistent NPZ member size"));
            }
            if tensors.insert(name, read_npy(&data)?).is_some() {
                return Err(format_error("duplicate NPZ name"));
            }
        }
        Ok(tensors)
    }

    pub fn write_safetensors(path: impl AsRef<Path>, tensors: &Archive) -> Result<()> {
        #[cfg(feature = "autograd")]
        for t in tensors.values() {
            t.check_detached("write_safetensors")?;
        }
        // Keep materialized views alive until the serializer has finished.
        let dense = tensors
            .iter()
            .map(|(name, x)| {
                if name == "__metadata__" {
                    return Err(format_error("reserved SafeTensors name"));
                }
                x.dims()
                    .iter()
                    .try_fold(1usize, |n, &dim| n.checked_mul(dim))
                    .and_then(|n| n.checked_mul(x.dtype().size_in_bytes() * 8))
                    .ok_or(Error::ShapeElementCountOverflow)?;
                Ok((name, x.contiguous()?))
            })
            .collect::<Result<Vec<_>>>()?;
        let payloads = dense
            .iter()
            .map(|(_, x)| bytes(x))
            .collect::<Result<Vec<_>>>()?;
        let views = dense
            .iter()
            .zip(&payloads)
            .map(|((name, x), data)| {
                let dtype = match x.dtype() {
                    DType::U8 => Dtype::U8,
                    DType::U32 => Dtype::U32,
                    DType::I16 => Dtype::I16,
                    DType::I32 => Dtype::I32,
                    DType::I64 => Dtype::I64,
                    DType::F16 => Dtype::F16,
                    DType::BF16 => Dtype::BF16,
                    DType::F32 => Dtype::F32,
                    DType::F64 => Dtype::F64,
                };
                let view = TensorView::new(dtype, x.dims().to_vec(), data).map_err(format_error)?;
                Ok((name.as_str(), view))
            })
            .collect::<Result<Vec<_>>>()?;
        serialize_to_file(views, None, path.as_ref()).map_err(format_error)
    }

    pub fn read_safetensors(path: impl AsRef<Path>) -> Result<Archive> {
        Self::from_safetensors_bytes(&fs::read(path).map_err(Error::TensorIo)?)
    }

    pub fn from_safetensors_bytes(data: &[u8]) -> Result<Archive> {
        let archive = SafeTensors::deserialize(data).map_err(format_error)?;
        archive
            .iter()
            .map(|(name, view)| {
                let dtype = match view.dtype() {
                    Dtype::BOOL | Dtype::U8 => DType::U8,
                    Dtype::U32 => DType::U32,
                    Dtype::I16 => DType::I16,
                    Dtype::I32 => DType::I32,
                    Dtype::I64 => DType::I64,
                    Dtype::F16 => DType::F16,
                    Dtype::BF16 => DType::BF16,
                    Dtype::F32 => DType::F32,
                    Dtype::F64 => DType::F64,
                    other => {
                        return Err(format_error(format!(
                            "unsupported SafeTensors dtype {other:?}"
                        )));
                    }
                };
                let x = decode(view.data(), view.shape().into(), dtype, false, false)?;
                Ok((
                    name.to_owned(),
                    if view.dtype() == Dtype::BOOL {
                        x.to_mask()?
                    } else {
                        x
                    },
                ))
            })
            .collect()
    }
}
