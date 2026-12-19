use std::collections::HashMap;
use std::path::{Path, PathBuf};

use arrow_buffer::Buffer;

use rivet_data::dataset::image_folder::{class_directories, image_paths_under};
use rivet_data::dataset::source::{Dataset, validate_indices};
use rivet_data::errors::{DataError, DataResult, invalid_argument};

use crate::sample::image::EncodedImageSample;

#[derive(Clone)]
pub struct ImageFolderSample {
    pub path: PathBuf,
    pub label: i64,
}

pub struct ImageFolderDatasetCore {
    root: PathBuf,
    samples: Vec<ImageFolderSample>,
    classes: Vec<String>,
    class_to_idx: HashMap<String, i64>,
}

impl ImageFolderDatasetCore {
    pub fn new(root: PathBuf) -> DataResult<Self> {
        if !root.is_dir() {
            return Err(invalid_argument(format!(
                "image folder root must be a directory: {}",
                root.display()
            )));
        }

        let classes = class_directories(&root)?;

        let class_to_idx = classes
            .iter()
            .enumerate()
            .map(|(index, class)| (class.clone(), index as i64))
            .collect::<HashMap<_, _>>();

        let mut samples = Vec::new();
        for class in &classes {
            let label = class_to_idx[class];
            let class_dir = root.join(class);
            let paths = image_paths_under(&class_dir)?;
            samples.extend(
                paths
                    .into_iter()
                    .map(|path| ImageFolderSample { path, label }),
            );
        }

        Ok(Self {
            root,
            samples,
            classes,
            class_to_idx,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    pub fn class_to_idx(&self) -> &HashMap<String, i64> {
        &self.class_to_idx
    }

    pub fn samples(&self) -> &[ImageFolderSample] {
        &self.samples
    }
}

impl Dataset for ImageFolderDatasetCore {
    type Item = EncodedImageSample;

    fn len(&self) -> usize {
        self.samples.len()
    }

    fn capabilities(&self) -> rivet_data::dataset::SourceCapabilities {
        rivet_data::dataset::SourceCapabilities {
            access_pattern: rivet_data::dataset::AccessPattern::RandomAccess,
            batched_reads: false,
            preferred_batch_size: None,
            zero_copy: false,
            parallel_reads: true,
            async_reads: false,
            read_device: Some("cpu"),
        }
    }

    fn get_many(&self, indices: &[usize]) -> DataResult<Vec<Self::Item>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        validate_indices(indices, self.len())?;
        indices.iter().map(|&index| self.get_one(index)).collect()
    }
}

impl ImageFolderDatasetCore {
    fn get_one(&self, index: usize) -> DataResult<EncodedImageSample> {
        let sample = self.samples.get(index).ok_or(DataError::IndexOutOfRange {
            index,
            len: self.samples.len(),
        })?;

        // The read is the one unavoidable materialization for plain files;
        // moving the Vec into a Buffer shares the allocation instead of
        // copying it again.
        Ok(EncodedImageSample {
            image: Buffer::from(std::fs::read(&sample.path)?),
            label: sample.label,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::datasets::filesystem::*;

    #[test]
    fn get_reads_file_bytes_into_buffer() {
        let root = std::env::temp_dir().join(format!(
            "rivet-imagefolder-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let class = root.join("class_a");
        std::fs::create_dir_all(&class).unwrap();

        let payload: Vec<u8> = (0..257u16).map(|value| (value % 251) as u8).collect();
        std::fs::write(class.join("1.png"), &payload).unwrap();

        let dataset = ImageFolderDatasetCore::new(root.clone()).unwrap();
        assert_eq!(dataset.len(), 1);
        let sample = dataset.get(0).unwrap();
        assert_eq!(sample.label, 0);
        assert_eq!(sample.image.as_slice(), payload.as_slice());

        std::fs::remove_dir_all(&root).ok();
    }
}
