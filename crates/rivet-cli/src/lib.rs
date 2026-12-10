mod catalog;

use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use rivet_data::dataset::{
    self, DataFiles, DownloadFormat, DownloadOptions, PreparedFormat, TorchDatasetProvider,
};

#[derive(Parser)]
#[command(name = "rivet", version, about = "Manage Rivet datasets.")]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List cached datasets.
    List {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long, help = "Emit JSON")]
        json: bool,
        #[arg(long, help = "Show every original download variant")]
        all: bool,
    },
    /// Print local paths for a cached dataset.
    Path {
        /// Exact dataset name shown by rivet list.
        name: String,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Select a format. By default, prefer the prepared dataset shown by rivet list.
        #[arg(long)]
        format: Option<DownloadFormat>,
    },
    /// Download or convert a dataset.
    Download {
        /// hf:, git:, github:, torch:, http(s)://, file://, or s3:// source.
        source: String,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Git or Hugging Face revision.
        #[arg(long)]
        revision: Option<String>,
        /// Resolve the remote version again.
        #[arg(long)]
        refresh: bool,
        /// Expected SHA-256 of the HTTP response.
        #[arg(long)]
        sha256: Option<String>,
        /// Verify a cached HTTP response.
        #[arg(long)]
        verify: bool,
        /// Use cached files only.
        #[arg(long)]
        offline: bool,
        #[arg(long, default_value = "raw")]
        format: DownloadFormat,
        /// Skip HTTP archive extraction.
        #[arg(long)]
        no_extract: bool,
        /// Select a file relative to the download.
        #[arg(long, conflicts_with = "split_file")]
        data_file: Option<String>,
        /// Select files for a prepared split (repeatable).
        #[arg(long, value_name = "SPLIT=GLOB", value_parser = split_file)]
        split_file: Vec<(String, String)>,
        /// Name a positional JSON column (repeatable).
        #[arg(long)]
        json_column: Vec<String>,
    },
    /// Delete cached datasets by name.
    Delete {
        /// Exact dataset name shown by rivet list.
        name: String,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Delete preparations in this format only.
        #[arg(long)]
        format: Option<PreparedFormat>,
    },
}

fn split_file(value: &str) -> Result<(String, String), &'static str> {
    value
        .split_once('=')
        .filter(|(split, pattern)| !split.is_empty() && !pattern.is_empty())
        .map(|(split, pattern)| (split.to_owned(), pattern.to_owned()))
        .ok_or("expected SPLIT=GLOB")
}

fn expand_cache_dir(path: PathBuf) -> std::io::Result<PathBuf> {
    if let Ok(suffix) = path.strip_prefix("~") {
        let home = dirs::home_dir()
            .ok_or_else(|| std::io::Error::other("cannot determine home directory"))?;
        return Ok(home.join(suffix));
    }
    Ok(path)
}

fn cache_root(path: Option<PathBuf>) -> Result<PathBuf, rivet_data::DataError> {
    match path {
        Some(path) => Ok(expand_cache_dir(path)?),
        None => dataset::dataset_cache_dir(),
    }
}

impl Cli {
    /// Parse command arguments, including the program name.
    pub fn from_args(args: Vec<String>) -> Result<Self, (i32, String)> {
        Self::try_parse_from(args).map_err(|error| (error.exit_code(), error.to_string()))
    }

    /// Run the parsed command. Embedders may supply their torchvision integration.
    pub fn run(
        self,
        torch: Option<&dyn TorchDatasetProvider>,
        color: bool,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        match self.command {
            Command::List {
                cache_dir,
                json,
                all,
            } => {
                let entries = dataset::list_datasets(cache_root(cache_dir)?)?;
                let rows = catalog::rows(&entries, all);
                if json {
                    Ok(format!("{}\n", serde_json::to_string(&rows)?))
                } else {
                    Ok(catalog::table(&rows, color))
                }
            }
            Command::Path {
                name,
                cache_dir,
                format,
            } => {
                let entries = dataset::list_datasets(cache_root(cache_dir)?)?;
                catalog::paths(&entries, &name, format)
            }
            Command::Delete {
                name,
                cache_dir,
                format,
            } => {
                let count = dataset::delete_dataset(cache_root(cache_dir)?, &name, format)?;
                let noun = if count == 1 { "entry" } else { "entries" };
                Ok(format!("Deleted {count} cache {noun} for {name}.\n"))
            }
            Command::Download {
                source,
                cache_dir,
                revision,
                refresh,
                sha256,
                verify,
                offline,
                format,
                no_extract,
                data_file,
                split_file,
                json_column,
            } => {
                let data_files = if split_file.is_empty() {
                    data_file.map(DataFiles::File)
                } else {
                    let mut splits = BTreeMap::<_, Vec<_>>::new();
                    for (split, pattern) in split_file {
                        splits.entry(split).or_default().push(pattern);
                    }
                    Some(DataFiles::Splits(splits))
                };
                let options = DownloadOptions {
                    cache_dir: cache_dir.map(expand_cache_dir).transpose()?,
                    revision,
                    offline,
                    refresh,
                    sha256,
                    verify,
                    keep_archive: no_extract,
                    format,
                    data_files,
                    json_columns: (!json_column.is_empty()).then_some(json_column),
                };
                let path = dataset::download_dataset_with_torch(&source, &options, torch)?;
                Ok(format!("{}\n", path.display()))
            }
        }
    }
}

pub fn use_color(is_terminal: bool) -> bool {
    is_terminal
        && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty())
        && std::env::var_os("TERM").as_deref() != Some(std::ffi::OsStr::new("dumb"))
}
