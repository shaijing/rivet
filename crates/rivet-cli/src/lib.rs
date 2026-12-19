#![deny(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt::Write;
use std::path::PathBuf;

use anstyle::AnsiColor;
use clap::builder::Styles;
use clap::{Parser, Subcommand, ValueEnum};

use rivet_data::dataset::{
    self, DataFiles, DownloadFormat, DownloadOptions, PreparedFormat, TorchDatasetProvider,
};

mod catalog;

#[derive(Parser)]
#[command(
    name = "rivet",
    version,
    about = "Manage Rivet datasets.",
    styles = Styles::styled().literal(AnsiColor::Cyan.on_default().bold()),
)]
pub struct Cli {
    /// Control color in tables, help and diagnostics.
    #[arg(long, global = true, value_enum, default_value = "auto")]
    color: ColorMode,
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
        /// Return the local path for this prepared split.
        #[arg(long)]
        split: Option<String>,
        /// Require exactly one matching path across cache variants.
        #[arg(long)]
        unique: bool,
    },
    /// Show source metadata and local paths for a cached dataset.
    Info {
        /// Exact dataset name shown by rivet list.
        name: String,
        #[arg(long)]
        cache_dir: Option<PathBuf>,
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
        /// Print the cache entries that would be removed.
        #[arg(long)]
        dry_run: bool,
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
    pub fn from_args(
        args: impl IntoIterator<Item = OsString>,
        stdout_terminal: bool,
        stderr_terminal: bool,
    ) -> Result<Self, (i32, String)> {
        let args: Vec<_> = args.into_iter().collect();
        Self::try_parse_from(&args).map_err(|error| {
            // Clap exits early for help and parse errors, before returning global arguments.
            let color = color_in_args(&args);
            let terminal = if error.use_stderr() {
                stderr_terminal
            } else {
                stdout_terminal
            };
            let rendered = error.render();
            let output = if color.enabled(terminal) {
                rendered.ansi().to_string()
            } else {
                rendered.to_string()
            };
            (error.exit_code(), output)
        })
    }

    pub fn diagnostic(&self, error: impl std::fmt::Display, stderr_terminal: bool) -> String {
        if self.color.enabled(stderr_terminal) {
            let style = AnsiColor::Red.on_default();
            format!("{style}rivet:{style:#} {error}\n")
        } else {
            format!("rivet: {error}\n")
        }
    }

    /// Run the parsed command. Embedders may supply their torchvision integration.
    pub fn run(
        &self,
        torch: Option<&dyn TorchDatasetProvider>,
        stdout_terminal: bool,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        match &self.command {
            Command::List {
                cache_dir,
                json,
                all,
            } => {
                let entries = dataset::list_datasets(cache_root(cache_dir.clone())?)?;
                let rows =
                    catalog::rows(&entries, *all).map_err(anyhow::Error::into_boxed_dyn_error)?;
                if *json {
                    Ok(format!("{}\n", serde_json::to_string(&rows)?))
                } else {
                    Ok(catalog::table(&rows, self.color.enabled(stdout_terminal)))
                }
            }
            Command::Path {
                name,
                cache_dir,
                format,
                split,
                unique,
            } => {
                let entries = dataset::list_datasets(cache_root(cache_dir.clone())?)?;
                catalog::paths(&entries, name, *format, split.as_deref(), *unique)
                    .map_err(anyhow::Error::into_boxed_dyn_error)
            }
            Command::Info { name, cache_dir } => {
                let entries = dataset::list_datasets(cache_root(cache_dir.clone())?)?;
                catalog::info(&entries, name, self.color.enabled(stdout_terminal))
                    .map_err(anyhow::Error::into_boxed_dyn_error)
            }
            Command::Delete {
                name,
                cache_dir,
                format,
                dry_run,
            } => {
                let root = cache_root(cache_dir.clone())?;
                if *dry_run {
                    let mut output = String::new();
                    for path in dataset::dataset_deletion_paths(root, name, *format)? {
                        writeln!(output, "{}", path.display())?;
                    }
                    return Ok(output);
                }
                let count = dataset::delete_dataset(root, name, *format)?;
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
                    data_file.clone().map(DataFiles::File)
                } else {
                    let mut splits = BTreeMap::<_, Vec<_>>::new();
                    for (split, pattern) in split_file {
                        splits
                            .entry(split.clone())
                            .or_default()
                            .push(pattern.clone());
                    }
                    Some(DataFiles::Splits(splits))
                };
                let options = DownloadOptions {
                    cache_dir: cache_dir.clone().map(expand_cache_dir).transpose()?,
                    revision: revision.clone(),
                    offline: *offline,
                    refresh: *refresh,
                    sha256: sha256.clone(),
                    verify: *verify,
                    keep_archive: *no_extract,
                    format: *format,
                    data_files,
                    json_columns: (!json_column.is_empty()).then(|| json_column.clone()),
                };
                let path = dataset::download_dataset_with_torch(source, &options, torch)?;
                Ok(format!("{}\n", path.display()))
            }
        }
    }
}

#[derive(Clone, Copy, Default, ValueEnum)]
enum ColorMode {
    #[default]
    Auto,
    Always,
    Never,
}

impl ColorMode {
    fn enabled(self, is_terminal: bool) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => {
                is_terminal
                    && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty())
                    && std::env::var_os("TERM").as_deref() != Some(OsStr::new("dumb"))
            }
        }
    }
}

fn color_in_args(args: &[OsString]) -> ColorMode {
    let mut color = ColorMode::Auto;
    let mut args = args.iter().skip(1).take_while(|arg| *arg != "--");
    while let Some(arg) = args.next() {
        let value = if arg == "--color" {
            args.next().and_then(|value| value.to_str())
        } else {
            arg.to_str().and_then(|arg| arg.strip_prefix("--color="))
        };
        if let Some(value) = value.and_then(|value| ColorMode::from_str(value, false).ok()) {
            color = value;
        }
    }
    color
}
