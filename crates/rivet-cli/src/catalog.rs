use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use anstyle::{AnsiColor, Style};
use anyhow::{Context, Result, bail};
use comfy_table::{Cell, Table, TableComponent, presets::NOTHING};
use serde::Serialize;
use sha2::{Digest, Sha256};

use rivet_data::dataset::{DatasetEntry, DownloadFormat};

#[derive(Serialize)]
pub(crate) struct Row<'a> {
    name: &'a str,
    provider: Option<&'static str>,
    original: Option<&'a DatasetEntry>,
    prepared: Option<&'a DatasetEntry>,
    prepared_variants: Vec<&'a DatasetEntry>,
}

fn entry_order(entry: &DatasetEntry) -> (bool, std::cmp::Reverse<usize>, &std::path::Path) {
    (
        !entry.formats.iter().any(|f| f == "arrow-ipc-file"),
        std::cmp::Reverse(entry.splits.len()),
        &entry.path,
    )
}

impl<'a> Row<'a> {
    fn new(
        original: Option<&'a DatasetEntry>,
        mut variants: Vec<&'a DatasetEntry>,
    ) -> Result<Self> {
        variants.sort_by(|a, b| entry_order(a).cmp(&entry_order(b)));
        let prepared = variants.first().copied();
        let entry = original
            .or(prepared)
            .context("cache row has no dataset entries")?;
        Ok(Self {
            name: &entry.name,
            provider: entry.provider,
            original,
            prepared,
            prepared_variants: variants,
        })
    }

    fn order(&self) -> impl Ord + '_ {
        (
            self.name,
            !(self.original.is_some() && self.prepared.is_some()),
            self.prepared.is_none(),
            self.prepared.map(entry_order),
            self.original.or(self.prepared).map(|entry| &entry.path),
        )
    }
}

pub(crate) fn rows(entries: &[DatasetEntry], all: bool) -> Result<Vec<Row<'_>>> {
    let originals: BTreeMap<_, _> = entries
        .iter()
        .filter(|entry| entry.kind == "download")
        .map(|entry| (&entry.path, entry))
        .collect();
    let mut variants: BTreeMap<_, Vec<_>> = originals.keys().map(|&path| (path, vec![])).collect();
    let mut rows = Vec::new();
    for prepared in entries.iter().filter(|entry| entry.kind != "download") {
        if let Some(linked) = prepared
            .raw_path
            .as_ref()
            .and_then(|path| variants.get_mut(path))
        {
            linked.push(prepared);
        } else {
            rows.push(Row::new(None, vec![prepared])?);
        }
    }
    for (path, linked) in variants {
        let original = originals
            .get(path)
            .copied()
            .context("missing original cache entry")?;
        rows.push(Row::new(Some(original), linked)?);
    }
    rows.sort_by(|a, b| a.order().cmp(&b.order()));

    if !all {
        let default_torch_key = hex::encode(Sha256::digest(b"{}"));
        let priority = |entry: &&DatasetEntry| {
            let nondefault_torch = entry.provider == Some("torch")
                && entry.path.parent().and_then(|p| p.file_name())
                    != Some(std::ffi::OsStr::new(&default_torch_key));
            (nondefault_torch, !entry.path.is_dir())
        };
        let mut preferred = BTreeMap::new();
        let mut originals: Vec<_> = originals.into_values().collect();
        originals.sort_by(|a, b| (priority(a), &a.path).cmp(&(priority(b), &b.path)));
        for entry in originals {
            preferred.entry(entry.name.as_str()).or_insert(entry);
        }
        rows.dedup_by_key(|row| row.name);
        for row in &mut rows {
            if row.original.is_none() || row.prepared.is_none() {
                row.original = preferred.get(row.name).copied();
                row.provider = row
                    .original
                    .or(row.prepared)
                    .and_then(|entry| entry.provider);
            }
        }
    }
    Ok(rows)
}

pub(crate) fn paths(
    entries: &[DatasetEntry],
    name: &str,
    format: Option<DownloadFormat>,
    split: Option<&str>,
    unique: bool,
) -> Result<String> {
    if split.is_some() && format == Some(DownloadFormat::Raw) {
        bail!("--split requires a prepared dataset");
    }
    let candidates = rows(entries, true)?.into_iter().flat_map(|row| {
        let display_name = row.name;
        row.prepared_variants
            .into_iter()
            .chain(row.original)
            .filter(move |entry| display_name == name || entry.name == name)
    });
    let mut paths = BTreeSet::new();
    if split.is_none() && format.is_none() && !unique {
        // Keep the default selection in sync with the compact list.
        paths.extend(
            rows(entries, false)?
                .into_iter()
                .find(|row| row.name == name)
                .and_then(|row| row.prepared.or(row.original))
                .map(|entry| entry.path.clone()),
        );
    } else {
        for entry in candidates {
            let matches_format = match format {
                None => true,
                Some(DownloadFormat::Raw) => entry.kind == "download",
                Some(format) => format.prepared().is_some_and(|format| {
                    entry.kind != "download"
                        && entry.formats.iter().any(|value| value == format.as_str())
                }),
            };
            if !matches_format {
                continue;
            }
            let path = match split {
                Some(split) if entry.splits.iter().any(|name| name == split) => entry
                    .split_paths(format.and_then(DownloadFormat::prepared))?
                    .remove(split),
                Some(_) => None,
                None => Some(entry.path.clone()),
            };
            if let Some(path) = path {
                paths.insert(path);
                if !unique && format.is_none() {
                    break;
                }
            }
        }
    }
    if paths.is_empty() {
        let split = split.map_or_else(String::new, |split| format!(" with split {split:?}"));
        bail!("no matching cached dataset for {name:?}{split}");
    }
    if unique && paths.len() != 1 {
        bail!(
            "expected one cached path for {name:?}, found {}",
            paths.len()
        );
    }
    let mut output = String::new();
    for path in paths {
        writeln!(output, "{}", path.display())?;
    }
    Ok(output)
}

pub(crate) fn info(entries: &[DatasetEntry], name: &str, color: bool) -> Result<String> {
    let [heading, label, original_label, prepared_label] = if color {
        [
            AnsiColor::Cyan.on_default().bold(),
            Style::new().bold(),
            AnsiColor::Yellow.on_default(),
            AnsiColor::Green.on_default(),
        ]
    } else {
        [Style::new(); 4]
    };
    let rows = rows(entries, true)?;
    let mut output = String::new();
    for row in rows.into_iter().filter(|row| row.name == name) {
        if !output.is_empty() {
            output.push('\n');
        }
        writeln!(output, "{heading}Dataset: {}{heading:#}", row.name)?;
        if let Some(original) = row.original {
            if let Some(provider) = original.provider {
                writeln!(output, "{label}Provider:{label:#} {provider}")?;
            }
            if let Some(source) = &original.source {
                writeln!(output, "{label}Source:{label:#} {source}")?;
            }
            if let Some(revision) = &original.revision {
                writeln!(output, "{label}Revision:{label:#} {revision}")?;
            }
            writeln!(
                output,
                "{original_label}Original ({}):{original_label:#} {}",
                original.formats.join(", "),
                original.path.display()
            )?;
            if let Some(archive) = &original.original_path {
                writeln!(output, "{label}Archive:{label:#} {}", archive.display())?;
            }
        }
        for entry in row.prepared_variants {
            writeln!(
                output,
                "{prepared_label}Prepared ({}):{prepared_label:#} {}",
                entry.formats.join(", "),
                entry.path.display()
            )?;
            for (split, path) in entry.split_paths(None)? {
                writeln!(output, "  {label}{split}:{label:#} {}", path.display())?;
            }
        }
    }
    if output.is_empty() {
        bail!("no matching cached dataset for {name:?}");
    }
    Ok(output)
}

const HEADERS: [&str; 5] = [
    "NAME",
    "PROVIDER",
    "ORIGINAL FORMAT",
    "PREPARED FORMATS",
    "SPLITS",
];

pub(crate) fn table(rows: &[Row<'_>], color: bool) -> String {
    if rows.is_empty() {
        return "No cached datasets found.\n".into();
    }
    let prepared_values = |row: &Row<'_>, field: fn(&DatasetEntry) -> &Vec<String>| {
        let values: BTreeSet<_> = row
            .prepared_variants
            .iter()
            .flat_map(|entry| field(entry).iter().map(String::as_str))
            .collect();
        if values.is_empty() {
            "-".into()
        } else {
            values.into_iter().collect::<Vec<_>>().join(", ")
        }
    };
    let styled = |value: &str, style: Style| {
        if color {
            Cell::new(format!("{style}{value}{style:#}"))
        } else {
            Cell::new(value)
        }
    };
    let mut table = Table::new();
    table
        .load_preset(NOTHING)
        .set_style(TableComponent::HeaderLines, '-')
        .set_header(HEADERS.map(|heading| styled(heading, Style::new().bold())));
    for row in rows {
        let original = row
            .original
            .map_or_else(|| "-".into(), |entry| entry.formats.join(", "));
        let prepared = prepared_values(row, |entry| &entry.formats);
        table.add_row([
            Cell::new(row.name),
            Cell::new(row.provider.unwrap_or("-")),
            styled(&original, AnsiColor::Yellow.on_default()),
            styled(&prepared, AnsiColor::Green.on_default()),
            Cell::new(prepared_values(row, |entry| &entry.splits)),
        ]);
    }
    format!("{}\n", table.trim_fmt())
}

#[cfg(test)]
mod tests {
    use crate::catalog::*;

    #[test]
    fn table_aligns_wide_dataset_names() {
        let rows = ["data", "数据"].map(|name| Row {
            name,
            provider: Some("http"),
            original: None,
            prepared: None,
            prepared_variants: Vec::new(),
        });
        let output = table(&rows, false);
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[2], lines[3].replace("数据", "data"));
        assert!(!output.contains('\x1b'));
    }
}
