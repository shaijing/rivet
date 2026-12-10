use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use comfy_table::{Attribute, Cell, Color, Table, TableComponent, presets::NOTHING};
use rivet_data::dataset::{DatasetEntry, DownloadFormat};
use serde::Serialize;
use sha2::{Digest, Sha256};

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
    fn new(original: Option<&'a DatasetEntry>, mut variants: Vec<&'a DatasetEntry>) -> Self {
        variants.sort_by(|a, b| entry_order(a).cmp(&entry_order(b)));
        let prepared = variants.first().copied();
        let entry = original
            .or(prepared)
            .expect("cache row has at least one entry");
        Self {
            name: &entry.name,
            provider: entry.provider,
            original,
            prepared,
            prepared_variants: variants,
        }
    }

    fn order(&self) -> impl Ord + '_ {
        (
            self.name,
            !(self.original.is_some() && self.prepared.is_some()),
            self.prepared.is_none(),
            self.prepared.map(entry_order),
            &self.original.or(self.prepared).unwrap().path,
        )
    }
}

pub(crate) fn rows(entries: &[DatasetEntry], all: bool) -> Vec<Row<'_>> {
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
            rows.push(Row::new(None, vec![prepared]));
        }
    }
    rows.extend(
        variants
            .into_iter()
            .map(|(path, linked)| Row::new(Some(originals[path]), linked)),
    );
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
    rows
}

pub(crate) fn paths(
    entries: &[DatasetEntry],
    name: &str,
    format: Option<DownloadFormat>,
) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let paths: BTreeSet<_> = match format {
        None => rows(entries, false)
            .into_iter()
            .find(|row| row.name == name)
            .and_then(|row| row.prepared.or(row.original))
            .map(|entry| &entry.path)
            .into_iter()
            .collect(),
        Some(format) => entries
            .iter()
            .filter(|entry| entry.name == name)
            .filter(|entry| match format.prepared() {
                None => entry.kind == "download",
                Some(format) => {
                    entry.kind != "download"
                        && entry.formats.iter().any(|value| value == format.as_str())
                }
            })
            .map(|entry| &entry.path)
            .collect(),
    };
    if paths.is_empty() {
        return Err(format!("no matching cached dataset for {name:?}").into());
    }
    let mut output = String::new();
    for path in paths {
        writeln!(output, "{}", path.display())?;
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
    let mut table = Table::new();
    table
        .load_preset(NOTHING)
        .set_style(TableComponent::HeaderLines, '-')
        .set_header(HEADERS.map(|heading| {
            let cell = Cell::new(heading);
            if color {
                cell.add_attribute(Attribute::Bold)
            } else {
                cell
            }
        }));
    if color {
        table.enforce_styling();
    }
    for row in rows {
        let original = Cell::new(
            row.original
                .map_or_else(|| "-".into(), |entry| entry.formats.join(", ")),
        );
        let prepared = Cell::new(prepared_values(row, |entry| &entry.formats));
        let (original, prepared) = if color {
            (original.fg(Color::Yellow), prepared.fg(Color::Green))
        } else {
            (original, prepared)
        };
        table.add_row([
            Cell::new(row.name),
            Cell::new(row.provider.unwrap_or("-")),
            original,
            prepared,
            Cell::new(prepared_values(row, |entry| &entry.splits)),
        ]);
    }
    format!("{}\n", table.trim_fmt())
}

#[cfg(test)]
mod tests {
    use super::*;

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
