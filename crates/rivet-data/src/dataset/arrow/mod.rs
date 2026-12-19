//! Arrow IPC backend types.
//!
//! These types are intentionally kept under the Arrow namespace. They are
//! storage adapters, not modality-neutral dataset abstractions.

mod mmap;
mod row;
mod table;

pub use crate::dataset::arrow::row::ArrowRow;
pub use crate::dataset::arrow::table::{ArrowRowGroup, MmapArrowTable, RequestedRow};
