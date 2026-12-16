/// Select which side of a matrix product contains the structured matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatrixSide {
    #[default]
    Left,
    Right,
}

/// Triangle is selected before applying the optional transpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TriangularOptions {
    pub upper: bool,
    pub unit_diagonal: bool,
    pub transpose: bool,
    pub side: MatrixSide,
}

impl Default for TriangularOptions {
    fn default() -> Self {
        Self {
            upper: false,
            unit_diagonal: false,
            transpose: false,
            side: MatrixSide::Left,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RankUpdate {
    One,
    Two,
    Gram,
    TwoK,
}

#[derive(Clone, Copy)]
pub(crate) struct RankOptions {
    pub kind: RankUpdate,
    pub transpose: bool,
    pub upper: bool,
    pub alpha: f64,
    pub beta: f64,
}
