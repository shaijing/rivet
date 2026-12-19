//! Descriptors used to select image kernels and execution lanes.

use std::collections::BTreeSet;
use std::{fmt, sync::Arc};

/// Identifies the domain of a stage in placement diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DomainId(u16);

impl DomainId {
    pub const fn new(id: u16) -> Self {
        Self(id)
    }

    pub const fn index(self) -> u16 {
        self.0
    }
}

/// Device selected by an explicit logical boundary. This contains only stable
/// planning data; runtime device/context/queue handles are resolved later.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceTarget {
    pub class: DeviceClass,
    pub ordinal: usize,
}

impl DeviceTarget {
    pub fn new(class: DeviceClass, ordinal: usize) -> Self {
        Self { class, ordinal }
    }

    pub fn metal(ordinal: usize) -> Self {
        Self::new(DeviceClass::Metal, ordinal)
    }
}

/// Fixed semantic boundary from the host region into an accelerator region.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceCut {
    pub target: DeviceTarget,
}

impl DeviceCut {
    pub fn new(target: DeviceTarget) -> Self {
        Self { target }
    }
}

/// Stable arena index. IDs are local to the plan that created them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

impl NodeId {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Source,
    Index,
    Op,
    Batch,
    Cache,
    DeviceCut,
    Sink,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelClass {
    Source,
    Sample,
    Batch,
    Fused,
    Sink,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelRequirements {
    pub input_representation: Option<Representation>,
    pub input_dtype: Option<DataType>,
    pub input_axis_order: Option<AxisOrder>,
    pub input_granularity: Option<ValueGranularity>,
    pub input_contiguity: Option<Contiguity>,
    pub input_residency: Option<Residency>,
    pub input_mutability: Option<Mutability>,
    pub input_stage: Option<OperatorStage>,
    pub output_representation: Option<Representation>,
    pub output_contiguity: Option<Contiguity>,
    pub output_residency: Option<Residency>,
    pub output_mutability: Option<Mutability>,
    pub output_stage: Option<OperatorStage>,
    pub output_dtype: Option<DataType>,
    pub output_axis_order: Option<AxisOrder>,
    pub output_granularity: Option<ValueGranularity>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CostEstimate {
    /// Estimated aggregate traffic for each memory domain.
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub host_bytes_read: u64,
    pub host_bytes_written: u64,
    pub device_bytes_read: u64,
    pub device_bytes_written: u64,
    pub transfer_bytes: u64,
    pub temporary_bytes: u64,
    pub allocation_count: u32,
    pub launch_count: u32,
    pub synchronization_count: u32,
    pub compute_score: f64,
    pub transfer_score: f64,
    pub total_score: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceDescriptor {
    pub class: DeviceClass,
    pub ordinal: usize,
    pub memory_bytes: Option<u64>,
    pub async_copy: bool,
    pub supported_kernels: KernelSet,
}

/// Stable backend-independent identity for a device. Runtime handles and
/// stream identities are resolved after placement.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DeviceLocation {
    Cpu,
    Accelerator { class: DeviceClass, ordinal: usize },
}

impl DeviceDescriptor {
    pub fn new(
        class: DeviceClass,
        ordinal: usize,
        memory_bytes: Option<u64>,
        async_copy: bool,
        supported_kernels: KernelSet,
    ) -> Self {
        Self {
            class,
            ordinal,
            memory_bytes,
            async_copy,
            supported_kernels,
        }
    }

    pub fn location(&self) -> DeviceLocation {
        if self.class == DeviceClass::Cpu {
            DeviceLocation::Cpu
        } else {
            DeviceLocation::Accelerator {
                class: self.class.clone(),
                ordinal: self.ordinal,
            }
        }
    }
}

/// Kernel names implemented by one concrete device. An empty set means that
/// the descriptor does not restrict kernels beyond the registered class
/// capabilities.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelSet(BTreeSet<String>);

impl KernelSet {
    pub fn new<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self(names.into_iter().map(Into::into).collect())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.0.contains(name)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }
}

impl FromIterator<String> for KernelSet {
    fn from_iter<T: IntoIterator<Item = String>>(iter: T) -> Self {
        Self::new(iter)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MachineProfile {
    pub cpu_threads: usize,
    /// Available device classes. CPU is always considered as the fallback
    /// implementation; this list primarily opts accelerator classes in.
    pub available_devices: Vec<DeviceClass>,
    /// Optional concrete accelerator inventory. Accelerator classes and
    /// ordinals are selected from this list; CPU remains available whenever it
    /// appears in `available_devices`, even without a concrete descriptor.
    pub devices: Vec<DeviceDescriptor>,
    pub host_to_device_bytes_per_sec: u64,
    pub device_to_host_bytes_per_sec: u64,
    pub kernel_launch_seconds: f64,
    pub synchronization_seconds: f64,
    pub host_to_device_latency_seconds: f64,
    pub device_to_host_latency_seconds: f64,
    pub device_to_device_latency_seconds: f64,
    pub allocation_latency_seconds: f64,
    pub host_memory_bytes_per_sec: u64,
    pub device_memory_bytes_per_sec: u64,
    pub device_to_device_bytes_per_sec: u64,
    pub cpu_compute_ops_per_sec: f64,
    pub device_compute_ops_per_sec: f64,
    /// Conservative byte estimate used when shape or dtype is unknown.
    pub unknown_value_bytes: u64,
    pub preferred_sink_device: Option<DeviceClass>,
}

impl Default for MachineProfile {
    fn default() -> Self {
        Self {
            cpu_threads: 1,
            available_devices: vec![DeviceClass::Cpu],
            devices: Vec::new(),
            host_to_device_bytes_per_sec: 12_000_000_000,
            device_to_host_bytes_per_sec: 12_000_000_000,
            kernel_launch_seconds: 0.000_01,
            synchronization_seconds: 0.000_01,
            host_to_device_latency_seconds: 0.000_02,
            device_to_host_latency_seconds: 0.000_02,
            device_to_device_latency_seconds: 0.000_01,
            allocation_latency_seconds: 0.000_001,
            host_memory_bytes_per_sec: 50_000_000_000,
            device_memory_bytes_per_sec: 700_000_000_000,
            device_to_device_bytes_per_sec: 100_000_000_000,
            cpu_compute_ops_per_sec: 100_000_000_000.0,
            device_compute_ops_per_sec: 10_000_000_000_000.0,
            unknown_value_bytes: 1_048_576,
            preferred_sink_device: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelRejectionReason {
    DeviceUnavailable,
    ValueProperties,
    OutputContiguity,
    SinkDevice,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelRejection {
    pub kernel: String,
    pub device: DeviceClass,
    pub reason: KernelRejectionReason,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlacementCandidate {
    pub node: NodeId,
    pub kernel: String,
    pub device: DeviceClass,
    /// Concrete device selected when the machine profile provides inventory.
    /// `None` means only a device class was available to the planner.
    pub location: Option<DeviceLocation>,
    pub class: KernelClass,
    pub requirements: KernelRequirements,
    pub parallelism: usize,
    pub cost: CostEstimate,
    pub alternatives: Vec<String>,
    pub rejected: Vec<KernelRejection>,
    pub fusion_tags: Vec<String>,
    pub alignment_bytes: usize,
    pub contiguity: Contiguity,
}

/// Opaque domain-specific value properties carried alongside common planning
/// facts. Implementations stay in their domain crate so adding a new domain
/// never requires extending a central property enum.
pub trait DomainProperties: std::any::Any + fmt::Debug + Send + Sync {
    fn domain_id(&self) -> DomainId;
    fn as_any(&self) -> &dyn std::any::Any;
    fn equals(&self, other: &dyn DomainProperties) -> bool;
}

/// Convenient type-erased wrapper for a domain's own comparable property type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainPropertiesValue<T> {
    domain_id: DomainId,
    value: T,
}

impl<T> DomainPropertiesValue<T> {
    pub fn new(domain_id: DomainId, value: T) -> Self {
        Self { domain_id, value }
    }

    pub fn value(&self) -> &T {
        &self.value
    }
}

impl<T> DomainProperties for DomainPropertiesValue<T>
where
    T: std::any::Any + fmt::Debug + PartialEq + Eq + Send + Sync,
{
    fn domain_id(&self) -> DomainId {
        self.domain_id
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn equals(&self, other: &dyn DomainProperties) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self == other)
    }
}

/// Semantic representation carried by a pipeline edge.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Representation {
    EncodedImage,
    Image,
    Tensor,
    Bytes,
    Scalar,
    Other(Arc<str>),
}

/// Backend-independent scalar element type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    BF16,
    F16,
    F32,
    F64,
    Bool,
    Other(Arc<str>),
}

/// A dimension whose extent may be known only after reading a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShapeDim {
    Known(usize),
    Dynamic,
}

/// Shape can be unknown by rank, or known-rank with dynamic dimensions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ValueShape(pub Vec<ShapeDim>);

impl ValueShape {
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    pub fn dims(&self) -> &[ShapeDim] {
        &self.0
    }
}

/// Semantic axis labels; independent from physical contiguity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AxisOrder {
    Hwc,
    Chw,
    Nhwc,
    Nchw,
    Other(Arc<[Arc<str>]>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Contiguity {
    Contiguous,
    Strided,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DeviceClass {
    Cpu,
    Metal,
    Other(Arc<str>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Residency {
    Host,
    Device(DeviceClass),
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mutability {
    Immutable,
    Mutable,
    Unknown,
}

/// Value granularity at this point in a logical pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueGranularity {
    Sample,
    Batch,
    Stream,
    Unknown,
}

/// Coarse logical execution barrier, kept separate from value granularity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperatorStage {
    Source,
    Sample,
    Batch,
}

/// Execution granularity and sample-stage work for a data operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperatorProperties {
    pub stage: OperatorStage,
    pub sample_stage_has_work: bool,
}

/// Properties inferred for a logical value. `None` means unknown.
#[derive(Clone, Default)]
pub struct ValueProperties {
    pub representation: Option<Representation>,
    pub dtype: Option<DataType>,
    pub shape: Option<ValueShape>,
    pub axis_order: Option<AxisOrder>,
    pub contiguity: Option<Contiguity>,
    pub residency: Option<Residency>,
    pub granularity: Option<ValueGranularity>,
    pub mutability: Option<Mutability>,
    pub operator: Option<OperatorProperties>,
    pub domain: Option<Arc<dyn DomainProperties>>,
}

impl fmt::Debug for ValueProperties {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValueProperties")
            .field("representation", &self.representation)
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("axis_order", &self.axis_order)
            .field("contiguity", &self.contiguity)
            .field("residency", &self.residency)
            .field("granularity", &self.granularity)
            .field("mutability", &self.mutability)
            .field("operator", &self.operator)
            .field("domain", &self.domain)
            .finish()
    }
}

impl PartialEq for ValueProperties {
    fn eq(&self, other: &Self) -> bool {
        self.representation == other.representation
            && self.dtype == other.dtype
            && self.shape == other.shape
            && self.axis_order == other.axis_order
            && self.contiguity == other.contiguity
            && self.residency == other.residency
            && self.granularity == other.granularity
            && self.mutability == other.mutability
            && self.operator == other.operator
            && match (&self.domain, &other.domain) {
                (None, None) => true,
                (Some(lhs), Some(rhs)) => lhs.domain_id() == rhs.domain_id() && lhs.equals(&**rhs),
                _ => false,
            }
    }
}

impl Eq for ValueProperties {}

impl ValueProperties {
    pub fn unknown() -> Self {
        Self::default()
    }

    pub fn with_shape(mut self, dims: impl IntoIterator<Item = ShapeDim>) -> Self {
        self.shape = Some(ValueShape(dims.into_iter().collect()));
        self
    }

    pub fn with_domain(mut self, properties: impl DomainProperties + 'static) -> Self {
        self.domain = Some(Arc::new(properties));
        self
    }

    pub fn domain_as<T: std::any::Any>(&self) -> Option<&T> {
        self.domain.as_ref()?.as_any().downcast_ref()
    }
}

impl fmt::Display for ValueGranularity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Sample => "sample",
            Self::Batch => "batch",
            Self::Stream => "stream",
            Self::Unknown => "unknown",
        })
    }
}
