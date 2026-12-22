//! Headless wgpu resources. Python owns the simulation clock and public delivery policy.
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};
use std::sync::{Arc, Mutex};
use wgpu as g;
mod external;
mod raster;
mod tensor;

fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}
fn check(ok: bool, message: &str) -> PyResult<()> {
    if !ok {
        return Err(PyValueError::new_err(message.to_owned()));
    }
    Ok(())
}
fn wait(d: &g::Device) -> PyResult<()> {
    d.poll(g::PollType::wait_indefinitely()).map_err(error)?;
    Ok(())
}

#[pyclass(frozen)]
struct Buffer {
    raw: g::Buffer,
    dev: g::Device,
    queue: g::Queue,
    #[pyo3(get)]
    size: u64,
    #[pyo3(get)]
    allocation: u64,
    share: Option<external::Export>,
    staging: Arc<Mutex<Option<g::Buffer>>>,
}

#[pymethods]
impl Buffer {
    fn export(&self) -> PyResult<u64> {
        self.share
            .as_ref()
            .ok_or_else(|| error("Allocation is private."))?
            .handle()
    }
    #[pyo3(signature = (offset=0, size=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        offset: u64,
        size: Option<u64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        // Align the transfer, never the visible result. Adjacent rows can be other worlds.
        let available = self.size.saturating_sub(offset);
        let size = size.unwrap_or(available);
        check(size > 0 && size <= available, "Invalid buffer range.")?;
        let start = offset & !3;
        let skip = (offset - start) as usize;
        let bytes = (offset - start + size).next_multiple_of(4);
        let cached = self.staging.lock().map_err(error)?.take();
        let dst = cached.filter(|b| b.size() >= bytes).unwrap_or_else(|| {
            self.dev.create_buffer(&g::BufferDescriptor {
                label: Some("Host copy"),
                size: bytes,
                usage: g::BufferUsages::MAP_READ | g::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut e = self.dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&self.raw, start, &dst, 0, bytes);
        self.queue.submit([e.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        dst.slice(..bytes).map_async(g::MapMode::Read, move |v| {
            let _ = tx.send(v);
        });
        // A host preview worker must not hold the GIL during the device fence.
        py.detach(move || {
            wait(&self.dev)?;
            rx.recv().map_err(error)?.map_err(error)
        })?;
        let b = PyBytes::new(
            py,
            &dst.slice(..bytes).get_mapped_range()[skip..skip + size as usize],
        );
        dst.unmap();
        *self.staging.lock().map_err(error)? = Some(dst);
        Ok(b)
    }
    fn upload(&self, data: &[u8]) -> PyResult<()> {
        check(data.len() as u64 == self.size, "Invalid upload length.")?;
        if self.size == self.raw.size() {
            self.queue.write_buffer(&self.raw, 0, data);
        } else {
            let mut v = data.to_vec();
            v.resize(self.raw.size() as usize, 0);
            self.queue.write_buffer(&self.raw, 0, &v);
        }
        self.queue.submit([]);
        if self.share.is_some() {
            wait(&self.dev)?;
        }
        Ok(())
    }
}

#[pyclass]
struct Context {
    dev: g::Device,
    queue: g::Queue,
    staging: Arc<Mutex<Option<g::Buffer>>>,
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    driver: String,
    #[pyo3(get)]
    backend: String,
    #[pyo3(get)]
    multiview: bool,
    #[pyo3(get)]
    external: bool,
    #[pyo3(get)]
    uuid: Vec<u8>,
    #[pyo3(get)]
    local_heap_bytes: Option<u64>,
}

impl Context {
    fn alloc(&self, size: u64, shared: bool) -> PyResult<Buffer> {
        let bytes = size.next_multiple_of(4);
        check(
            size > 0 && bytes <= self.dev.limits().max_storage_buffer_binding_size as u64,
            "Buffer exceeds device limits.",
        )?;
        let desc = g::BufferDescriptor {
            label: Some("Sensor storage"),
            size: bytes,
            usage: g::BufferUsages::STORAGE | g::BufferUsages::COPY_DST | g::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        };
        let (raw, share, allocation) = if shared {
            check(
                self.external,
                "Shared buffers require Vulkan external memory.",
            )?;
            let (buf, e, n) = external::allocate(&self.dev, &desc)?;
            (buf, Some(e), n)
        } else {
            (self.dev.create_buffer(&desc), None, bytes)
        };
        Ok(Buffer {
            raw,
            share,
            staging: self.staging.clone(),
            allocation,
            size,
            dev: self.dev.clone(),
            queue: self.queue.clone(),
        })
    }
}

#[pymethods]
impl Context {
    #[new]
    #[pyo3(signature=(adapter_name=""))]
    fn new(adapter_name: &str) -> PyResult<Self> {
        let backends = g::Backends::VULKAN | g::Backends::DX12 | g::Backends::METAL;
        let instance = g::Instance::new(&g::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let mut list = instance.enumerate_adapters(backends);
        list.retain(|a| {
            let info = a.get_info();
            matches!(
                info.device_type,
                g::DeviceType::IntegratedGpu
                    | g::DeviceType::DiscreteGpu
                    | g::DeviceType::VirtualGpu
            ) && info
                .name
                .to_lowercase()
                .contains(&adapter_name.to_lowercase())
        });
        list.sort_by_key(|a| {
            let i = a.get_info();
            (
                i.device_type != g::DeviceType::DiscreteGpu,
                i.backend != g::Backend::Vulkan,
            )
        });
        let a = list
            .into_iter()
            .next()
            .ok_or_else(|| error("No matching hardware GPU adapter."))?;
        let info = a.get_info();
        let features = a.features() & g::Features::MULTIVIEW;
        let multiview = features.contains(g::Features::MULTIVIEW);
        let mut limits = g::Limits::default().using_resolution(a.limits());
        limits.max_storage_buffer_binding_size =
            a.limits().max_storage_buffer_binding_size.min(512 << 20);
        limits.max_buffer_size = a.limits().max_buffer_size.min(1 << 30);
        let desc = g::DeviceDescriptor {
            label: Some("OpenSentia"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        };
        let (dev, queue, external, uuid) = external::open(&a, &desc)?;
        Ok(Self {
            dev,
            queue,
            staging: Arc::default(),
            external,
            uuid,
            name: info.name,
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .to_string(),
            multiview,
            backend: format!("{:?}", info.backend).to_lowercase(),
            local_heap_bytes: external::local_heap(&a),
        })
    }
    fn image_limits(&self) -> (u32, u32, u32, u64) {
        let l = self.dev.limits();
        (
            l.max_texture_dimension_2d,
            l.max_texture_array_layers,
            l.max_storage_buffer_binding_size,
            l.max_buffer_size,
        )
    }
    fn buffer(&self, size: u64, shared: bool) -> PyResult<Buffer> {
        self.alloc(size, shared)
    }
    fn sync(&self) -> PyResult<()> {
        wait(&self.dev)
    }
    fn join(&self, sources: Vec<PyRef<Buffer>>, target: &Buffer) -> PyResult<()> {
        let mut offset = 0;
        let mut encoder = self.dev.create_command_encoder(&Default::default());
        for src in &sources {
            check(
                src.size % 4 == 0
                    && offset + src.size <= target.size
                    && src.dev == self.dev
                    && target.dev == self.dev
                    && src.raw != target.raw,
                "Invalid device join.",
            )?;
            encoder.copy_buffer_to_buffer(&src.raw, 0, &target.raw, offset, src.size);
            offset += src.size;
        }
        check(offset == target.size, "Incomplete device join.")?;
        self.queue.submit([encoder.finish()]);
        if target.share.is_some() || sources.iter().any(|s| s.share.is_some()) {
            wait(&self.dev)?;
        }
        Ok(())
    }
}
// Keep the existing interpreter locking contract across the PyO3 upgrade.
#[pymodule(gil_used = true)]
fn _gpu(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tensor::capsule, m)?)?;
    m.add_class::<Kernel>()?;
    m.add_class::<raster::Raster>()?;
    m.add_class::<Context>()?;
    m.add_class::<Buffer>()?;
    m.add("RASTER_LAYOUT", raster::LAYOUT)?;
    m.add("ENCODE", include_str!("encode.wgsl"))?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

/// One cached WGSL compute pipeline for a named sensor operation.
#[pyclass(frozen)]
struct Kernel {
    dev: g::Device,
    queue: g::Queue,
    pipeline: g::ComputePipeline,
    layout: g::BindGroupLayout,
}
#[pymethods]
impl Kernel {
    #[new]
    fn new(c: &Context, source: &str, entry: &str) -> PyResult<Self> {
        let dev = &c.dev;
        dev.push_error_scope(g::ErrorFilter::Validation);
        let shader = dev.create_shader_module(g::ShaderModuleDescriptor {
            label: Some(entry),
            source: g::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = dev.create_compute_pipeline(&g::ComputePipelineDescriptor {
            label: Some(entry),
            module: &shader,
            layout: None,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(dev.pop_error_scope()) {
            return Err(error(err));
        }
        Ok(Self {
            dev: dev.clone(),
            queue: c.queue.clone(),
            layout: pipeline.get_bind_group_layout(0),
            pipeline,
        })
    }
    fn run(&self, buffers: Vec<PyRef<Buffer>>, groups: (u32, u32, u32)) -> PyResult<()> {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| g::BindGroupEntry {
                binding: i as u32,
                resource: b.raw.as_entire_binding(),
            })
            .collect();
        let bg = self.dev.create_bind_group(&g::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        });
        let mut enc = self.dev.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        self.queue.submit([enc.finish()]);
        if buffers.iter().any(|b| b.share.is_some()) {
            wait(&self.dev)?;
        }
        Ok(())
    }
}
