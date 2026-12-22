//! The optional Vulkan boundary is confined to device creation and external allocations.
use super::{error, g, PyResult};

#[cfg(target_os = "linux")]
use ash::khr::external_memory_fd as ext;
#[cfg(target_os = "windows")]
use ash::khr::external_memory_win32 as ext;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use ash::vk;
#[cfg(target_os = "windows")]
const HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
#[cfg(target_os = "linux")]
const HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use g::hal::api::Vulkan;

/// Physical ceiling only. This does not estimate the current free working set.
pub fn local_heap(adapter: &g::Adapter) -> Option<u64> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if adapter.get_info().backend == g::Backend::Vulkan {
        // The HAL guard owns the adapter for the duration of the query.
        unsafe {
            let h = adapter.as_hal::<Vulkan>()?;
            let memory = h
                .shared_instance()
                .raw_instance()
                .get_physical_device_memory_properties(h.raw_physical_device());
            return memory.memory_heaps[..memory.memory_heap_count as usize]
                .iter()
                .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|heap| heap.size)
                .max();
        }
    }
    let _ = adapter;
    None
}

pub struct Export {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    api: ext::Device,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    memory: vk::DeviceMemory,
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn storage_usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
unsafe fn exportable(inst: &ash::Instance, pd: vk::PhysicalDevice) -> bool {
    let props = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(storage_usage())
        .handle_type(HANDLE);
    let mut supported = vk::ExternalBufferProperties::default();
    inst.get_physical_device_external_buffer_properties(pd, &props, &mut supported);
    let flags = supported.external_memory_properties;
    flags
        .external_memory_features
        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        && flags.compatible_handle_types.contains(HANDLE)
}

pub fn open(
    a: &g::Adapter,
    desc: &g::DeviceDescriptor,
) -> PyResult<(g::Device, g::Queue, bool, Vec<u8>)> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if a.get_info().backend == g::Backend::Vulkan {
        // Use the selected wgpu adapter and preserve every feature required by its HAL.
        unsafe {
            let h = a
                .as_hal::<Vulkan>()
                .ok_or_else(|| error("Vulkan adapter unavailable."))?;
            let instance = h.shared_instance().raw_instance();
            let pd = h.raw_physical_device();
            let extensions = instance
                .enumerate_device_extension_properties(pd)
                .map_err(error)?;
            if extensions
                .iter()
                .any(|p| p.extension_name_as_c_str().ok() == Some(ext::NAME))
                && exportable(instance, pd)
            {
                let mut id = vk::PhysicalDeviceIDProperties::default();
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
                instance.get_physical_device_properties2(pd, &mut props);
                let device = h
                    .open_with_callback(
                        desc.required_features,
                        &desc.memory_hints,
                        Some(Box::new(|args| {
                            if !args.extensions.contains(&ext::NAME) {
                                args.extensions.push(ext::NAME);
                            }
                        })),
                    )
                    .map_err(error)?;
                drop(h);
                let (d, q) = a
                    .create_device_from_hal::<Vulkan>(device, desc)
                    .map_err(error)?;
                return Ok((d, q, true, id.device_uuid.to_vec()));
            }
        }
    }
    let (d, q) = pollster::block_on(a.request_device(desc)).map_err(error)?;
    Ok((d, q, false, Vec::new()))
}

impl Export {
    pub fn handle(&self) -> PyResult<u64> {
        #[cfg(target_os = "linux")]
        unsafe {
            let info = vk::MemoryGetFdInfoKHR::default()
                .memory(self.memory)
                .handle_type(HANDLE);
            // A successful CUDA import takes the FD. Python closes it on import failure.
            self.api
                .get_memory_fd(&info)
                .map(|fd| fd as u64)
                .map_err(error)
        }
        #[cfg(target_os = "windows")]
        unsafe {
            let info = vk::MemoryGetWin32HandleInfoKHR::default()
                .memory(self.memory)
                .handle_type(HANDLE);
            // Ownership of this new handle passes to the importer, which must close it.
            self.api
                .get_memory_win32_handle(&info)
                .map(|x| x as u64)
                .map_err(error)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        Err(error(
            "External memory export is not implemented on this platform.",
        ))
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub fn allocate(d: &g::Device, desc: &g::BufferDescriptor) -> PyResult<(g::Buffer, Export, u64)> {
    // The HAL owns the VkBuffer and its dedicated memory after wrapping. Python holds
    // a reference to this wgpu buffer until the CUDA view has been released.
    unsafe {
        let hal = d
            .as_hal::<Vulkan>()
            .ok_or_else(|| error("Vulkan device unavailable."))?;
        let dev = hal.raw_device();
        let inst = hal.shared_instance().raw_instance();
        let flags = HANDLE;
        let usage = storage_usage();
        let mut sharing = vk::ExternalMemoryBufferCreateInfo::default().handle_types(flags);
        let info = vk::BufferCreateInfo::default()
            .size(desc.size)
            .usage(usage)
            .push_next(&mut sharing);
        let b = dev.create_buffer(&info, None).map_err(error)?;
        let req = dev.get_buffer_memory_requirements(b);
        let props = inst.get_physical_device_memory_properties(hal.raw_physical_device());
        let Some(i) = (0..props.memory_type_count).find(|i| {
            req.memory_type_bits & (1 << i) != 0
                && props.memory_types[*i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        }) else {
            dev.destroy_buffer(b, None);
            return Err(error("No device-local memory type."));
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(flags);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(b);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(i)
            .push_next(&mut export)
            .push_next(&mut dedicated);
        let m = dev.allocate_memory(&alloc, None).map_err(|e| {
            dev.destroy_buffer(b, None);
            error(e)
        })?;
        if let Err(e) = dev.bind_buffer_memory(b, m, 0) {
            dev.destroy_buffer(b, None);
            dev.free_memory(m, None);
            return Err(error(e));
        }
        let api = ext::Device::new(inst, dev);
        let buf = g::hal::vulkan::Buffer::from_raw_managed(b, m, 0, req.size);
        drop(hal);
        let raw = d.create_buffer_from_hal::<Vulkan>(buf, desc);
        Ok((raw, Export { api, memory: m }, req.size))
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub fn allocate(_: &g::Device, _: &g::BufferDescriptor) -> PyResult<(g::Buffer, Export, u64)> {
    Err(error(
        "Vulkan external allocation requires a supported platform.",
    ))
}
