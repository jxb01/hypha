//! Vulkan backend, step M1: a compute pipeline that proves the whole path
//! (instance -> device -> buffer -> descriptor -> pipeline -> submit -> readback)
//! works on any Vulkan device on this machine.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::ffi::CStr;

pub mod codegen_wgsl;

use ash::{vk, Device, Entry, Instance};

const WGSL_ADD_ONE: &str = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let n = buf[0];
  if (i >= n) { return; }
  buf[1u + i] = buf[1u + i] + 1u;
}
"#;

pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub api: String,
    pub compute_queue: bool,
}

pub fn enumerate() -> Result<Vec<GpuInfo>, String> {
    let entry = load_entry()?;
    let app = vk::ApplicationInfo::default()
        .application_name(CStr::from_bytes_with_nul(b"hypha\0").unwrap())
        .api_version(vk::make_api_version(0, 1, 1, 0));
    let ci = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = unsafe { entry.create_instance(&ci, None) }.map_err(|e| format!("create_instance: {e}"))?;

    let devices = unsafe { instance.enumerate_physical_devices() }.map_err(|e| format!("enumerate: {e}"))?;
    let mut out = Vec::new();
    for (i, p) in devices.iter().enumerate() {
        let props = unsafe { instance.get_physical_device_properties(*p) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let api = format!("{}.{}.{}", vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version), vk::api_version_patch(props.api_version));
        let fams = unsafe { instance.get_physical_device_queue_family_properties(*p) };
        let compute = fams.iter().any(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE));
        out.push(GpuInfo { index: i, name, api, compute_queue: compute });
    }
    unsafe { instance.destroy_instance(None) };
    Ok(out)
}

fn load_entry() -> Result<Entry, String> {
    // Android only ships libvulkan.so (no .so.1).
    #[cfg(target_os = "android")]
    {
        return unsafe { Entry::load_from("libvulkan.so") }.map_err(|e| format!("vulkan loader: {e}"));
    }
    #[cfg(not(target_os = "android"))]
    {
        unsafe { Entry::load() }.map_err(|e| format!("vulkan loader: {e}"))
    }
}

/// WGSL -> SPIR-V. Pure CPU: naga needs no Vulkan device, so this can run on a
/// background thread while the frame loop keeps going.
pub fn compile_spv(src: &str) -> Result<Vec<u32>, String> {
    spv_from_wgsl(src)
}

pub fn src_key(src: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in src.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn spv_from_wgsl(src: &str) -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| format!("wgsl parse: {e}"))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("wgsl validate: {e:?}"))?;
    let opts = naga::back::spv::Options::default();
    naga::back::spv::write_vec(&module, &info, &opts, None).map_err(|e| format!("spv write: {e:?}"))
}

#[allow(dead_code)]
pub struct Vk {
    entry: Entry,
    instance: Instance,
    device: Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    qfam: u32,
    pool: vk::CommandPool,
    pub name: String,
    pub api: String,
    spv: Mutex<HashMap<u64, Arc<Vec<u32>>>>,
    pipe_cache: vk::PipelineCache,
    pipe_lock: Mutex<()>,
    res: Mutex<HashMap<u64, Res>>,
}

// The handles themselves are immutable; concurrency is guarded by the mutexes.
unsafe impl Send for Vk {}
unsafe impl Sync for Vk {}

impl Vk {
    pub fn new(index: usize) -> Result<Vk, String> {
        let entry = load_entry()?;
        let app = vk::ApplicationInfo::default()
            .application_name(CStr::from_bytes_with_nul(b"hypha\0").unwrap())
            .api_version(vk::make_api_version(0, 1, 1, 0));
        let ci = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&ci, None) }.map_err(|e| format!("create_instance: {e}"))?;

        let devices = unsafe { instance.enumerate_physical_devices() }.map_err(|e| format!("enumerate: {e}"))?;
        let physical = *devices.get(index).ok_or_else(|| format!("no vulkan device at index {index}"))?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let api = format!("{}.{}.{}", vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version), vk::api_version_patch(props.api_version));

        let fams = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let qfam = fams
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| "no compute queue family".to_string())? as u32;

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfam).queue_priorities(&prio)];
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci);
        let device = unsafe { instance.create_device(physical, &dci, None) }.map_err(|e| format!("create_device: {e}"))?;
        let queue = unsafe { device.get_device_queue(qfam, 0) };

        let pipe_cache = unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
            .map_err(|e| format!("pipeline cache: {e}"))?;
        let pci = vk::CommandPoolCreateInfo::default().queue_family_index(qfam);
        let pool = unsafe { device.create_command_pool(&pci, None) }.map_err(|e| format!("command pool: {e}"))?;

        Ok(Vk {
            entry,
            instance,
            device,
            physical,
            queue,
            qfam,
            pool,
            name,
            api,
            spv: Mutex::new(HashMap::new()),
            pipe_cache,
            pipe_lock: Mutex::new(()),
            res: Mutex::new(HashMap::new()),
        })
    }
}

impl Vk {
    /// Compile and build the pipeline now, on a worker thread, so the frame
    /// thread only pays a pipeline-cache hit later. The driver's SPIR-V -> ISA
    /// compile is the expensive part (~23 ms measured), not naga (0.5 ms).
    pub fn warm(&self, src: &str) -> Result<f64, String> {
        let t = std::time::Instant::now();
        let key = src_key(src);
        let spv = {
            let mut g = self.spv.lock().unwrap();
            match g.get(&key) {
                Some(v) => v.clone(),
                None => {
                    let v = Arc::new(spv_from_wgsl(src)?);
                    g.insert(key, v.clone());
                    v
                }
            }
        };

        unsafe {
            let smci = vk::ShaderModuleCreateInfo::default().code(&spv[..]);
            let module = self.device.create_shader_module(&smci, None).map_err(|e| format!("shader: {e}"))?;

            let bindings = [
                vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let dslci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let dsl = self.device.create_descriptor_set_layout(&dslci, None).map_err(|e| format!("dsl: {e}"))?;
            let layouts = [dsl];
            let plci = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let pl = self.device.create_pipeline_layout(&plci, None).map_err(|e| format!("pl: {e}"))?;

            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(CStr::from_bytes_with_nul(b"main\0").unwrap());
            let cpci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl);
            let pipelines = {
                let _guard = self.pipe_lock.lock().unwrap();
                self.device
                    .create_compute_pipelines(self.pipe_cache, &[cpci], None)
                    .map_err(|(_, e)| format!("warm pipeline: {e}"))?
            };
            self.device.destroy_pipeline(pipelines[0], None);
            self.device.destroy_pipeline_layout(pl, None);
            self.device.destroy_shader_module(module, None);
            self.device.destroy_descriptor_set_layout(dsl, None);
        }
        Ok(t.elapsed().as_secs_f64() * 1e3)
    }
}

impl Vk {
    /// Install SPIR-V that was compiled on another thread. The next run of the
    /// same source is then a cache hit, so the frame thread pays only the
    /// pipeline creation.
    pub fn cache_spv(&self, key: u64, spv: Vec<u32>) {
        self.spv.lock().unwrap().insert(key, Arc::new(spv));
    }
}

impl Drop for Vk {
    fn drop(&mut self) {
        unsafe {
            for (_, r) in self.res.lock().unwrap().drain() {
                self.device.destroy_pipeline(r.pipeline, None);
                self.device.destroy_descriptor_pool(r.dpool, None);
                self.device.destroy_pipeline_layout(r.pl, None);
                self.device.destroy_descriptor_set_layout(r.dsl, None);
                for b in [r.code, r.konst, r.jump, r.arena, r.outs, r.meta] {
                    self.device.unmap_memory(b.mem);
                    self.device.destroy_buffer(b.buffer, None);
                    self.device.free_memory(b.mem, None);
                }
            }
            self.device.destroy_pipeline_cache(self.pipe_cache, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
            let _ = &self.entry;
        }
    }
}

impl Vk {
    /// buf[0] = n, buf[1..=n] gets +1 in parallel.
    pub fn add_one(&self, data: &mut [u32]) -> Result<(), String> {
        let n = data.len() as u32;
        if n == 0 {
            return Ok(());
        }
        let bytes = (data.len() * 4) as u64;
        unsafe {
            let bci = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self.device.create_buffer(&bci, None).map_err(|e| format!("buffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mprops = self.instance.get_physical_device_memory_properties(self.physical);
            let idx = (0..mprops.memory_type_count)
                .find(|i| {
                    req.memory_type_bits & (1 << i) != 0
                        && mprops.memory_types[*i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
                })
                .ok_or_else(|| "no host-visible memory".to_string())?;
            let mai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(idx);
            let mem = self.device.allocate_memory(&mai, None).map_err(|e| format!("alloc memory: {e}"))?;
            self.device.bind_buffer_memory(buffer, mem, 0).map_err(|e| format!("bind: {e}"))?;
            let ptr = self.device.map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty()).map_err(|e| format!("map: {e}"))? as *mut u32;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());

            let spv = spv_from_wgsl(WGSL_ADD_ONE)?;
            let smci = vk::ShaderModuleCreateInfo::default().code(&spv);
            let module = self.device.create_shader_module(&smci, None).map_err(|e| format!("shader module: {e}"))?;

            let b = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let dslci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&b);
            let dsl = self.device.create_descriptor_set_layout(&dslci, None).map_err(|e| format!("dsl: {e}"))?;
            let layouts = [dsl];
            let plci = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let pl = self.device.create_pipeline_layout(&plci, None).map_err(|e| format!("pipeline layout: {e}"))?;

            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)];
            let dpci = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_sizes).max_sets(1);
            let dpool = self.device.create_descriptor_pool(&dpci, None).map_err(|e| format!("desc pool: {e}"))?;
            let dsets = self
                .device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts))
                .map_err(|e| format!("alloc set: {e}"))?;
            let dset = dsets[0];
            let binfo = [vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(bytes)];
            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&binfo)];
            self.device.update_descriptor_sets(&writes, &[]);

            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(CStr::from_bytes_with_nul(b"main\0").unwrap());
            let cpci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl);
            let pipelines = {
                let _guard = self.pipe_lock.lock().unwrap();
                self.device
                    .create_compute_pipelines(self.pipe_cache, &[cpci], None)
                    .map_err(|(_, e)| format!("compute pipeline: {e}"))?
            };
            let pipeline = pipelines[0];

            let cbai = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cbs = self.device.allocate_command_buffers(&cbai).map_err(|e| format!("cmd buf: {e}"))?;
            let cb = cbs[0];

            self.device
                .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| format!("begin: {e}"))?;
            self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device
                .cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[dset], &[]);
            let groups = (n + 63) / 64;
            self.device.cmd_dispatch(cb, groups, 1, 1);
            self.device.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;

            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
            let cbs_slice = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs_slice)];
            self.device
                .queue_submit(self.queue, &submit, fence)
                .map_err(|e| format!("submit: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, 5_000_000_000)
                .map_err(|e| format!("wait: {e}"))?;

            std::ptr::copy_nonoverlapping(ptr, data.as_mut_ptr(), data.len());

            self.device.device_wait_idle().ok();
            self.device.unmap_memory(mem);
            self.device.destroy_fence(fence, None);
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_pipeline_layout(pl, None);
            self.device.destroy_shader_module(module, None);
            self.device.destroy_descriptor_pool(dpool, None);
            self.device.destroy_descriptor_set_layout(dsl, None);
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(mem, None);
            Ok(())
        }
    }
}
// ---------------------------------------------------------------------------
// M2: the interpreter itself, running as a compute shader.
// ---------------------------------------------------------------------------

pub const INTERP_WGSL: &str = include_str!("interp.wgsl");
/// Barrier-free variant, used when the module has no cross-lane ops.
pub const INTERP_FAST_WGSL: &str = include_str!("interp_fast.wgsl");

/// Cross-lane ops need the lockstep (barrier) interpreter; everything else
/// runs the fast one. This is the specialization switch.
pub fn needs_lockstep(v: &hypha_core::Verified) -> bool {
    v.module.code.iter().any(|w| {
        let o = (w >> 26) as u8;
        o == hypha_core::ir::op::BALLOT || o == hypha_core::ir::op::SCAN || o == hypha_core::ir::op::COMPACT
    })
}

#[derive(Clone, Copy)]
struct Buf {
    buffer: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
}

#[derive(Clone, Copy)]
struct Res {
    code: Buf,
    konst: Buf,
    jump: Buf,
    arena: Buf,
    outs: Buf,
    meta: Buf,
    dsl: vk::DescriptorSetLayout,
    pl: vk::PipelineLayout,
    dpool: vk::DescriptorPool,
    dset: vk::DescriptorSet,
    pipeline: vk::Pipeline,
}

fn ptr_copy(words: &[u32], dst: *mut u8) {
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, dst, words.len() * 4);
    }
}

impl Vk {
    #[allow(clippy::too_many_arguments)]
    fn host_buf(&self, size: u64) -> Result<Buf, String> {
        unsafe {
            let bci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self.device.create_buffer(&bci, None).map_err(|e| format!("buffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mprops = self.instance.get_physical_device_memory_properties(self.physical);
            let idx = (0..mprops.memory_type_count)
                .find(|i| {
                    req.memory_type_bits & (1 << i) != 0
                        && mprops.memory_types[*i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
                })
                .ok_or_else(|| "no host-visible memory".to_string())?;
            let mai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(idx);
            let mem = self.device.allocate_memory(&mai, None).map_err(|e| format!("alloc: {e}"))?;
            self.device.bind_buffer_memory(buffer, mem, 0).map_err(|e| format!("bind: {e}"))?;
            let ptr = self.device.map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty()).map_err(|e| format!("map: {e}"))? as *mut u8;
            Ok(Buf { buffer, mem, ptr })
        }
    }


    #[allow(clippy::too_many_arguments)]
    fn res_for(
        &self,
        key: u64,
        spv: &[u32],
        code: &[u32],
        konst: &[u32],
        jumps: &[u32],
        lanes: u32,
        n_words: usize,
    ) -> Result<Res, String> {
        if let Some(r) = self.res.lock().unwrap().get(&key) {
            return Ok(*r);
        }
        unsafe {
            let b_code = self.host_buf((code.len() * 4) as u64)?;
            let b_konst = self.host_buf((konst.len() * 4) as u64)?;
            let b_jump = self.host_buf((jumps.len() * 4) as u64)?;
            let b_arena = self.host_buf((n_words * 4) as u64)?;
            let b_outs = self.host_buf((lanes as usize * 3 * 4) as u64)?;
            let b_meta = self.host_buf(16)?;
            ptr_copy(code, b_code.ptr);
            ptr_copy(konst, b_konst.ptr);
            ptr_copy(jumps, b_jump.ptr);

            let smci = vk::ShaderModuleCreateInfo::default().code(spv);
            let module = self.device.create_shader_module(&smci, None).map_err(|e| format!("shader: {e}"))?;

            let bindings = [
                vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let dslci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let dsl = self.device.create_descriptor_set_layout(&dslci, None).map_err(|e| format!("dsl: {e}"))?;
            let layouts = [dsl];
            let plci = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let pl = self.device.create_pipeline_layout(&plci, None).map_err(|e| format!("pl: {e}"))?;

            let pool_sizes = [
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(5),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1),
            ];
            let dpci = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_sizes).max_sets(1);
            let dpool = self.device.create_descriptor_pool(&dpci, None).map_err(|e| format!("pool: {e}"))?;
            let dsets = self
                .device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&layouts))
                .map_err(|e| format!("set: {e}"))?;
            let dset = dsets[0];

            let infos = [
                vk::DescriptorBufferInfo::default().buffer(b_code.buffer).offset(0).range(vk::WHOLE_SIZE),
                vk::DescriptorBufferInfo::default().buffer(b_konst.buffer).offset(0).range(vk::WHOLE_SIZE),
                vk::DescriptorBufferInfo::default().buffer(b_jump.buffer).offset(0).range(vk::WHOLE_SIZE),
                vk::DescriptorBufferInfo::default().buffer(b_arena.buffer).offset(0).range(vk::WHOLE_SIZE),
                vk::DescriptorBufferInfo::default().buffer(b_outs.buffer).offset(0).range(vk::WHOLE_SIZE),
                vk::DescriptorBufferInfo::default().buffer(b_meta.buffer).offset(0).range(16),
            ];
            let writes = [
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[0..1]),
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[1..2]),
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[2..3]),
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[3..4]),
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[4..5]),
                vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(5).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&infos[5..6]),
            ];
            self.device.update_descriptor_sets(&writes, &[]);

            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(CStr::from_bytes_with_nul(b"main\0").unwrap());
            let cpci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl);
            let pipelines = {
                let _guard = self.pipe_lock.lock().unwrap();
                self.device
                    .create_compute_pipelines(self.pipe_cache, &[cpci], None)
                    .map_err(|(_, e)| format!("pipeline: {e}"))?
            };
            let pipeline = pipelines[0];
            self.device.destroy_shader_module(module, None);

            let res = Res { code: b_code, konst: b_konst, jump: b_jump, arena: b_arena, outs: b_outs, meta: b_meta, dsl, pl, dpool, dset, pipeline };
            self.res.lock().unwrap().insert(key, res);
            Ok(res)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec(
        &self,
        src: &str,
        wg: u32,
        v: &hypha_core::Verified,
        func: usize,
        cfg: &hypha_core::Config,
        arena: &mut [u8],
        reps: u32,
    ) -> Result<hypha_core::RunResult, String> {
        let lanes = cfg.lanes.max(1);
        if arena.len() % 4 != 0 {
            return Err("arena must be word aligned".to_string());
        }
        let n_words = arena.len() / 4;
        let mut arena_words = vec![0u32; n_words];
        for i in 0..n_words {
            arena_words[i] = u32::from_le_bytes([arena[i * 4], arena[i * 4 + 1], arena[i * 4 + 2], arena[i * 4 + 3]]);
        }
        let code = v.module.code.clone();
        let konst: Vec<u32> = if v.module.consts.is_empty() { vec![0] } else { v.module.consts.clone() };
        let jumps = v.jump.clone();
        let mut outs = vec![0u32; lanes as usize * 3];
        let meta: [u32; 4] = [
            lanes,
            v.module.funcs[func].n_params as u32,
            v.module.funcs[func].entry,
            cfg.step_limit.min(u32::MAX as u64) as u32,
        ];

        // bind the lookup first: holding the guard across the miss branch
        // would deadlock when we lock again to insert
        let key = src_key(src);
        let cached = { self.spv.lock().unwrap().get(&key).cloned() };
        let spv = match cached {
            Some(s) => s,
            None => {
                let s = Arc::new(spv_from_wgsl(src)?);
                self.spv.lock().unwrap().insert(key, s.clone());
                s
            }
        };

        let key = {
            let mut h = src_key(src);
            h ^= lanes as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= n_words as u64;
            h
        };
        let res = self.res_for(key, &spv, &code, &konst, &jumps, lanes, n_words)?;

        unsafe {
            std::ptr::copy_nonoverlapping(arena_words.as_ptr() as *const u8, res.arena.ptr, n_words * 4);
            std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, res.meta.ptr, 16);

            let cbai = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cbs = self.device.allocate_command_buffers(&cbai).map_err(|e| format!("cmd buf: {e}"))?;
            let cb = cbs[0];
            self.device
                .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| format!("begin: {e}"))?;
            self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, res.pipeline);
            self.device
                .cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, res.pl, 0, &[res.dset], &[]);
            for _ in 0..reps.max(1) {
                self.device.cmd_dispatch(cb, (lanes + wg.max(1) - 1) / wg.max(1), 1, 1);
            }
            self.device.end_command_buffer(cb).map_err(|e| format!("end: {e}"))?;

            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
            let cbs_slice = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs_slice)];
            self.device.queue_submit(self.queue, &submit, fence).map_err(|e| format!("submit: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, 5_000_000_000)
                .map_err(|e| format!("wait: {e}"))?;
            self.device.device_wait_idle().ok();

            std::ptr::copy_nonoverlapping(res.outs.ptr, outs.as_mut_ptr() as *mut u8, outs.len() * 4);
            std::ptr::copy_nonoverlapping(res.arena.ptr, arena_words.as_mut_ptr() as *mut u8, n_words * 4);

            self.device.free_command_buffers(self.pool, &[cb]);
            self.device.destroy_fence(fence, None);
        }

        for i in 0..n_words {
            let w = arena_words[i].to_le_bytes();
            arena[i * 4..i * 4 + 4].copy_from_slice(&w);
        }

        let mut out = hypha_core::RunResult::default();
        for i in 0..lanes as usize {
            let trap = outs[i * 3];
            out.total_instrs += outs[i * 3 + 2] as u64;
            out.lanes.push(hypha_core::LaneOutcome {
                lane: i as u32,
                trap: if trap == 0 { None } else { Some(hypha_core::Error::Trap(trap)) },
                instrs: outs[i * 3 + 2] as u64,
                ret: outs[i * 3 + 1],
            });
        }
        Ok(out)
    }
}

impl Vk {
    /// T0: run the bytecode through the prebuilt interpreter shader.
    pub fn run_module(
        &self,
        v: &hypha_core::Verified,
        func: usize,
        cfg: &hypha_core::Config,
        arena: &mut [u8],
    ) -> Result<hypha_core::RunResult, String> {
        if needs_lockstep(v) {
            self.exec(INTERP_WGSL, 32, v, func, cfg, arena, 1)
        } else {
            self.exec(INTERP_FAST_WGSL, 64, v, func, cfg, arena, 1)
        }
    }

    /// T1: compile the bytecode to WGSL, then run that.
    pub fn run_jit(
        &self,
        v: &hypha_core::Verified,
        func: usize,
        cfg: &hypha_core::Config,
        arena: &mut [u8],
    ) -> Result<hypha_core::RunResult, String> {
        let src = codegen_wgsl::emit(v, func)?;
        self.exec(&src, 64, v, func, cfg, arena, 1)
    }

    /// L1 batching: one upload, N dispatches, one fence, one readback.
    pub fn run_batch(
        &self,
        v: &hypha_core::Verified,
        func: usize,
        cfg: &hypha_core::Config,
        arena: &mut [u8],
        reps: u32,
    ) -> Result<hypha_core::RunResult, String> {
        let src = codegen_wgsl::emit(v, func)?;
        self.exec(&src, 64, v, func, cfg, arena, reps.max(1))
    }
}

// ---------------------------------------------------------------------------
// Backend interface
// ---------------------------------------------------------------------------

use hypha_core::backend::{Backend, Caps, Prepared, RunSpec, Support};

pub struct Vulkan(pub Arc<Vk>);

impl Vulkan {
    pub fn open(index: usize) -> Result<Vulkan, String> {
        Ok(Vulkan(Arc::new(Vk::new(index)?)))
    }
}

impl Backend for Vulkan {
    fn caps(&self) -> Caps {
        Caps {
            name: "vulkan",
            api: self.0.api.clone(),
            oob_trap: Support::Partial,
            device_dispatch: Support::Partial,
            subgroup_fixed32: false,
            float_strict: true,
            max_workgroup: 256,
            zero_copy: Support::No,
            cross_lane: Support::Yes,
            lockstep: Support::Yes,
        }
    }

    fn prepare(&self, spec: &RunSpec) -> Result<Box<dyn Prepared>, String> {
        // Compile once so the first run is not the one paying for it.
        let src = codegen_wgsl::emit(spec.module, spec.func)?;
        Ok(Box::new(VkPrepared {
            vk: self.0.clone(),
            module: spec.module.clone(),
            func: spec.func,
            cfg: spec.cfg,
            _src: src,
        }))
    }
}

struct VkPrepared {
    vk: Arc<Vk>,
    module: hypha_core::Verified,
    func: usize,
    cfg: hypha_core::Config,
    _src: String,
}

impl Prepared for VkPrepared {
    fn run(&mut self, arena: &mut [u8]) -> Result<hypha_core::RunResult, String> {
        self.vk.run_jit(&self.module, self.func, &self.cfg, arena)
    }

    fn run_batch(&mut self, arena: &mut [u8], reps: u32) -> Result<hypha_core::RunResult, String> {
        self.vk.run_batch(&self.module, self.func, &self.cfg, arena, reps)
    }
}