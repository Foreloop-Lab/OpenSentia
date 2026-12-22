use super::{check, error, g, wait, Buffer, Context};
use g::util::DeviceExt;
use g::{
    BindingType as Ty, ShaderStages as Stage, TextureFormat as Format, TextureUsages as Usage,
    TextureViewDimension as Dim,
};
use pyo3::prelude::*;
use std::num::NonZeroU32;

const HDR: Format = Format::Rgba16Float;
const IDS: Format = Format::Rg32Float;
const DEPTH: Format = Format::Depth32Float;
const SHADOW_SLOPE: Format = Format::Rg16Float;
// Common settings followed by four vec4 columns per rigid camera.
const SEED_BASE: usize = 40;
const MAX_LAYERS: u32 = 256;
const MAX_WORLDS: u32 = 128;
const CAMERA_BASE: usize = SEED_BASE + (MAX_WORLDS as usize).div_ceil(4);
const CAMERA_COLS: usize = 4;
const VECTOR: usize = std::mem::size_of::<[f32; 4]>();
const HEADER: usize = CAMERA_BASE * VECTOR;
const CAMERA: usize = CAMERA_COLS * VECTOR;

pub const LAYOUT: (usize, usize, usize, u32, u32, usize) = (
    SEED_BASE,
    CAMERA_BASE,
    CAMERA_COLS,
    MAX_WORLDS,
    MAX_LAYERS,
    VECTOR,
);

fn shader(text: &str) -> String {
    let rows = CAMERA_BASE + CAMERA_COLS * MAX_LAYERS as usize;
    format!(
        "const UNIFORM_ROWS = {rows}u;\nconst SEED_BASE = {SEED_BASE}u;\nconst CAMERA_BASE = {CAMERA_BASE}u;\nconst CAMERA_COLS = {CAMERA_COLS}u;\n{text}"
    )
}

#[pyclass(frozen)]
pub struct Geometry {
    v: g::Buffer,
    i: g::Buffer,
    count: u32,
}
#[pyclass(frozen)]
pub struct Image {
    view: g::TextureView,
    sampler: g::Sampler,
}
#[pyclass(frozen)]
pub struct Skin {
    group: g::BindGroup,
}

fn tex(d: &g::Device, ext: g::Extent3d, fmt: Format, usage: Usage, mip: u32) -> g::Texture {
    d.create_texture(&g::TextureDescriptor {
        label: Some("Resident image"),
        size: ext,
        mip_level_count: mip,
        sample_count: 1,
        dimension: g::TextureDimension::D2,
        format: fmt,
        usage,
        view_formats: &[],
    })
}
fn plane(t: &g::Texture, level: u32, first: u32, count: u32, array: bool) -> g::TextureView {
    t.create_view(&g::TextureViewDescriptor {
        dimension: Some(if array { Dim::D2Array } else { Dim::D2 }),
        base_mip_level: level,
        mip_level_count: Some(1),
        base_array_layer: first,
        array_layer_count: Some(count),
        ..Default::default()
    })
}
fn bind(d: &g::Device, layout: &g::BindGroupLayout, args: &[g::BindingResource]) -> g::BindGroup {
    let entries: Vec<_> = args
        .iter()
        .enumerate()
        .map(|(n, r)| g::BindGroupEntry {
            binding: n as u32,
            resource: r.clone(),
        })
        .collect();
    d.create_bind_group(&g::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}
fn view(t: &g::TextureView) -> g::BindingResource<'_> {
    g::BindingResource::TextureView(t)
}
fn color(v: &g::TextureView, clear: Option<g::Color>) -> Option<g::RenderPassColorAttachment<'_>> {
    Some(g::RenderPassColorAttachment {
        view: v,
        resolve_target: None,
        depth_slice: None,
        ops: g::Operations {
            load: clear.map_or(g::LoadOp::Load, g::LoadOp::Clear),
            store: g::StoreOp::Store,
        },
    })
}
fn depth(v: &g::TextureView, clear: bool) -> g::RenderPassDepthStencilAttachment<'_> {
    g::RenderPassDepthStencilAttachment {
        view: v,
        depth_ops: Some(g::Operations {
            load: if clear {
                g::LoadOp::Clear(1.)
            } else {
                g::LoadOp::Load
            },
            store: g::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}
fn mipmap(d: &g::Device, fmt: Format) -> g::RenderPipeline {
    let shader = d.create_shader_module(g::include_wgsl!("mip.wgsl"));
    d.create_render_pipeline(&g::RenderPipelineDescriptor {
        label: Some("Mip chain"),
        layout: None,
        vertex: g::VertexState {
            module: &shader,
            entry_point: Some("vertex"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(g::FragmentState {
            module: &shader,
            entry_point: Some("sample_color"),
            targets: &[Some(fmt.into())],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

struct Targets {
    size: (u32, u32, u32, u32, bool),
    hdr: g::Texture,
    meta: g::Texture,
    ids: g::Texture,
    depth: g::Texture,
    shadow: g::TextureView,
    shadow_slope: g::TextureView,
    copy: g::Texture,
}
impl Targets {
    fn new(d: &g::Device, size: (u32, u32, u32, u32, bool)) -> Self {
        let (width, height, layers, side, glass) = size;
        let ext = g::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        };
        let usage = Usage::TEXTURE_BINDING | Usage::RENDER_ATTACHMENT;
        let light_extent = g::Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        };
        Self {
            size,
            hdr: tex(d, ext, HDR, usage | Usage::COPY_SRC, 1),
            meta: tex(d, ext, HDR, usage, 1),
            ids: tex(d, ext, IDS, usage, 1),
            depth: tex(d, ext, DEPTH, Usage::RENDER_ATTACHMENT, 1),
            shadow: tex(d, light_extent, DEPTH, usage, 1).create_view(&Default::default()),
            shadow_slope: tex(d, light_extent, SHADOW_SLOPE, usage, 1)
                .create_view(&Default::default()),
            copy: tex(
                d,
                if glass { ext } else { g::Extent3d::default() },
                HDR,
                Usage::TEXTURE_BINDING | Usage::COPY_DST,
                1,
            ),
        }
    }
}

#[pyclass]
pub struct Raster {
    d: g::Device,
    q: g::Queue,
    multi: bool,
    frame: g::BindGroupLayout,
    maps: g::BindGroupLayout,
    shadow: g::RenderPipeline,
    solid: g::RenderPipeline,
    blend: g::RenderPipeline,
    post: g::ComputePipeline,
    mip: [g::RenderPipeline; 2],
    targets: Option<Targets>,
    params: g::Buffer,
    surface: g::Buffer,
    dummy: g::Buffer,
}

fn layout(d: &g::Device, types: &[(Stage, Ty)]) -> g::BindGroupLayout {
    let entries: Vec<_> = types
        .iter()
        .enumerate()
        .map(|(i, (visibility, ty))| g::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: *visibility,
            ty: *ty,
            count: None,
        })
        .collect();
    d.create_bind_group_layout(&g::BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })
}

#[pymethods]
impl Raster {
    #[new]
    fn new(c: &Context, multiview: bool) -> PyResult<Self> {
        let d = &c.dev;
        d.push_error_scope(g::ErrorFilter::Validation);
        let multi = multiview && c.multiview;
        let mut source = shader(include_str!("surface.wgsl"));
        if !multi {
            source = source
                .replace(", @builtin(view_index) view:i32", "")
                .replace("transform(v,u32(view),false)", "transform(v,0u,false)");
        }
        let vs = d.create_shader_module(g::ShaderModuleDescriptor {
            label: Some("Surface"),
            source: g::ShaderSource::Wgsl(source.into()),
        });
        let storage = Ty::Buffer {
            ty: g::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let vf = Stage::VERTEX_FRAGMENT;
        let f = Stage::FRAGMENT;
        let frame = layout(
            d,
            &[
                (
                    vf,
                    Ty::Buffer {
                        ty: g::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                (vf, storage),
                (Stage::VERTEX, storage),
            ],
        );
        let image = |dim, kind| Ty::Texture {
            sample_type: kind,
            view_dimension: dim,
            multisampled: false,
        };
        let sampled = g::TextureSampleType::Float { filterable: true };
        let maps = layout(
            d,
            &[
                (f, image(Dim::D2, sampled)),
                (f, Ty::Sampler(g::SamplerBindingType::Filtering)),
            ]
            .repeat(7),
        );
        let scene = layout(
            d,
            &[
                (f, image(Dim::D2, g::TextureSampleType::Depth)),
                (f, image(Dim::D2Array, sampled)),
                (f, image(Dim::D2, sampled)),
            ],
        );
        let pipeline = |sun: bool, trans: bool| {
            let name = if sun {
                "Shadow"
            } else if trans {
                "Optical surface"
            } else {
                "Opaque"
            };
            let groups = [&frame, &maps, &scene];
            let layout = d.create_pipeline_layout(&g::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &groups[..if sun { 2 } else { 3 }],
                push_constant_ranges: &[],
            });
            let targets = [HDR, HDR, IDS].map(|format| {
                Some(g::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: if trans {
                        g::ColorWrites::empty()
                    } else {
                        g::ColorWrites::ALL
                    },
                })
            });
            let shadow_targets = [Some(SHADOW_SLOPE.into())];
            let mut targets = targets;
            if trans {
                targets[0] = Some(g::ColorTargetState {
                    format: HDR,
                    blend: Some(g::BlendState::ALPHA_BLENDING),
                    write_mask: g::ColorWrites::ALL,
                });
            }
            d.create_render_pipeline(&g::RenderPipelineDescriptor{label:Some(name), layout:Some(&layout),
                vertex:g::VertexState{module:&vs,entry_point:Some(if sun{"light"}else{"camera"}),compilation_options:Default::default(),
                    buffers:&[g::VertexBufferLayout{array_stride:48,step_mode:g::VertexStepMode::Vertex,
                        attributes:&g::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4]}]},
                fragment:Some(g::FragmentState{module:&vs,entry_point:Some(if sun{"shadow_mask"}else{"shade"}),
                    targets:if sun{&shadow_targets}else{&targets},compilation_options:Default::default()}),
                primitive:Default::default(),multisample:Default::default(),
                depth_stencil:Some(g::DepthStencilState{format:DEPTH,depth_write_enabled:!trans,depth_compare:g::CompareFunction::Less,
                    stencil:Default::default(),bias:Default::default()}),
                multiview:if !sun && multi{NonZeroU32::new(2)}else{None},cache:None})
        };
        let shadow = pipeline(true, false);
        let solid = pipeline(false, false);
        let blend = pipeline(false, true);
        let post = d.create_compute_pipeline(&g::ComputePipelineDescriptor {
            label: Some("Sensor resolve"),
            layout: None,
            module: &d.create_shader_module(g::ShaderModuleDescriptor {
                label: Some("Resolve"),
                source: g::ShaderSource::Wgsl(
                    shader(concat!(
                        include_str!("resolve.wgsl"),
                        include_str!("encode.wgsl")
                    ))
                    .into(),
                ),
            }),
            entry_point: Some("resolve"),
            compilation_options: Default::default(),
            cache: None,
        });
        let alloc = |size, usage| {
            d.create_buffer(&g::BufferDescriptor {
                label: None,
                size,
                usage: usage | g::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let result = Self {
            d: d.clone(),
            q: c.queue.clone(),
            multi,
            frame,
            maps,
            shadow,
            solid,
            blend,
            post,
            mip: [
                mipmap(d, Format::Rgba8Unorm),
                mipmap(d, Format::Rgba8UnormSrgb),
            ],
            targets: None,
            params: alloc(
                (HEADER + CAMERA * MAX_LAYERS as usize) as u64,
                g::BufferUsages::UNIFORM,
            ),
            surface: alloc(80 * 4096, g::BufferUsages::STORAGE),
            dummy: alloc(4, g::BufferUsages::STORAGE),
        };
        if let Some(e) = pollster::block_on(d.pop_error_scope()) {
            return Err(error(e));
        }
        Ok(result)
    }

    fn geometry(&self, vertices: &[u8], indices: &[u8]) -> PyResult<Geometry> {
        check(
            !vertices.is_empty()
                && vertices.len() % 48 == 0
                && !indices.is_empty()
                && indices.len() % 12 == 0,
            "Invalid triangle buffers.",
        )?;
        let upload = |data, usage| {
            self.d.create_buffer_init(&g::util::BufferInitDescriptor {
                label: None,
                contents: data,
                usage,
            })
        };
        Ok(Geometry {
            v: upload(vertices, g::BufferUsages::VERTEX),
            i: upload(indices, g::BufferUsages::INDEX),
            count: indices.len() as u32 / 4,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn image(
        &self,
        w: u32,
        h: u32,
        rgba: &[u8],
        srgb: bool,
        wrap: (u8, u8),
        mode: u8,
        mag: bool,
        aniso: u16,
    ) -> PyResult<Image> {
        check(
            w > 0
                && h > 0
                && w <= self.d.limits().max_texture_dimension_2d
                && h <= self.d.limits().max_texture_dimension_2d
                && rgba.len() == (w * h * 4) as usize,
            "Invalid bitmap.",
        )?;
        let ext = g::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let levels = if mode >= 2 { w.max(h).ilog2() + 1 } else { 1 };
        let fmt = if srgb {
            Format::Rgba8UnormSrgb
        } else {
            Format::Rgba8Unorm
        };
        let t = tex(
            &self.d,
            ext,
            fmt,
            Usage::TEXTURE_BINDING | Usage::COPY_DST | Usage::RENDER_ATTACHMENT,
            levels,
        );
        self.q.write_texture(
            t.as_image_copy(),
            rgba,
            g::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * w),
                rows_per_image: Some(h),
            },
            ext,
        );
        let linear = g::FilterMode::Linear;
        if levels > 1 {
            let pipe = &self.mip[srgb as usize];
            let samp = self.d.create_sampler(&g::SamplerDescriptor {
                min_filter: linear,
                mag_filter: linear,
                ..Default::default()
            });
            let mut enc = self.d.create_command_encoder(&Default::default());
            for i in 1..levels {
                let a = plane(&t, i - 1, 0, 1, false);
                let b = plane(&t, i, 0, 1, false);
                let g = bind(
                    &self.d,
                    &pipe.get_bind_group_layout(0),
                    &[view(&a), g::BindingResource::Sampler(&samp)],
                );
                let mut pass = enc.begin_render_pass(&g::RenderPassDescriptor {
                    color_attachments: &[color(&b, Some(g::Color::BLACK))],
                    ..Default::default()
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &g, &[]);
                pass.draw(0..3, 0..1);
            }
            self.q.submit([enc.finish()]);
        }
        let address = |x| match x {
            1 => g::AddressMode::ClampToEdge,
            2 => g::AddressMode::MirrorRepeat,
            _ => g::AddressMode::Repeat,
        };
        let filter = |b| if b { linear } else { g::FilterMode::Nearest };
        let sampler = self.d.create_sampler(&g::SamplerDescriptor {
            address_mode_u: address(wrap.0),
            address_mode_v: address(wrap.1),
            mag_filter: filter(mag),
            min_filter: filter(mode % 2 == 1),
            mipmap_filter: filter(mode >= 4),
            anisotropy_clamp: if mag && mode == 5 {
                aniso.clamp(1, 16)
            } else {
                1
            },
            ..Default::default()
        });
        Ok(Image {
            view: t.create_view(&Default::default()),
            sampler,
        })
    }
    fn skin(&self, images: Vec<PyRef<Image>>) -> PyResult<Skin> {
        check(images.len() == 7, "Seven material slots are required.")?;
        let resources: Vec<_> = images
            .iter()
            .flat_map(|im| [view(&im.view), g::BindingResource::Sampler(&im.sampler)])
            .collect();
        Ok(Skin {
            group: bind(&self.d, &self.maps, &resources),
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        shape: (u32, u32, u32, u32, u32),
        shadow_side: u32,
        items: Vec<(PyRef<Geometry>, PyRef<Skin>, bool)>,
        params: &[u8],
        surface: &[u8],
        poses: &Buffer,
        output: &Buffer,
        aux: Option<&Buffer>,
        cameras: Option<&Buffer>,
    ) -> PyResult<()> {
        let d = &self.d;
        let (w, h, s, eyes, worlds) = shape;
        let count = items.len() as u32;
        check(
            (1..=MAX_LAYERS).contains(&eyes)
                && (!self.multi || eyes % 2 == 0)
                && w > 0
                && h > 0
                && w <= 4096
                && h <= 4096
                && (1..=4).contains(&s)
                && worlds > 0
                && worlds <= MAX_WORLDS
                && count <= 4096
                && shadow_side <= 8192,
            "Invalid view dimensions.",
        )?;
        let layers = eyes * worlds;
        let limit = d.limits();
        check(
            w * s <= limit.max_texture_dimension_2d
                && h * s <= limit.max_texture_dimension_2d
                && layers <= limit.max_texture_array_layers.min(MAX_LAYERS),
            "Image array exceeds adapter limits.",
        )?;
        check(
            params.len()
                == HEADER
                    + if cameras.is_some() {
                        0
                    } else {
                        CAMERA * layers as usize
                    }
                && cameras.map_or(true, |v| v.size == u64::from(layers) * CAMERA as u64)
                && surface.len() == count as usize * 80
                && poses.size >= u64::from(count * worlds * 64)
                && output.size == u64::from(w * h) * u64::from(layers) * 3,
            "Mismatched scene buffers.",
        )?;
        let data: Vec<f32> = params[..64 * 4]
            .chunks_exact(4)
            .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
            .collect();
        check(
            data[60] == count as f32
                && data[16..20] == [w as f32, h as f32, s as f32, eyes as f32]
                && matches!(data[61], 0.0 | 2.0 | 5.0)
                && aux.map_or(0, |b| b.size)
                    == u64::from(w * h) * u64::from(layers) * 4 * (data[61] as u64),
            "Invalid sensor parameters.",
        )?;
        let glass = items.iter().any(|i| i.2);
        let size = (w * s, h * s, layers, shadow_side.max(1), glass);
        if self.targets.as_ref().map(|a| a.size) != Some(size) {
            self.targets = Some(Targets::new(d, size));
        }
        let t = self.targets.as_ref().unwrap();
        let sky = g::Color {
            r: data[20] as f64,
            g: data[21] as f64,
            b: data[22] as f64,
            a: 1.,
        };
        self.q.write_buffer(&self.params, 0, params);
        if count > 0 {
            self.q.write_buffer(&self.surface, 0, surface);
        }
        let globals = bind(
            d,
            &self.frame,
            &[
                self.params.as_entire_binding(),
                self.surface.as_entire_binding(),
                poses.raw.as_entire_binding(),
            ],
        );
        let copy = plane(&t.copy, 0, 0, if glass { layers } else { 1 }, true);
        let second = bind(
            d,
            &self.solid.get_bind_group_layout(2),
            &[view(&t.shadow), view(&copy), view(&t.shadow_slope)],
        );
        let mut enc = d.create_command_encoder(&Default::default());
        if let Some(table) = cameras {
            enc.copy_buffer_to_buffer(&table.raw, 0, &self.params, HEADER as u64, table.size);
        }
        let render = |p: &mut g::RenderPass, idx: u32, phase: i32| {
            let pipeline = match phase {
                0 => &self.solid,
                1 => &self.blend,
                _ => &self.shadow,
            };
            p.set_pipeline(pipeline);
            p.set_bind_group(0, &globals, &[]);
            if phase >= 0 {
                p.set_bind_group(2, &second, &[]);
            }
            for (i, (m, skin, tr)) in items.iter().enumerate() {
                if phase >= 0 && *tr != (phase == 1) {
                    continue;
                }
                let id = idx * count + i as u32;
                p.set_bind_group(1, &skin.group, &[]);
                p.set_vertex_buffer(0, m.v.slice(..));
                p.set_index_buffer(m.i.slice(..), g::IndexFormat::Uint32);
                p.draw_indexed(0..m.count, 0, id..id + 1);
            }
        };
        let views = if self.multi { 2 } else { 1 };
        for world in 0..worlds {
            if shadow_side > 0 {
                let mut pass = enc.begin_render_pass(&g::RenderPassDescriptor {
                    color_attachments: &[color(&t.shadow_slope, Some(g::Color::TRANSPARENT))],
                    depth_stencil_attachment: Some(depth(&t.shadow, true)),
                    ..Default::default()
                });
                render(&mut pass, world * eyes, -1);
            }
            for eye in (0..eyes).step_by(views as usize) {
                let layer = world * eyes + eye;
                let target = |tex| plane(tex, 0, layer, views, self.multi);
                let rgb = target(&t.hdr);
                let normals = target(&t.meta);
                let ids = target(&t.ids);
                let z = target(&t.depth);
                let zero = Some(g::Color::TRANSPARENT);
                {
                    let mut pass = enc.begin_render_pass(&g::RenderPassDescriptor {
                        color_attachments: &[
                            color(&rgb, Some(sky)),
                            color(&normals, zero),
                            color(&ids, zero),
                        ],
                        depth_stencil_attachment: Some(depth(&z, true)),
                        ..Default::default()
                    });
                    render(&mut pass, layer, 0);
                }
                if glass {
                    let origin = g::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    };
                    enc.copy_texture_to_texture(
                        g::TexelCopyTextureInfo {
                            origin,
                            ..t.hdr.as_image_copy()
                        },
                        g::TexelCopyTextureInfo {
                            origin,
                            ..t.copy.as_image_copy()
                        },
                        g::Extent3d {
                            width: w * s,
                            height: h * s,
                            depth_or_array_layers: views,
                        },
                    );
                    let mut pass = enc.begin_render_pass(&g::RenderPassDescriptor {
                        color_attachments: &[
                            color(&rgb, None),
                            color(&normals, None),
                            color(&ids, None),
                        ],
                        depth_stencil_attachment: Some(depth(&z, false)),
                        ..Default::default()
                    });
                    render(&mut pass, layer, 1);
                }
            }
        }
        let all = |texture| plane(texture, 0, 0, layers, true);
        let post = bind(
            d,
            &self.post.get_bind_group_layout(0),
            &[
                self.params.as_entire_binding(),
                view(&all(&t.hdr)),
                view(&all(&t.meta)),
                view(&all(&t.ids)),
                output.raw.as_entire_binding(),
                aux.map(|b| &b.raw)
                    .unwrap_or(&self.dummy)
                    .as_entire_binding(),
            ],
        );
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&self.post);
            p.set_bind_group(0, &post, &[]);
            let groups = (w * h * layers).div_ceil(256);
            p.dispatch_workgroups(groups.min(1024), groups.div_ceil(1024), 1);
        }
        self.q.submit([enc.finish()]);
        if output.share.is_some() || poses.share.is_some() {
            wait(d)?;
        }
        Ok(())
    }
}
