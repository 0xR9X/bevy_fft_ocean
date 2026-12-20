use bevy::{
    prelude::*,
    render::{
        diagnostic::RecordDiagnostics,
        render_asset::RenderAssets,
        render_resource::{
            binding_types::{texture_2d_array, texture_storage_2d_array, uniform_buffer},
            *,
        },
        renderer::{RenderContext, RenderQueue},
        texture::GpuImage,
    },
    shader::ShaderCacheError,
};

use super::{FORMAT, Frame, OceanTextures, RESOLUTION};

#[derive(Resource)]
pub(super) struct Pipelines {
    layout: BindGroupLayoutDescriptor,
    ids: [CachedComputePipelineId; 4],
    params: UniformBuffer<Frame>,
    groups: Vec<BindGroup>,
}

pub(super) fn init(mut commands: Commands, assets: Res<AssetServer>, cache: Res<PipelineCache>) {
    let sampled = TextureSampleType::Float { filterable: false };
    let layout = BindGroupLayoutDescriptor::new(
        "Ocean",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<Frame>(false),
                texture_2d_array(sampled),
                texture_2d_array(sampled),
                texture_storage_2d_array(FORMAT, StorageTextureAccess::WriteOnly),
            ),
        ),
    );
    let shader: Handle<Shader> = assets.load("embedded://bevy_fft_ocean/spectrum.wesl");
    let ids = ["rows", "columns", "surface", "downsample"].map(|entry| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            shader: shader.clone(),
            entry_point: Some(entry.into()),
            layout: vec![layout.clone()],
            ..default()
        })
    });
    commands.insert_resource(Pipelines {
        layout,
        ids,
        params: default(),
        groups: Vec::new(),
    });
}

pub(super) fn simulate(
    mut context: RenderContext,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    mut pipelines: ResMut<Pipelines>,
    images: Res<RenderAssets<GpuImage>>,
    textures: Res<OceanTextures>,
    frame: Res<Frame>,
) {
    let [Some(rows), Some(columns), Some(surface), Some(downsample)] =
        pipelines
            .ids
            .map(|id| match cache.get_compute_pipeline_state(id) {
                CachedPipelineState::Err(ShaderCacheError::ShaderNotLoaded(_)) => None,
                CachedPipelineState::Err(err) => panic!("Ocean compute shader failed: {err}"),
                _ => cache.get_compute_pipeline(id),
            })
    else {
        return;
    };
    // A paused clock can still receive settings changes.
    if !pipelines.groups.is_empty() && frame.dt == 0.0 && *frame == *pipelines.params.get() {
        return;
    }
    let device = context.render_device();
    pipelines.params.set(frame.clone());
    pipelines.params.write_buffer(device, &queue);
    if pipelines.groups.is_empty() {
        let (Some(displacement), Some(surface_map)) = (
            images.get(&textures.displacement),
            images.get(&textures.surface),
        ) else {
            return;
        };
        let field = &displacement.texture_view;
        let scratch = device
            .create_texture(&displacement.texture_descriptor)
            .create_view(&default());
        let levels: Vec<_> = (0..surface_map.texture_descriptor.mip_level_count)
            .map(|level| {
                surface_map.texture.create_view(&TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..default()
                })
            })
            .collect();
        let layout = cache.get_bind_group_layout(&pipelines.layout);
        let bind = |input: &TextureView, history: &TextureView, output: &TextureView| {
            device.create_bind_group(
                None,
                &layout,
                &BindGroupEntries::sequential((&pipelines.params, input, history, output)),
            )
        };
        // During the column transform the previous frame's foam is still
        // readable in level zero. Carry it into the new displacement alpha.
        let mut groups = vec![
            bind(field, field, &scratch),
            bind(&scratch, &levels[0], field),
            bind(field, field, &levels[0]),
        ];
        groups.extend(levels.windows(2).map(|m| bind(&m[0], field, &m[1])));
        pipelines.groups = groups;
    }
    let diagnostics = context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("Ocean FFT and surface"),
            ..default()
        });
    let span = diagnostics.pass_span(&mut pass, "ocean_fft");
    for (index, group) in pipelines.groups.iter().enumerate() {
        let (pipeline, x, y) = match index {
            0 => (rows, RESOLUTION, 1),
            1 => (columns, RESOLUTION, 1),
            2 => (surface, RESOLUTION / 8, RESOLUTION / 8),
            _ => {
                let tiles = (RESOLUTION >> (index - 2)).div_ceil(8);
                (downsample, tiles, tiles)
            }
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(x, y, 4);
    }
    span.end(&mut pass);
}
