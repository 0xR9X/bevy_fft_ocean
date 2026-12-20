//! Run with `cargo test --test gpu -- --ignored` on a compute-capable adapter.
use std::time::{Duration, Instant};

use bevy::{
    app::PluginsState,
    prelude::*,
    render::{
        gpu_readback::{Readback, ReadbackComplete},
        pipelined_rendering::PipelinedRenderingPlugin,
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_fft_ocean::{OceanPlugin, OceanTextures};
use half::f16;

#[derive(Component)]
struct Moving;

fn watch(world: &mut World, image: Handle<Image>, channel: usize) -> Entity {
    let mut first: Option<Vec<f16>> = None;
    world
        .spawn(Readback::texture(image))
        .observe(move |event: On<ReadbackComplete>, mut commands: Commands| {
            // Readback copies mip zero. Each RGBA16F row is already 256-byte aligned.
            const LAYER: usize = 256 * 256;
            assert_eq!(event.data.len(), 4 * LAYER * 8);
            let (components, _) = event.data.as_chunks::<2>();
            assert!(
                components
                    .iter()
                    .all(|&bytes| f16::from_le_bytes(bytes).is_finite()),
                "non-finite ocean texel"
            );
            let values: Vec<_> = components
                .as_chunks::<4>()
                .0
                .iter()
                .map(|pixel| f16::from_le_bytes(pixel[channel]))
                .collect();

            // Skip blank frames while Bevy compiles the compute pipelines.
            let (bands, _) = values.as_chunks::<LAYER>();
            if bands.iter().any(|band| band.iter().all(|v| *v == band[0])) {
                return;
            }
            if let Some(previous) = &first {
                if bands
                    .iter()
                    .zip(previous.as_chunks::<LAYER>().0)
                    .all(|(a, b)| a != b)
                {
                    commands.entity(event.entity).insert(Moving);
                }
            } else {
                first = Some(values);
            }
        })
        .id()
}

#[test]
#[ignore = "requires a GPU with compute support"]
fn ocean_produces_animated_heights_and_slopes() {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(OceanPlugin)
    .insert_resource(TimeUpdateStrategy::FixedTimesteps(3));

    let deadline = Instant::now() + Duration::from_secs(30);
    while app.plugins_state() == PluginsState::Adding {
        assert!(Instant::now() < deadline, "renderer failed to initialize");
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    let textures = app.world().resource::<OceanTextures>();
    let (displacement, surface) = (textures.displacement.clone(), textures.surface.clone());
    let heights = watch(app.world_mut(), displacement, 1);
    let slopes = watch(app.world_mut(), surface, 0);
    while Instant::now() < deadline {
        app.update();
        if app.world().get::<Moving>(heights).is_some()
            && app.world().get::<Moving>(slopes).is_some()
        {
            return;
        }
    }
    panic!("timed out waiting for animated heights and slopes in all four ocean bands");
}
