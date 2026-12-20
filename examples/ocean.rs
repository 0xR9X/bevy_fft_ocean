//! Run with `cargo run --example ocean`. Pick a sea state with 1, 2 or 3,
//! steer the wind with the arrow keys and pause with Space.

use bevy::{
    core_pipeline::tonemapping::Tonemapping, prelude::*, reflect::TypePath,
    render::render_resource::AsBindGroup, shader::ShaderRef,
};
use bevy_fft_ocean::{OceanPlugin, OceanSettings, OceanTextures, PATCH_LENGTHS};

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "FFT Ocean   |   1–3  Sea state    ← →  Wind    Space  Pause".into(),
                resolution: (1280, 720).into(),
                ..default()
            }),
            ..default()
        }))
        .add_plugins((OceanPlugin, MaterialPlugin::<Water>::default()))
        .add_systems(Startup, setup)
        .add_systems(Update, controls)
        .run();
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    mut time: ResMut<Time<Virtual>>,
    mut sea: ResMut<OceanSettings>,
) {
    if keys.just_pressed(KeyCode::Space) {
        if time.is_paused() {
            time.unpause();
        } else {
            time.pause();
        }
    }

    for (key, height, wavelength) in [
        (KeyCode::Digit1, 0.6, 24.0),
        (KeyCode::Digit2, 2.2, 48.0),
        (KeyCode::Digit3, 4.5, 76.0),
    ] {
        if keys.just_pressed(key) {
            sea.significant_height = height;
            sea.peak_wavelength = wavelength;
        }
    }
    let turn =
        i8::from(keys.pressed(KeyCode::ArrowRight)) - i8::from(keys.pressed(KeyCode::ArrowLeft));
    if turn != 0 {
        sea.wind_direction = Rot2::radians(turn as f32 * time.delta_secs()) * sea.wind_direction;
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone, Debug)]
struct Water {
    #[uniform(0)]
    lengths: Vec4,
    #[uniform(0)]
    sky: u32,
    #[texture(1, dimension = "2d_array", visibility(vertex))]
    displacement: Handle<Image>,
    #[texture(2, dimension = "2d_array")]
    #[sampler(3, visibility(vertex, fragment))]
    surface: Handle<Image>,
}

impl Material for Water {
    fn vertex_shader() -> ShaderRef {
        "ocean.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        Self::vertex_shader()
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<Water>>,
    ocean: Res<OceanTextures>,
) {
    let mut material = |sky| {
        MeshMaterial3d(materials.add(Water {
            lengths: PATCH_LENGTHS,
            sky,
            displacement: ocean.displacement.clone(),
            surface: ocean.surface.clone(),
        }))
    };

    let grid = Plane3d::default().mesh().size(2.0, 2.0).subdivisions(383);
    // The vertex shader expands this grid far beyond its initial bounds.
    commands.spawn((
        Mesh3d(meshes.add(grid)),
        material(0),
        bevy::camera::visibility::NoFrustumCulling,
    ));
    let sky = Mesh::from(Cuboid::from_length(12_000.0))
        .with_inverted_winding()
        .unwrap();
    commands.spawn((Mesh3d(meshes.add(sky)), material(1)));

    commands.spawn((
        Camera3d::default(),
        Tonemapping::Linear,
        Projection::Perspective(PerspectiveProjection {
            fov: 55_f32.to_radians(),
            far: 10_000.0,
            ..default()
        }),
        Transform::from_xyz(0.0, 5.5, 0.0).with_rotation(Quat::from_rotation_x(-0.175)),
    ));
}
