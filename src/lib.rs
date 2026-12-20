//! Spectral deep-water waves for Bevy.
//!
//! Add [`OceanPlugin`] after Bevy's rendering plugins. Configure one shared
//! ocean through [`OceanSettings`] and sample [`OceanTextures`] in a material.
//! The simulation uses metres, seconds and an XZ water plane with Y up.
//!
//! ```no_run
//! use bevy::prelude::*;
//! use bevy_fft_ocean::{OceanPlugin, OceanSettings};
//!
//! App::new()
//!     .add_plugins((DefaultPlugins, OceanPlugin))
//!     .insert_resource(OceanSettings {
//!         wind_direction: Vec2::new(1.0, -0.5),
//!         significant_height: 2.0,
//!         ..default()
//!     })
//!     .run();
//! ```
//!
//! The plugin produces textures only. See `examples/ocean.rs` for a surface
//! mesh, material and camera.

mod render;

use bevy::{
    asset::{RenderAssetUsages, embedded_asset},
    core_pipeline::schedule::camera_driver,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::{
        RenderApp, RenderStartup,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_resource::{Extent3d, ShaderType, TextureDimension, TextureFormat, TextureUsages},
        renderer::RenderGraph,
    },
};

/// Width in metres of each repeating patch, in texture layer order.
pub const PATCH_LENGTHS: Vec4 = Vec4::new(512.0, 120.0, 28.0, 6.5);
/// Width and height of a single Fourier grid, in texels.
pub const RESOLUTION: u32 = 256;
const FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Computes the waves once per frame before rendering any cameras.
///
/// Requires Bevy's renderer, asset and image plugins and a GPU that supports
/// compute shaders and writable RGBA16F array textures.
pub struct OceanPlugin;

impl Plugin for OceanPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "spectrum.wesl");
        app.init_resource::<OceanSettings>()
            .init_resource::<OceanTextures>()
            .init_resource::<Frame>()
            .add_plugins((
                ExtractResourcePlugin::<OceanTextures>::default(),
                ExtractResourcePlugin::<Frame>::default(),
            ))
            .add_systems(Last, update_frame);

        app.sub_app_mut(RenderApp)
            .add_systems(RenderStartup, render::init)
            .add_systems(RenderGraph, render::simulate.before(camera_driver));
    }
}

/// Controls for the shared wave field. Changes take effect on the next frame.
///
/// Interpolate height and wavelength in your app for gradual weather changes.
/// Finite values are clamped to the documented ranges. Non-finite scalar
/// values fall back to their defaults.
#[derive(Resource, Clone, Copy, Debug)]
pub struct OceanSettings {
    /// Target significant wave height in metres, 0 to 20. Zero flattens the water.
    pub significant_height: f32,
    /// Wavelength at the spectral peak in metres, 1 to 256.
    pub peak_wavelength: f32,
    /// Direction of travel in world XZ. A zero vector selects +X.
    pub wind_direction: Vec2,
    /// Horizontal displacement multiplier, 0 to 2. Zero gives height-only waves.
    pub choppiness: f32,
    /// Seconds for undisturbed foam to lose half its intensity, 0.01 to 30.
    pub foam_half_life: f32,
    /// Repeatable phase pattern. Changing the seed abruptly moves the crests.
    pub seed: u32,
}

impl Default for OceanSettings {
    fn default() -> Self {
        Self {
            significant_height: 2.2,
            peak_wavelength: 48.0,
            wind_direction: Vec2::new(0.8, 0.6),
            choppiness: 1.15,
            foam_half_life: 0.85,
            seed: 42,
        }
    }
}

/// Persistent GPU image handles, available in `Startup`. Clone the handles
/// into your material and leave the plugin-owned handles unchanged.
/// Both images repeat with linear filtering and have
/// four RGBA16F layers ordered from long swells to short ripples.
///
/// Sample layer `i` at `world_xz / PATCH_LENGTHS[i] + 0.5 / RESOLUTION`
/// using the undisplaced position. Sum the layers for the full ocean.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct OceanTextures {
    /// XYZ offset in metres, no mipmaps. Alpha is internal foam history.
    pub displacement: Handle<Image>,
    /// RG contains normal XZ divided by clamped normal Y. B is compression,
    /// A is foam coverage. Includes a full mip chain for distant shading.
    pub surface: Handle<Image>,
}

impl FromWorld for OceanTextures {
    fn from_world(world: &mut World) -> Self {
        let mut images = world.resource_mut::<Assets<Image>>();
        let mut image = Image::new_uninit(
            Extent3d {
                width: RESOLUTION,
                height: RESOLUTION,
                depth_or_array_layers: 4,
            },
            TextureDimension::D2,
            FORMAT,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
            | TextureUsages::STORAGE_BINDING
            | TextureUsages::COPY_SRC;
        image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::Repeat,
            ..ImageSamplerDescriptor::linear()
        });
        let displacement = images.add(image.clone());
        image.texture_descriptor.mip_level_count = RESOLUTION.ilog2() + 1;
        Self {
            displacement,
            surface: images.add(image),
        }
    }
}

#[derive(Resource, Clone, Default, PartialEq, ExtractResource, ShaderType)]
#[extract_app(RenderApp)]
struct Frame {
    scales: Vec4,
    wind: Vec2,
    time: f32,
    dt: f32,
    height: f32,
    wavelength: f32,
    chop: f32,
    foam_retention: f32,
    seed: u32,
}

impl Frame {
    fn new(settings: &OceanSettings, elapsed: f64, dt: f32) -> Self {
        let defaults = OceanSettings::default();
        let finite = |value: f32, fallback| if value.is_finite() { value } else { fallback };
        let half_life = finite(settings.foam_half_life, defaults.foam_half_life).clamp(0.01, 30.0);
        Self {
            scales: PATCH_LENGTHS.recip(),
            wind: settings.wind_direction.try_normalize().unwrap_or(Vec2::X),
            // Shader frequencies complete an integer number of cycles in 1024 s.
            time: (elapsed % 1024.0) as f32,
            dt,
            height: finite(settings.significant_height, defaults.significant_height)
                .clamp(0.0, 20.0),
            wavelength: finite(settings.peak_wavelength, defaults.peak_wavelength)
                .clamp(1.0, 256.0),
            chop: finite(settings.choppiness, defaults.choppiness).clamp(0.0, 2.0),
            foam_retention: (-dt / half_life).exp2(),
            seed: settings.seed,
        }
    }
}

fn update_frame(mut frame: ResMut<Frame>, settings: Res<OceanSettings>, time: Res<Time>) {
    frame.set_if_neq(Frame::new(
        &settings,
        time.elapsed_secs_f64(),
        time.delta_secs(),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_contract() {
        let mut world = World::new();
        world.init_resource::<Assets<Image>>();
        let textures = OceanTextures::from_world(&mut world);
        let images = world.resource::<Assets<Image>>();
        for (handle, levels) in [(&textures.displacement, 1), (&textures.surface, 9)] {
            let image = images.get(handle).unwrap();
            let descriptor = &image.texture_descriptor;
            assert_eq!(descriptor.size.width, 256);
            assert_eq!(descriptor.size.height, 256);
            assert_eq!(descriptor.size.depth_or_array_layers, 4);
            assert_eq!(descriptor.format, TextureFormat::Rgba16Float);
            assert_eq!(descriptor.mip_level_count, levels);
            assert!(image.data.is_none());
        }
    }

    #[test]
    fn calm_water_and_zero_wind_are_well_defined() {
        let settings = OceanSettings {
            wind_direction: Vec2::ZERO,
            significant_height: -2.0,
            peak_wavelength: 0.0,
            foam_half_life: 0.0,
            ..default()
        };
        let frame = Frame::new(&settings, 1024.25, 0.0);
        assert_eq!(frame.time, 0.25);
        assert_eq!(frame.wind, Vec2::X);
        assert_eq!(frame.height, 0.0);
        assert!(frame.wavelength > 0.0);
        assert_eq!(frame.foam_retention, 1.0);
    }

    #[test]
    fn invalid_inputs_cannot_poison_foam_history() {
        let settings = OceanSettings {
            wind_direction: Vec2::NAN,
            significant_height: f32::NAN,
            peak_wavelength: f32::INFINITY,
            choppiness: f32::NEG_INFINITY,
            foam_half_life: f32::NAN,
            ..default()
        };
        let frame = Frame::new(&settings, 1.0, 1.0 / 60.0);
        assert!(frame.wind.is_finite());
        assert!(frame.height.is_finite());
        assert!(frame.wavelength.is_finite());
        assert!(frame.chop.is_finite());
        assert!(frame.foam_retention.is_finite());
    }

    #[test]
    fn foam_decay_uses_seconds() {
        let settings = OceanSettings {
            foam_half_life: 1.0,
            ..default()
        };
        for hz in [30, 60, 120] {
            let frame = Frame::new(&settings, 0.0, 1.0 / hz as f32);
            assert!((frame.foam_retention.powi(hz) - 0.5).abs() < 1e-5);
        }
    }
}
