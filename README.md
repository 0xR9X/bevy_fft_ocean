# bevy_fft_ocean

Wind-driven swells, ripples and whitecaps for **Bevy 0.20**. The plugin computes waves on the GPU and gives your material two textures to sample.

[![Six seconds of rolling teal waves and foam catching the low sun in the Bevy example](docs/preview.webp)](https://raw.githubusercontent.com/0xR9X/bevy_fft_ocean/main/docs/ocean.mp4)

[Download the 6-second recording · 1080p, 30 fps](https://raw.githubusercontent.com/0xR9X/bevy_fft_ocean/main/docs/ocean.mp4)  ·  [View the full-size still · 2560 × 1440](docs/ocean.jpg)  ·  [Example shader](assets/ocean.wesl)

Inspired by [NVIDIA WaveWorks](https://developer.nvidia.com/waveworks), this project has a smaller scope. It simulates wind-driven waves and the foam they leave behind. You choose the mesh, lighting and water material.

## Run the demo

```sh
git clone https://github.com/0xR9X/bevy_fft_ocean.git
cd bevy_fft_ocean
cargo run --locked --example ocean
```

Press **1** for gentle waves, **2** for the sea in the recording or **3** for heavier swells. Hold **←** or **→** to turn the wind. Press **Space** to freeze a crest and inspect the foam.

The demo uses Rust 1.97.1 or newer and Bevy 0.20.1. You need a GPU with compute shaders and support for writable RGBA16F texture arrays. The plugin embeds its compute shader. The demo loads its sky and water shader from `assets/`.

## Use it in your game

Add the plugin to a Bevy 0.20 project.

```sh
cargo add bevy_fft_ocean --git https://github.com/0xR9X/bevy_fft_ocean.git --tag v0.1.0
```

Register `OceanPlugin` after `DefaultPlugins`. All cameras share the same ocean. Change `OceanSettings` at runtime to steer the wind or raise the swell.

```rust
use bevy::prelude::*;
use bevy_fft_ocean::{OceanPlugin, OceanSettings};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, OceanPlugin))
        .insert_resource(OceanSettings {
            significant_height: 2.2,             // metres
            peak_wavelength: 48.0,               // metres
            wind_direction: Vec2::new(0.8, 0.6), // world XZ
            choppiness: 1.15,
            foam_half_life: 0.85,                // seconds
            seed: 42,
        })
        .run();
}
```

This starts the simulation. To see the water, supply a mesh, a material and a camera. The [example](examples/ocean.rs) shows how to bind the images from `Res<OceanTextures>` in a startup system. You can reuse the example material or bring your own lighting and art direction.

### Sample the waves

Each texture has four 256 × 256 layers. The patches repeat every **512, 120, 28 and 6.5 metres**, from long swells to short ripples. Use the same undisplaced world position for both textures so the foam follows the moving crests.

| Texture | Channels | Where to use it |
| --- | --- | --- |
| `displacement` | RGB stores XYZ offsets in metres. Alpha holds internal foam history. | Add the offsets to your vertices at mip level zero. |
| `surface` | RG stores slopes, B stores compression and A stores foam coverage. | Sum the slopes across layers for lighting. Mipmaps filter the ripples in the distance. |

For layer `i`, use `world_xz / PATCH_LENGTHS[i] + 0.5 / RESOLUTION` as the UV. Both samplers wrap. Reconstruct the normal with `normalize(vec3f(slopes.x, 1.0, slopes.y))` and clamp the combined foam to the range 0–1.

## How it works

The [compute shader](src/spectrum.wesl) models four bands of wind waves using a directional Pierson–Moskowitz spectrum. Two inverse FFT passes transform each band into a moving surface. Where the waves compress sharply, foam builds up and then fades over time. The [render plugin](src/render.rs) runs these passes once before Bevy draws the cameras.

The plugin runs independently of the WaveWorks SDK. Boat wakes, shoreline simulation and buoyancy queries are outside its scope.

## Tests

```sh
cargo test --locked
cargo test --locked --test gpu -- --ignored
```

The second command needs a compute-capable GPU. It reads back both images and checks that every band produces finite values and moves over time.

## License

[MIT](LICENSE)
