import bevy_pbr::render::{
    forward_io::{Vertex, decompress_vertex},
    mesh_view_bindings::view,
};

struct Water {
    lengths: vec4f,
    sky: u32,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> water: Water;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var displacement: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var surface: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var repeat_linear: sampler;

struct Interpolants {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) rest: vec2f,
}

fn wave_uv(xz: vec2f, band: i32) -> vec2f {
    // The inverse FFT places the sample at the centre of texel zero.
    return xz / water.lengths[band] + 0.5 / f32(textureDimensions(surface).x);
}

@vertex
fn vertex(input: Vertex) -> Interpolants {
    var p = decompress_vertex(input, input.instance_index).position;
    var rest = p.xz;
    if water.sky == 0u {
        // Concentrate the plane's vertices near the camera.
        rest = sign(p.xz) * 2.0 * (exp2(abs(p.xz) * 11.0) - 1.0);
        p = vec3f(rest.x, 0.0, rest.y);
        let distance_to_eye = length(p - view.world_position);
        for (var i = 0; i < 4; i++) {
            // Let the fragment shader handle waves shorter than a grid cell.
            let weight = 1.0 - smoothstep(0.35, 1.6, distance_to_eye / water.lengths[i]);
            p += weight * textureSampleLevel(displacement, repeat_linear, wave_uv(rest, i), i, 0.0).xyz;
        }
    }
    return Interpolants(view.clip_from_world * vec4f(p, 1.0), p, rest);
}

const SUN = vec3f(0.38, 0.125, -1.0);

fn random(p: vec2f) -> f32 {
    var a = fract(p.xyx * vec3f(0.1031, 0.1137, 0.1379));
    a += dot(a, a.yzx + 33.33);
    return fract((a.x + a.y) * a.z);
}

fn noise(p: vec2f) -> f32 {
    let a = floor(p);
    let b = smoothstep(vec2f(0.0), vec2f(1.0), fract(p));
    return mix(mix(random(a), random(a + vec2f(1.0, 0.0)), b.x),
               mix(random(a + vec2f(0.0, 1.0)), random(a + 1.0), b.x), b.y);
}

fn sky(ray: vec3f) -> vec3f {
    let h = max(0.0, ray.y);
    let angle = length(ray - normalize(SUN));
    let horizon = mix(vec3f(0.94, 0.66, 0.56), vec3f(2.1, 0.72, 0.24), exp(-2.1 * angle));
    let blue = mix(vec3f(0.205, 0.46, 0.82), vec3f(0.028, 0.15, 0.4), smoothstep(0.0, 0.375, h));
    let light = mix(horizon, blue, 1.0 - exp(-7.0 * h));
    return light + vec3f(2.7, 1.08, 0.32) * exp(-8.0 * angle);
}

fn sunset(ray: vec3f) -> vec3f {
    let angle = length(ray - normalize(SUN));
    let sun = 1.0 - smoothstep(0.021, 0.024, angle);
    var p = ray.xz * vec2f(1.25, 2.5) / max(ray.y + 0.08, 0.02);
    var vapor = 0.0;
    var amplitude = 0.5;
    for (var i = 0; i < 6; i++) {
        vapor += amplitude * noise(p);
        p = mat2x2f(vec2f(1.72, 1.11), vec2f(-1.11, 1.72)) * p;
        amplitude *= 0.51;
    }
    let veil = smoothstep(0.48, 0.79, vapor) * smoothstep(0.005, 0.11, ray.y);
    let cloud = mix(vec3f(1.3, 0.78, 0.55), vec3f(0.27, 0.32, 0.48), smoothstep(0.57, 0.82, vapor));
    return mix(sky(ray), cloud + exp(-4.0 * angle), 0.84 * veil)
        + vec3f(10.0, 7.0, 3.2) * sun;
}

fn shade_water(input: Interpolants, ray: vec3f) -> vec3f {
    var field = vec4f(0.0);
    for (var i = 0; i < 4; i++) {
        field += textureSampleBias(surface, repeat_linear, wave_uv(input.rest, i), i, -0.5);
    }
    let n = normalize(vec3f(field.x, 1.0, field.y));
    let light = normalize(SUN);
    let reflected = reflect(ray, n);
    let grazing = 1.0 - saturate(dot(-ray, n));
    let fresnel = 0.022 + 0.978 * pow(grazing, 5.0);

    // Light transmitted through thin crests and reflected from the sky.
    let crest = smoothstep(-0.4, 1.4, input.world.y + 0.85 * field.z);
    let scatter = 0.3 + 0.7 * saturate(dot(n, light) + 0.35);
    let deep = vec3f(0.002, 0.025, 0.058);
    let teal = vec3f(0.005, 0.32, 0.335);
    let below = mix(deep, teal, crest * scatter);
    let reflection = sky(vec3f(reflected.x, abs(reflected.y), reflected.z));
    var color = mix(below, reflection, fresnel);

    // Broaden glints as the mip chain filters out the shortest waves.
    let dist = length(input.world - view.world_position);
    let roughness = mix(0.048, 0.18, smoothstep(10.0, 230.0, dist));
    let delta = length(reflected - light) / roughness;
    let glint = exp(-delta * delta) * fresnel / (roughness * roughness);
    color += vec3f(0.52, 0.23, 0.08) * glint;
    let bubbles = noise(input.rest * 9.0) * 0.5 + noise(input.rest * 1.9) * 0.5;
    let coverage = smoothstep(0.2, 0.86, field.a + 0.42 * (bubbles - 0.5));
    let white = vec3f(0.85, 0.90, 0.93) * (0.66 + 0.6 * saturate(dot(n, light)));
    color = mix(color, white, coverage);
    return mix(color, 0.52 * sky(ray), 1.0 - exp(-0.0016 * dist));
}

@fragment
fn fragment(input: Interpolants) -> @location(0) vec4f {
    let ray = normalize(input.world - view.world_position);
    var color: vec3f;
    if water.sky == 1u {
        color = sunset(ray);
    } else {
        color = shade_water(input, ray);
    }
    return vec4f(1.0 - exp(-color), 1.0);
}
