// Four non-overlapping bands of deep-water waves. Coordinates are XZ, Y up.
struct Sea {
    scales: vec4f,
    wind: vec2f,
    time: f32,
    dt: f32,
    height: f32,      // significant wave height, metres
    wavelength: f32,  // wavelength at the spectral peak
    chop: f32,
    foam_retention: f32,
    seed: u32,
}
@group(0) @binding(0) var<uniform> sea: Sea;
@group(0) @binding(1) var source: texture_2d_array<f32>;
@group(0) @binding(2) var history: texture_2d_array<f32>;
@group(0) @binding(3) var destination: texture_storage_2d_array<rgba16float, write>;

const TAU = 6.28318530718;
const N = 256u;
var<workgroup> line: array<vec4f, 256>;

fn phase(bin: vec2i, layer: u32) -> f32 {
    let b = vec2u(bin + vec2i(128));
    var h = (b.x + N * (b.y + N * layer)) ^ (sea.seed * 0x9e3779b9u);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return f32(h ^ (h >> 16u)) * (1.0 / 4294967296.0);
}

fn spectrum(p: vec2u, layer: u32) -> vec4f {
    let bin = vec2i((p + 128u) % N) - vec2i(128);
    let step_k = TAU * sea.scales[layer];
    let k = length(vec2f(bin)) * step_k;
    // Circular cutoffs leave headroom for interpolation on each grid.
    if k == 0.0 || k >= 64.0 * step_k { return vec4f(0.0); }
    if layer > 0u && k < 64.0 * TAU * sea.scales[layer - 1u] { return vec4f(0.0); }
    let dir = vec2f(bin) * (step_k / k);

    let along = dot(dir, sea.wind);
    // Directional Pierson-Moskowitz density in wave-number space. The
    // integrated variance is (Hs/4)^2. Each conjugate pair shares one phase.
    let peak = TAU / sea.wavelength;
    let b2 = 1.25 * peak * peak;
    // A normalized cos^4 lobe concentrates energy along the wind axis.
    let spread = (16.0 / (3.0 * TAU)) * along * along * along * along;
    let power = b2 * spread * exp(-b2/(k*k) - 0.0015*k*k) / (k*k*k*k);
    let amplitude = 0.25 * sea.height * sqrt(power) * step_k;
    let forward = along >= 0.0;
    let seed = phase(select(-bin, bin, forward), layer);
    let cycles = round(sqrt(9.81*k) * (1024.0 / TAU));
    let angle = TAU * (seed - fract(cycles * (sea.time / 1024.0)));
    let h = amplitude * vec2f(cos(angle), select(-1.0, 1.0, forward) * sin(angle));
    // Two complex transforms: height and Dx + i Dz. Multiplication by i
    // shifts the horizontal wave a quarter cycle toward the crest.
    let chop = sea.chop * (dir.x * vec2f(-h.y, h.x) - dir.y * h);
    return vec4f(h, chop);
}

// Each lane owns one butterfly. Inputs are bit reversed; the coefficients
// above already contain the bin width so the inverse sum is unnormalized.
fn inverse(lane: u32, a: vec4f, b: vec4f) {
    line[reverseBits(lane) >> 24u] = a;
    line[reverseBits(lane + 128u) >> 24u] = b;
    workgroupBarrier();
    for (var stride = 1u; stride < N; stride *= 2u) {
        let j = lane % stride;
        let i = 2u * (lane - j) + j;
        let angle = TAU * f32(j) / f32(2u * stride);
        let even = line[i];
        let odd = line[i + stride];
        let t = cos(angle)*odd + sin(angle)*vec4f(-odd.y, odd.x, -odd.w, odd.z);
        line[i] = even + t;
        line[i + stride] = even - t;
        workgroupBarrier();
    }
}

@compute @workgroup_size(128)
fn rows(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
    inverse(i, spectrum(vec2u(i, g.x), g.z), spectrum(vec2u(i+128u, g.x), g.z));
    // Transpose so that the second pass also reads contiguous rows.
    textureStore(destination, vec2u(g.x, i), g.z, line[i]);
    textureStore(destination, vec2u(g.x, i+128u), g.z, line[i+128u]);
}

@compute @workgroup_size(128)
fn columns(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
    inverse(i, textureLoad(source, vec2u(i, g.x), g.z, 0),
               textureLoad(source, vec2u(i+128u, g.x), g.z, 0));
    for (var j = i; j < N; j += 128u) {
        let p = vec2u(g.x, j);
        let foam = textureLoad(history, p, g.z, 0).w;
        textureStore(destination, p, g.z, vec4f(line[j].zxw, foam));
    }
}

fn at(p: vec2i, layer: u32) -> vec4f {
    return textureLoad(source, p & vec2i(255), layer, 0);
}

@compute @workgroup_size(8, 8)
fn surface(@builtin(global_invocation_id) id: vec3u) {
    let p = vec2i(id.xy);
    let l = at(p - vec2i(1,0), id.z);
    let r = at(p + vec2i(1,0), id.z);
    let b = at(p - vec2i(0,1), id.z);
    let f = at(p + vec2i(0,1), id.z);
    let scale = 0.5 * f32(N) * sea.scales[id.z];
    let dx = vec3f(1,0,0) + (r.xyz - l.xyz) * scale;
    let dz = vec3f(0,0,1) + (f.xyz - b.xyz) * scale;
    let normal = cross(dz, dx);
    // The projected area of this patch shrinks as a crest breaks.
    let fold = 1.0 - normal.y;
    let prior = mix(at(p, id.z).w, 0.25*(l.w+r.w+b.w+f.w), saturate(12.0*sea.dt));
    let foam = saturate(prior*sea.foam_retention + 10.0*sea.dt*max(0.0, fold-0.18));
    textureStore(destination, p, id.z, vec4f(normal.xz / max(normal.y, 0.25), fold, foam));
}

@compute @workgroup_size(8, 8)
fn downsample(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(destination)) { return; }
    let p = vec2i(id.xy * 2u);
    let sum = textureLoad(source, p, id.z, 0)
            + textureLoad(source, p + vec2i(1,0), id.z, 0)
            + textureLoad(source, p + vec2i(0,1), id.z, 0)
            + textureLoad(source, p + vec2i(1,1), id.z, 0);
    textureStore(destination, id.xy, id.z, sum * 0.25);
}
