// Render pipeline for the WebGPU demo: reads particle state straight out of
// the Hypha arena (same storage buffer the interpreter writes).

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) col: vec3<f32>,
};

@group(0) @binding(0) var<storage, read> arena: array<u32>;

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
  let c = corners[vi];
  let pbase = arena[0] / 4u;
  let w = pbase + ii * 4u;
  let px = bitcast<f32>(arena[w]);
  let py = bitcast<f32>(arena[w + 1u]);
  let vx = bitcast<f32>(arena[w + 2u]);
  let vy = bitcast<f32>(arena[w + 3u]);
  let speed = sqrt(vx * vx + vy * vy);
  let t = clamp(speed * 6.0, 0.0, 1.0);
  let col = mix(vec3<f32>(0.18, 0.45, 1.0), vec3<f32>(1.0, 0.62, 0.25), t);
  let center = vec2<f32>(px * 2.0 - 1.0, 1.0 - py * 2.0);
  let r = 0.009;
  let size = vec2<f32>(r * (540.0 / 960.0), r);
  var out: VOut;
  out.pos = vec4<f32>(center + c * size, 0.0, 1.0);
  out.uv = c;
  out.col = col;
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let d = length(in.uv);
  let a = smoothstep(1.0, 0.0, d);
  let a2 = a * a * 0.9;
  return vec4<f32>(in.col * a2, a2);
}