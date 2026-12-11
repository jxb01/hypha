// Hypha Tier-0 interpreter, FAST variant: no workgroup barriers.
// Used when the module contains no cross-lane ops (the common case).
// Workgroup size 64, every lane returns as soon as it is done, so there is no
// lockstep and no barrier. BALLOT/SCAN/COMPACT are not implemented here: the
// dispatcher picks interp.wgsl instead when the module needs them.

struct Meta {
  lanes: u32,
  n_params: u32,
  entry: u32,
  step_limit: u32,
};

@group(0) @binding(0) var<storage, read>       code: array<u32>;
@group(0) @binding(1) var<storage, read>       konst: array<u32>;
@group(0) @binding(2) var<storage, read>       jumps: array<u32>;
@group(0) @binding(3) var<storage, read_write> arena: array<u32>;
@group(0) @binding(4) var<storage, read_write> outs: array<u32>;
@group(0) @binding(5) var<uniform>             hdr: Meta;

fn sext16(x: u32) -> u32 {
  let v = x & 0xFFFFu;
  return select(v, v | 0xFFFF0000u, (v & 0x8000u) != 0u);
}

fn sext12(x: u32) -> i32 {
  let v = i32(x & 0xFFFu);
  return select(v, v - 4096, (x & 0x800u) != 0u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let lane = gid.x;
  if (lane >= hdr.lanes) { return; }

  var r: array<u32, 32>;
  for (var i = 0u; i < 32u; i = i + 1u) { r[i] = 0u; }
  for (var i = 0u; i < hdr.n_params; i = i + 1u) {
    if (i < 31u) { r[i + 1u] = arena[i]; }
  }

  var pc: u32 = hdr.entry;
  var aux: bool = false;
  var trap: u32 = 0u;
  var instrs: u32 = 0u;
  var running: bool = true;
  let ncode = arrayLength(&code);
  let narena = arrayLength(&arena);

  loop {
    if (!running) { break; }
    if (pc >= ncode) { trap = 3u; break; }
    if (instrs > hdr.step_limit) { trap = 4u; break; }

    let w = code[pc];
    let op = w >> 26u;
    let d = (w >> 21u) & 31u;
    let a = (w >> 16u) & 31u;
    let b = (w >> 11u) & 31u;
    instrs = instrs + 1u;
    var next: bool = true;

    switch (op) {
      case 0x00u: { r[d] = konst[w & 0x1FFFFFu]; }
      case 0x01u: { r[d] = sext16(w); }
      case 0x02u: { r[d] = r[a]; }
      case 0x03u: { r[d] = r[a] + sext16(w); }
      case 0x04u: { r[d] = r[a] + r[b]; }
      case 0x05u: { r[d] = r[a] - r[b]; }
      case 0x06u: { r[d] = r[a] * r[b]; }
      case 0x07u: {
        if (r[b] == 0u) { trap = 1u; running = false; next = false; break; }
        r[d] = bitcast<u32>(bitcast<i32>(r[a]) / bitcast<i32>(r[b]));
      }
      case 0x08u: {
        if (r[b] == 0u) { trap = 1u; running = false; next = false; break; }
        r[d] = bitcast<u32>(bitcast<i32>(r[a]) % bitcast<i32>(r[b]));
      }
      case 0x09u: { r[d] = bitcast<u32>(-bitcast<i32>(r[a])); }
      case 0x0Au: { r[d] = r[a] & r[b]; }
      case 0x0Bu: { r[d] = r[a] | r[b]; }
      case 0x0Cu: { r[d] = r[a] ^ r[b]; }
      case 0x0Du: { r[d] = r[a] << (r[b] & 31u); }
      case 0x0Eu: { r[d] = r[a] >> (r[b] & 31u); }
      case 0x0Fu: { r[d] = bitcast<u32>(bitcast<i32>(r[a]) >> (r[b] & 31u)); }
      case 0x10u: { r[d] = ~r[a]; }
      case 0x11u: { r[d] = bitcast<u32>(bitcast<f32>(r[a]) + bitcast<f32>(r[b])); }
      case 0x12u: { r[d] = bitcast<u32>(bitcast<f32>(r[a]) - bitcast<f32>(r[b])); }
      case 0x13u: { r[d] = bitcast<u32>(bitcast<f32>(r[a]) * bitcast<f32>(r[b])); }
      case 0x14u: { r[d] = bitcast<u32>(bitcast<f32>(r[a]) / bitcast<f32>(r[b])); }
      case 0x15u: { r[d] = bitcast<u32>(sqrt(bitcast<f32>(r[a]))); }
      case 0x16u: { r[d] = r[a] & 0x7FFFFFFFu; }
      case 0x17u: { r[d] = r[a] ^ 0x80000000u; }
      case 0x33u: { r[d] = bitcast<u32>(f32(bitcast<i32>(r[a]))); }
      case 0x34u: { r[d] = u32(i32(bitcast<f32>(r[a]))); }
      case 0x35u: { r[d] = bitcast<u32>(exp(bitcast<f32>(r[a]))); }
      case 0x2Eu: {
        let f = w & 0x7FFu;
        let x = bitcast<f32>(r[a]);
        let y = bitcast<f32>(r[b]);
        var v = x;
        if (f == 0u) { v = sin(x); } else if (f == 1u) { v = cos(x); } else if (f == 2u) { v = atan2(x, y); }
        r[d] = bitcast<u32>(v);
      }
      case 0x18u: { r[d] = bitcast<u32>(min(bitcast<f32>(r[a]), bitcast<f32>(r[b]))); }
      case 0x19u: { r[d] = bitcast<u32>(max(bitcast<f32>(r[a]), bitcast<f32>(r[b]))); }
      case 0x1Au: { aux = r[a] == r[b]; }
      case 0x1Bu: { aux = r[a] != r[b]; }
      case 0x1Cu: { aux = bitcast<i32>(r[a]) < bitcast<i32>(r[b]); }
      case 0x1Du: { aux = bitcast<i32>(r[a]) <= bitcast<i32>(r[b]); }
      case 0x1Eu: { aux = bitcast<i32>(r[a]) > bitcast<i32>(r[b]); }
      case 0x1Fu: { aux = bitcast<i32>(r[a]) >= bitcast<i32>(r[b]); }
      case 0x20u: { aux = bitcast<f32>(r[a]) == bitcast<f32>(r[b]); }
      case 0x21u: { aux = bitcast<f32>(r[a]) != bitcast<f32>(r[b]); }
      case 0x22u: { aux = bitcast<f32>(r[a]) < bitcast<f32>(r[b]); }
      case 0x23u: { aux = bitcast<f32>(r[a]) <= bitcast<f32>(r[b]); }
      case 0x24u: { aux = bitcast<f32>(r[a]) > bitcast<f32>(r[b]); }
      case 0x25u: { aux = bitcast<f32>(r[a]) >= bitcast<f32>(r[b]); }
      case 0x26u: { if (!aux) { pc = jumps[pc] + 1u; next = false; } }
      case 0x27u: { pc = jumps[pc] + 1u; next = false; }
      case 0x28u: { }
      case 0x29u: { }
      case 0x2Au: { pc = jumps[pc] + 1u; next = false; }
      case 0x2Bu: { pc = jumps[pc] + 1u; next = false; }
      case 0x2Cu: { pc = jumps[pc] + 1u; next = false; }
      case 0x2Du: { running = false; next = false; }
      case 0x2Fu, 0x31u: {
        let ad = i32(r[a]) + sext12(w) * 4;
        if (ad < 0 || u32(ad) + 4u > narena * 4u) { trap = 2u; running = false; next = false; break; }
        r[d] = arena[u32(ad) / 4u];
      }
      case 0x30u, 0x32u: {
        let ad = i32(r[a]) + sext12(w) * 4;
        if (ad < 0 || u32(ad) + 4u > narena * 4u) { trap = 2u; running = false; next = false; break; }
        arena[u32(ad) / 4u] = r[d];
      }
      case 0x39u: { r[d] = lane; }
      case 0x3Bu: { r[d] = hdr.lanes; }
      case 0x3Du: { r[d] = instrs; }
      case 0x3Eu: { trap = sext16(w); running = false; next = false; }
      default: { trap = 3u; running = false; next = false; }
    }

    if (next && running) { pc = pc + 1u; }
  }

  outs[lane * 3u + 0u] = trap;
  outs[lane * 3u + 1u] = select(r[1], 0u, trap != 0u);
  outs[lane * 3u + 2u] = instrs;
}