// Hypha Tier-0 interpreter on Vulkan (WGSL).
//
// Workgroup size is 32, so one workgroup is exactly one cross-lane unit.
// Lanes that return stay in the loop with alive=false: workgroupBarrier needs
// every invocation, so nobody may leave early. See docs/CROSSLANE.md.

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

var<workgroup> s_alive: array<u32, 32>;
var<workgroup> s_cross: array<u32, 32>;
var<workgroup> s_pcw: array<u32, 32>;
var<workgroup> s_aux: array<u32, 32>;
var<workgroup> s_val: array<u32, 32>;
var<workgroup> s_stop: u32;
var<workgroup> s_go: u32;
var<workgroup> s_bad: u32;
var<workgroup> s_refpc: u32;

fn sext16(x: u32) -> u32 {
  let v = x & 0xFFFFu;
  return select(v, v | 0xFFFF0000u, (v & 0x8000u) != 0u);
}

fn sext12(x: u32) -> i32 {
  let v = i32(x & 0xFFFu);
  return select(v, v - 4096, (x & 0x800u) != 0u);
}

@compute @workgroup_size(32)
fn main(
  @builtin(local_invocation_id) lid3: vec3<u32>,
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let lid = lid3.x;
  let lane = gid.x;
  var alive: bool = lane < hdr.lanes;

  var r: array<u32, 32>;
  for (var i = 0u; i < 32u; i = i + 1u) { r[i] = 0u; }

  for (var i = 0u; i < hdr.n_params; i = i + 1u) {
    if (i < 31u) { r[i + 1u] = arena[i]; }
  }

  var pc: u32 = hdr.entry;
  var aux: bool = false;
  var trap: u32 = 0u;
  var instrs: u32 = 0u;
  let ncode = arrayLength(&code);
  let narena = arrayLength(&arena);

  loop {
    // ---- publish this round's state -----------------------------------
    var w0: u32 = 0u;
    var cross: bool = false;
    if (alive) {
      if (pc < ncode) {
        w0 = code[pc];
        let o0 = w0 >> 26u;
        cross = (o0 == 0x36u || o0 == 0x37u || o0 == 0x38u);
      }
    }
    s_alive[lid] = select(0u, 1u, alive);
    s_cross[lid] = select(0u, 1u, cross);
    s_pcw[lid] = select(0xFFFFFFFFu, pc, alive);
    if (cross) {
      let a0 = (w0 >> 16u) & 31u;
      s_aux[lid] = select(0u, 1u, aux);
      s_val[lid] = r[a0];
    }
    workgroupBarrier();

    if (lid == 0u) {
      var anyalive = 0u;
      var anycross = 0u;
      for (var i = 0u; i < 32u; i = i + 1u) {
        if (s_alive[i] == 1u) {
          anyalive = 1u;
          if (s_cross[i] == 1u) { anycross = 1u; }
        }
      }
      var go = 0u;
      var bad = 0u;
      var refp = 0u;
      if (anycross == 1u) {
        for (var i = 0u; i < 32u; i = i + 1u) {
          if (s_alive[i] == 1u && s_cross[i] == 1u) { refp = s_pcw[i]; break; }
        }
        for (var i = 0u; i < 32u; i = i + 1u) {
          if (s_alive[i] == 1u && (s_cross[i] == 0u || s_pcw[i] != refp)) { bad = 1u; }
        }
        if (bad == 0u) { go = 1u; }
      }
      s_stop = select(0u, 1u, anyalive == 0u);
      s_go = go;
      s_bad = bad;
      s_refpc = refp;
    }
    workgroupBarrier();

    // workgroup-shared flags must be loaded uniformly for Tint's uniformity
    // analysis: the barriers above would otherwise sit in non-uniform flow.
    let stop = workgroupUniformLoad(&s_stop);
    let bad = workgroupUniformLoad(&s_bad);
    let go = workgroupUniformLoad(&s_go);
    let refpc = workgroupUniformLoad(&s_refpc);

    if (stop == 1u) {
      break;
    }

    if (bad == 1u) {
      if (alive) { trap = 6u; alive = false; }
    } else if (go == 1u) {
      let w = code[refpc];
      let o = w >> 26u;
      let d = (w >> 21u) & 31u;
      var res: u32 = 0u;
      if (o == 0x38u) {
        var mask: u32 = 0u;
        for (var i = 0u; i < 32u; i = i + 1u) {
          if (s_alive[i] == 1u && s_aux[i] == 1u) { mask = mask | (1u << i); }
        }
        res = mask;
      } else if (o == 0x37u) {
        var run: u32 = 0u;
        for (var i = 0u; i < 32u; i = i + 1u) {
          if (s_alive[i] == 1u && i <= lid) { run = run + s_val[i]; }
        }
        res = run;
      } else {
        var cnt: u32 = 0u;
        for (var i = 0u; i < 32u; i = i + 1u) {
          if (s_alive[i] == 1u && i < lid && s_aux[i] == 1u) { cnt = cnt + 1u; }
        }
        res = cnt;
      }
      if (alive) {
        if (d != 0u) { r[d] = res; }
        pc = pc + 1u;
        instrs = instrs + 1u;
      }
    } else if (alive) {
      // ---- one normal instruction -------------------------------------
      if (pc >= ncode) { trap = 3u; alive = false; }
      else if (instrs > hdr.step_limit) { trap = 4u; alive = false; }
      else {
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
            if (r[b] == 0u) { trap = 1u; alive = false; next = false; break; }
            r[d] = bitcast<u32>(bitcast<i32>(r[a]) / bitcast<i32>(r[b]));
          }
          case 0x08u: {
            if (r[b] == 0u) { trap = 1u; alive = false; next = false; break; }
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
          case 0x2Du: { alive = false; next = false; }
          case 0x2Fu, 0x31u: {
            let ad = i32(r[a]) + sext12(w) * 4;
            if (ad < 0 || u32(ad) + 4u > narena * 4u) { trap = 2u; alive = false; next = false; break; }
            r[d] = arena[u32(ad) / 4u];
          }
          case 0x30u, 0x32u: {
            let ad = i32(r[a]) + sext12(w) * 4;
            if (ad < 0 || u32(ad) + 4u > narena * 4u) { trap = 2u; alive = false; next = false; break; }
            arena[u32(ad) / 4u] = r[d];
          }
          case 0x39u: { r[d] = lane; }
          case 0x3Bu: { r[d] = hdr.lanes; }
          case 0x3Du: { r[d] = instrs; }
          case 0x3Eu: { trap = sext16(w); alive = false; next = false; }
          default: { trap = 3u; alive = false; next = false; }
        }

        if (next && alive) { pc = pc + 1u; }
      }
    }
  }
  if (lane < hdr.lanes) {
    outs[lane * 3u + 0u] = trap;
    outs[lane * 3u + 1u] = select(r[1], 0u, trap != 0u);
    outs[lane * 3u + 2u] = instrs;
  }
}