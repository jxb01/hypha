// models_bake.js — 'model as HTML': parse <h-model>, build geometry, optimize, report.
// Pure JS, no dependencies. Runs in the browser (DOMParser) or a worker.

const DEG = Math.PI / 180;

// ---- 4x4 row-major helpers (bake-time transforms only) --------------------
const m4id = () => [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
function m4mul(a, b) {
  const o = new Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[r*4+k] * b[k*4+c];
    o[r*4+c] = s;
  }
  return o;
}
const m4t = (x,y,z) => [1,0,0,x, 0,1,0,y, 0,0,1,z, 0,0,0,1];
const m4s = (x,y,z) => [x,0,0,0, 0,y,0,0, 0,0,z,0, 0,0,0,1];
function m4rx(d) { const c=Math.cos(d*DEG), s=Math.sin(d*DEG); return [1,0,0,0, 0,c,-s,0, 0,s,c,0, 0,0,0,1]; }
function m4ry(d) { const c=Math.cos(d*DEG), s=Math.sin(d*DEG); return [c,0,s,0, 0,1,0,0, -s,0,c,0, 0,0,0,1]; }
function m4rz(d) { const c=Math.cos(d*DEG), s=Math.sin(d*DEG); return [c,-s,0,0, s,c,0,0, 0,0,1,0, 0,0,0,1]; }

function m4point(m, p) {
  const [x,y,z] = p;
  return [m[0]*x+m[1]*y+m[2]*z+m[3], m[4]*x+m[5]*y+m[6]*z+m[7], m[8]*x+m[9]*y+m[10]*z+m[11]];
}
// cofactor 3x3 = det(A) * A^-T, the correct transform for normals
function m4normal(m, n) {
  const a=m[0],b=m[1],c=m[2], d=m[4],e=m[5],f=m[6], g=m[8],h=m[9],i=m[10];
  const [x,y,z] = n;
  const nx = (e*i - f*h)*x + (c*h - b*i)*y + (b*f - c*e)*z;
  const ny = (f*g - d*i)*x + (a*i - c*g)*y + (c*d - a*f)*z;
  const nz = (d*h - e*g)*x + (b*g - a*h)*y + (a*e - b*d)*z;
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx/l, ny/l, nz/l];
}

const num = (v, d) => { const n = parseFloat(v); return Number.isFinite(n) ? n : d; };
function v3(s, d) {
  if (s == null) return d.slice();
  const t = String(s).trim().split(/\s+/).map(parseFloat);
  if (t.length === 1) return [t[0], t[0], t[0]];
  return [t[0] ?? d[0], t[1] ?? d[1], t[2] ?? d[2]];
}
function parseColor(s, d = [0.75, 0.75, 0.75]) {
  if (!s) return d;
  s = s.trim();
  if (s[0] === '#') {
    if (s.length === 4) return [0,1,2].map(i => parseInt(s[i+1]+s[i+1], 16)/255);
    return [0,1,2].map(i => parseInt(s.slice(1+i*2, 3+i*2), 16)/255);
  }
  const t = s.split(/\s+/).map(Number);
  return t.length === 3 ? t : d;
}

// ---- primitives: { pos:[], nrm:[], idx:[] } ------------------------------
function geoBox(w, h, d) {
  const x=w/2, y=h/2, z=d/2;
  const faces = [
    { n:[1,0,0],  c:[[x,-y,-z],[x,y,-z],[x,y,z],[x,-y,z]] },
    { n:[-1,0,0], c:[[-x,-y,z],[-x,y,z],[-x,y,-z],[-x,-y,-z]] },
    { n:[0,1,0],  c:[[-x,y,-z],[-x,y,z],[x,y,z],[x,y,-z]] },
    { n:[0,-1,0], c:[[-x,-y,z],[-x,-y,-z],[x,-y,-z],[x,-y,z]] },
    { n:[0,0,1],  c:[[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]] },
    { n:[0,0,-1], c:[[x,-y,-z],[-x,-y,-z],[-x,y,-z],[x,y,-z]] },
  ];
  const g = { pos: [], nrm: [], idx: [] };
  for (const f of faces) {
    const b = g.pos.length / 3;
    for (const p of f.c) { g.pos.push(...p); g.nrm.push(...f.n); }
    g.idx.push(b, b+1, b+2, b, b+2, b+3);
  }
  return g;
}

function geoSphere(r, seg = 24, rings = 16) {
  const g = { pos: [], nrm: [], idx: [] };
  for (let i = 0; i <= rings; i++) {
    const lat = -Math.PI/2 + Math.PI * i / rings;
    for (let j = 0; j <= seg; j++) {
      const lon = 2 * Math.PI * j / seg;
      const nx = Math.cos(lat) * Math.cos(lon), ny = Math.sin(lat), nz = Math.cos(lat) * Math.sin(lon);
      g.pos.push(nx*r, ny*r, nz*r); g.nrm.push(nx, ny, nz);
    }
  }
  for (let i = 0; i < rings; i++) for (let j = 0; j < seg; j++) {
    const a = i*(seg+1) + j, b = a + seg + 1;
    g.idx.push(a, b, a+1, a+1, b, b+1);
  }
  return g;
}

function geoCylinder(r, h, seg = 20) {
  const g = { pos: [], nrm: [], idx: [] };
  for (let i = 0; i < seg; i++) {
    const a0 = 2*Math.PI*i/seg, a1 = 2*Math.PI*(i+1)/seg;
    const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
    const b = g.pos.length / 3;
    g.pos.push(r*c0,-h/2,r*s0, r*c1,-h/2,r*s1, r*c1,h/2,r*s1, r*c0,h/2,r*s0);
    g.nrm.push(c0,0,s0, c1,0,s1, c1,0,s1, c0,0,s0);
    g.idx.push(b, b+2, b+1, b, b+3, b+2);
  }
  // caps
  for (const top of [true, false]) {
    const yy = top ? h/2 : -h/2, ny = top ? 1 : -1;
    const b = g.pos.length / 3;
    g.pos.push(0, yy, 0); g.nrm.push(0, ny, 0);
    for (let i = 0; i <= seg; i++) {
      const a = 2*Math.PI*i/seg;
      g.pos.push(r*Math.cos(a), yy, r*Math.sin(a)); g.nrm.push(0, ny, 0);
    }
    for (let i = 0; i < seg; i++) {
      if (top) g.idx.push(b, b+2+i, b+1+i); else g.idx.push(b, b+1+i, b+2+i);
    }
  }
  return g;
}

function geoCone(r, h, seg = 20) {
  const g = { pos: [], nrm: [], idx: [] };
  for (let i = 0; i < seg; i++) {
    const a0 = 2*Math.PI*i/seg, a1 = 2*Math.PI*(i+1)/seg;
    const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
    const nl = Math.hypot(h, r);
    const n0 = [c0*h/nl, r/nl, s0*h/nl], n1 = [c1*h/nl, r/nl, s1*h/nl];
    const b = g.pos.length / 3;
    g.pos.push(r*c0,-h/2,r*s0, 0,h/2,0, r*c1,-h/2,r*s1);
    g.nrm.push(...n0, ...n1, ...n1);
    g.idx.push(b, b+1, b+2);
  }
  const b = g.pos.length / 3;
  g.pos.push(0,-h/2,0); g.nrm.push(0,-1,0);
  for (let i = 0; i <= seg; i++) {
    const a = 2*Math.PI*i/seg;
    g.pos.push(r*Math.cos(a), -h/2, r*Math.sin(a)); g.nrm.push(0,-1,0);
  }
  for (let i = 0; i < seg; i++) g.idx.push(b, b+1+i, b+2+i);
  return g;
}

function geoTorus(R, r, segU = 28, segV = 14) {
  const g = { pos: [], nrm: [], idx: [] };
  for (let i = 0; i <= segU; i++) for (let j = 0; j <= segV; j++) {
    const u = 2*Math.PI*i/segU, v = 2*Math.PI*j/segV;
    const cu = Math.cos(u), su = Math.sin(u), cv = Math.cos(v), sv = Math.sin(v);
    g.pos.push((R + r*cv)*cu, r*sv, (R + r*cv)*su);
    g.nrm.push(cv*cu, sv, cv*su);
  }
  for (let i = 0; i < segU; i++) for (let j = 0; j < segV; j++) {
    const a = i*(segV+1)+j, b = a + segV + 1;
    g.idx.push(a, b, a+1, a+1, b, b+1);
  }
  return g;
}

// ---- walk the <h-model> tree ----------------------------------------------
function localMatrix(el) {
  const x = num(el.getAttribute('x'), 0), y = num(el.getAttribute('y'), 0), z = num(el.getAttribute('z'), 0);
  const rx = num(el.getAttribute('rx'), 0), ry = num(el.getAttribute('ry'), 0), rz = num(el.getAttribute('rz'), 0);
  const s = v3(el.getAttribute('scale'), [1,1,1]);
  const sx = num(el.getAttribute('sx'), s[0]), sy = num(el.getAttribute('sy'), s[1]), sz = num(el.getAttribute('sz'), s[2]);
  let m = m4t(x, y, z);
  m = m4mul(m, m4ry(ry)); m = m4mul(m, m4rx(rx)); m = m4mul(m, m4rz(rz));
  m = m4mul(m, m4s(sx, sy, sz));
  return m;
}

function emit(mesh, g, m, color) {
  const base = mesh.pos.length / 3;
  for (let i = 0; i < g.pos.length; i += 3) {
    const p = m4point(m, [g.pos[i], g.pos[i+1], g.pos[i+2]]);
    const n = m4normal(m, [g.nrm[i], g.nrm[i+1], g.nrm[i+2]]);
    mesh.pos.push(...p); mesh.nrm.push(...n); mesh.col.push(...color);
  }
  for (let i = 0; i < g.idx.length; i++) mesh.idx.push(base + g.idx[i]);
}

function walk(el, parent, mesh, stats) {
  for (const child of el.children) {
    const tag = child.tagName.toLowerCase();
    if (tag === 'h-instances') {
      const cnt = v3(child.getAttribute('count'), [1,1,1]).map(v => Math.max(1, Math.round(v)));
      const step = v3(child.getAttribute('step'), [0,0,0]);
      for (let i = 0; i < cnt[0]; i++) for (let j = 0; j < cnt[1]; j++) for (let k = 0; k < cnt[2]; k++) {
        const off = m4t(i*step[0], j*step[1], k*step[2]);
        walk(child, m4mul(parent, off), mesh, stats);
      }
      continue;
    }
    const m = m4mul(parent, localMatrix(child));
    const color = parseColor(child.getAttribute('color'), [0.72, 0.72, 0.72]);
    let g = null;
    if (tag === 'h-box') { const a = v3(child.getAttribute('size'), [1,1,1]); g = geoBox(a[0], a[1], a[2]); }
    else if (tag === 'h-sphere') g = geoSphere(num(child.getAttribute('radius'), 0.5));
    else if (tag === 'h-cylinder') g = geoCylinder(num(child.getAttribute('radius'), 0.3), num(child.getAttribute('height'), 1));
    else if (tag === 'h-cone') g = geoCone(num(child.getAttribute('radius'), 0.3), num(child.getAttribute('height'), 1));
    else if (tag === 'h-torus') g = geoTorus(num(child.getAttribute('R'), 0.5), num(child.getAttribute('r'), 0.15));
    if (g) { emit(mesh, g, m, color); stats.parts++; }
    if (child.children.length) walk(child, m, mesh, stats);
  }
}

// ---- optimizers -----------------------------------------------------------
function weld(mesh) {
  const map = new Map(), ni = new Uint32Array(mesh.idx.length);
  const pos = [], nrm = [], col = [];
  for (let i = 0; i < mesh.idx.length; i++) {
    const v = mesh.idx[i] * 3;
    const k = mesh.pos[v].toFixed(5) + ',' + mesh.pos[v+1].toFixed(5) + ',' + mesh.pos[v+2].toFixed(5) + '|' +
      mesh.nrm[v].toFixed(4) + ',' + mesh.nrm[v+1].toFixed(4) + ',' + mesh.nrm[v+2].toFixed(4) + '|' +
      mesh.col[v].toFixed(3) + ',' + mesh.col[v+1].toFixed(3) + ',' + mesh.col[v+2].toFixed(3);
    let w = map.get(k);
    if (w === undefined) {
      w = pos.length / 3; map.set(k, w);
      pos.push(mesh.pos[v], mesh.pos[v+1], mesh.pos[v+2]);
      nrm.push(mesh.nrm[v], mesh.nrm[v+1], mesh.nrm[v+2]);
      col.push(mesh.col[v], mesh.col[v+1], mesh.col[v+2]);
    }
    ni[i] = w;
  }
  return { pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), col: Float32Array.from(col), idx: ni };
}

// vertex clustering (grid) decimation — cheap, deterministic, good enough for LOD
function lodCluster(mesh, cells) {
  const n = mesh.pos.length / 3;
  let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
    const v = mesh.pos[i*3+k]; if (v < mn[k]) mn[k] = v; if (v > mx[k]) mx[k] = v;
  }
  const size = Math.max(mx[0]-mn[0], mx[1]-mn[1], mx[2]-mn[2]) || 1;
  const cell = size / cells;
  const map = new Map();
  const of = new Uint32Array(n);
  const acc = [];
  for (let i = 0; i < n; i++) {
    const cx = Math.floor((mesh.pos[i*3]-mn[0])/cell), cy = Math.floor((mesh.pos[i*3+1]-mn[1])/cell), cz = Math.floor((mesh.pos[i*3+2]-mn[2])/cell);
    const k = cx + ',' + cy + ',' + cz;
    let id = map.get(k);
    if (id === undefined) { id = acc.length; map.set(k, id); acc.push([0,0,0,0,0,0,0,0,0,0]); }
    of[i] = id;
    const a = acc[id];
    a[0]+=mesh.pos[i*3]; a[1]+=mesh.pos[i*3+1]; a[2]+=mesh.pos[i*3+2];
    a[3]+=mesh.nrm[i*3]; a[4]+=mesh.nrm[i*3+1]; a[5]+=mesh.nrm[i*3+2];
    a[6]+=mesh.col[i*3]; a[7]+=mesh.col[i*3+1]; a[8]+=mesh.col[i*3+2]; a[9]++;
  }
  const pos = new Float32Array(acc.length*3), nrm = new Float32Array(acc.length*3), col = new Float32Array(acc.length*3);
  for (let i = 0; i < acc.length; i++) {
    const a = acc[i], c = a[9];
    pos[i*3]=a[0]/c; pos[i*3+1]=a[1]/c; pos[i*3+2]=a[2]/c;
    let l = Math.hypot(a[3], a[4], a[5]) || 1;
    nrm[i*3]=a[3]/l; nrm[i*3+1]=a[4]/l; nrm[i*3+2]=a[5]/l;
    col[i*3]=a[6]/c; col[i*3+1]=a[7]/c; col[i*3+2]=a[8]/c;
  }
  const idx = [];
  for (let i = 0; i < mesh.idx.length; i += 3) {
    const a = of[mesh.idx[i]], b = of[mesh.idx[i+1]], c = of[mesh.idx[i+2]];
    if (a === b || b === c || a === c) continue;
    // drop zero-area slivers
    const ax=pos[a*3], ay=pos[a*3+1], az=pos[a*3+2], bx=pos[b*3], by=pos[b*3+1], bz=pos[b*3+2], cx=pos[c*3], cy=pos[c*3+1], cz=pos[c*3+2];
    const ux=bx-ax, uy=by-ay, uz=bz-az, vx=cx-ax, vy=cy-ay, vz=cz-az;
    const nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    if (nx*nx+ny*ny+nz*nz < 1e-16) continue;
    idx.push(a, b, c);
  }
  return { pos, nrm, col, idx: Uint32Array.from(idx) };
}

// pick the clustering that lands closest to the target triangle ratio without
// collapsing the mesh to nothing (thin geometry can disappear at coarse grids).
function pickLod(mesh, targetRatio) {
  const base = mesh.idx.length / 3;
  let best = null, bestErr = Infinity;
  for (const cells of [40, 32, 24, 18, 14, 10, 7, 5]) {
    const m = weld(lodCluster(mesh, cells));
    const t = m.idx.length / 3;
    if (t === 0) continue;
    const err = Math.abs(t - base * targetRatio);
    if (err < bestErr) { bestErr = err; best = m; }
    if (t <= base * targetRatio * 1.25 && t >= base * targetRatio * 0.5) return m;
  }
  return best;
}

function aabbOf(mesh) {
  let mn = [Infinity,Infinity,Infinity], mx = [-Infinity,-Infinity,-Infinity];
  for (let i = 0; i < mesh.pos.length; i += 3) for (let k = 0; k < 3; k++) {
    if (mesh.pos[i+k] < mn[k]) mn[k] = mesh.pos[i+k];
    if (mesh.pos[i+k] > mx[k]) mx[k] = mesh.pos[i+k];
  }
  return { min: mn, max: mx };
}

export function bakeModel(src, opts = {}) {
  const t0 = performance.now();
  const doc = new DOMParser().parseFromString(src, 'text/html');
  const model = doc.querySelector('h-model');
  if (!model) throw new Error('model source needs an <h-model> root element');
  const name = model.getAttribute('name') || 'model';
  const stats = { parts: 0 };
  const raw = { pos: [], nrm: [], col: [], idx: [] };
  walk(model, m4id(), raw, stats);
  if (!raw.idx.length) throw new Error('model has no geometry (use h-box / h-sphere / h-cylinder / h-cone / h-torus)');

  const welded = weld(raw);
  const lods = [welded];
  for (const target of [0.55, 0.22]) {
    const m = pickLod(welded, target);
    lods.push(m || welded);
  }

  const tris = m => m.idx.length / 3;
  const bytes = m => m.pos.length * 4 * 3 + m.idx.byteLength;
  const report = {
    name,
    parts: stats.parts,
    sourceTris: raw.idx.length / 3,
    weldedTris: tris(welded),
    weldedVerts: welded.pos.length / 3,
    lodTris: lods.map(tris),
    lodVerts: lods.map(m => m.pos.length / 3),
    bytes: lods.map(bytes),
    aabb: aabbOf(welded),
    ms: +(performance.now() - t0).toFixed(2),
  };
  return { name, lods, report };
}

export function signedVolume(mesh) {
  let v = 0;
  for (let i = 0; i < mesh.idx.length; i += 3) {
    const a = mesh.idx[i]*3, b = mesh.idx[i+1]*3, c = mesh.idx[i+2]*3;
    const ax=mesh.pos[a], ay=mesh.pos[a+1], az=mesh.pos[a+2];
    const bx=mesh.pos[b], by=mesh.pos[b+1], bz=mesh.pos[b+2];
    const cx=mesh.pos[c], cy=mesh.pos[c+1], cz=mesh.pos[c+2];
    v += (ax*(by*cz-bz*cy) - ay*(bx*cz-bz*cx) + az*(bx*cy-by*cx)) / 6;
  }
  return v;
}