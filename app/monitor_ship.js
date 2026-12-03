"use strict";
// The ship for the monitor's waiting screen: a low-poly line set, made by hand. x runs aft to
// fore, y up, z to starboard. The page (monitor.html) draws it; without this file it shows the
// plain text. Sets window.SHIP = { v: [[x, y, z], ...], e: [[i, j], ...] }.
(() => {
  const v = [], e = [];
  const pt = p => v.push(p) - 1;
  const line = (a, b) => e.push([a, b]);
  const loop = ids => ids.forEach((id, i) => line(id, ids[(i + 1) % ids.length]));
  const lerp = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);

  // A ring of n points around the x axis, at x, centred on (y, z).
  const ring = (x, cy, cz, ry, rz, n) =>
    Array.from({ length: n }, (_, i) => {
      const a = (i / n) * Math.PI * 2;
      return pt([x, cy + Math.cos(a) * ry, cz + Math.sin(a) * rz]);
    });
  // Two rectangles (aft and fore, each [y0, y1, z0, z1] at its x) joined at the corners.
  function frustum(x0, r0, x1, r1) {
    const corners = (x, [y0, y1, z0, z1]) => [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]].map(pt);
    const a = corners(x0, r0), b = corners(x1, r1);
    loop(a); loop(b);
    a.forEach((id, i) => line(id, b[i]));
    return { a, b };
  }
  // A quad's corners as points, so panels can be laid on a face.
  const P = id => v[id];
  function panel(q, u0, u1, w0, w1) {  // q: 4 corners in order; u along q0->q3, w along q0->q1
    const at = (u, w) => lerp(lerp(P(q[0]), P(q[3]), u), lerp(P(q[1]), P(q[2]), u), w);
    loop([at(u0, w0), at(u0, w1), at(u1, w1), at(u1, w0)].map(pt));
  }

  // The hull: a long box, then the wedge of the prow, its top sloping down to a narrower front.
  const hull = frustum(-5, [-1.2, 1.2, -1.3, 1.3], 1.4, [-1.2, 1.2, -1.3, 1.3]);
  const prow = frustum(1.4, [-1.2, 1.2, -1.3, 1.3], 4.2, [-0.9, 0.2, -0.75, 0.75]);
  // The name panel on each flank of the prow (a plain plate), and the hull's plating lines.
  const [h0, h1, h2, h3] = hull.b, [f0, f1, f2, f3] = prow.b;
  panel([h3, h2, f2, f3], 0.12, 0.62, 0.3, 0.68);  // starboard
  panel([h0, h1, f1, f0], 0.12, 0.62, 0.3, 0.68);  // port
  for (const t of [0.3, 0.62]) {                    // ribs round the hull
    const x = -5 + 6.4 * t;
    loop([[x, -1.2, -1.3], [x, 1.2, -1.3], [x, 1.2, 1.3], [x, -1.2, 1.3]].map(pt));
  }
  for (const z of [-1.3, 1.3]) {                    // a long strake down each side
    line(pt([-5, -0.35, z]), pt([1.4, -0.35, z]));
  }
  line(pt([-5, 1.2, 0]), pt([1.4, 1.2, 0]));         // the spine along the top

  // The engine aft: a cylinder with a flange, and a nozzle ring.
  const rings = [ring(-5, 0.25, 0, 0.75, 0.75, 10), ring(-5.5, 0.25, 0, 0.75, 0.75, 10),
                 ring(-5.6, 0.25, 0, 0.9, 0.9, 10), ring(-6.3, 0.25, 0, 0.6, 0.6, 10)];
  rings.forEach(loop);
  for (let i = 0; i < 10; i += 2) for (let r = 0; r < 3; r++) line(rings[r][i], rings[r + 1][i]);

  // The scoop forward: spars from a collar at the bow splaying out, with hoops along them.
  const spars = 8, collar = ring(4.4, -0.35, 0, 0.45, 0.45, spars);
  loop(collar);
  collar.forEach(id => line(id, pt([4.2, P(id)[1], P(id)[2]])));
  const hoops = [[6, 1.2], [7.6, 2.0], [9.2, 2.8]].map(([x, r]) => ring(x, -0.35, 0, r, r, spars));
  hoops.forEach(loop);
  for (let i = 0; i < spars; i++) {
    line(collar[i], hoops[0][i]);
    line(hoops[0][i], hoops[1][i]);
    line(hoops[1][i], hoops[2][i]);
  }

  // The asteroid lump under the hull: a rough sphere, its bumps fixed (no randomness).
  const lat = 4, lon = 7, bump = (i, j) => 0.82 + 0.18 * Math.sin(i * 2.3 + j * 1.7) * Math.cos(j * 3.1 - i);
  const cx = -2.2, cy = -2.0, rows = [];
  for (let i = 1; i < lat; i++) {
    const phi = (i / lat) * Math.PI, row = [];
    for (let j = 0; j < lon; j++) {
      const th = (j / lon) * Math.PI * 2, k = bump(i, j);
      row.push(pt([cx + Math.sin(phi) * Math.cos(th) * 1.9 * k, cy + Math.cos(phi) * 1.0 * k,
                   Math.sin(phi) * Math.sin(th) * 1.3 * k]));
    }
    loop(row);
    rows.push(row);
  }
  const top = pt([cx + 0.2, cy + 0.95, 0.1]), bottom = pt([cx - 0.1, cy - 1.05, -0.1]);
  for (let j = 0; j < lon; j++) {
    line(top, rows[0][j]);
    for (let i = 0; i < rows.length - 1; i++) line(rows[i][j], rows[i + 1][j]);
    line(rows[rows.length - 1][j], bottom);
  }

  // Domes and pods on top.
  function dome(x, z, r) {
    const base = Array.from({ length: 8 }, (_, i) => {
      const a = (i / 8) * Math.PI * 2;
      return pt([x + Math.cos(a) * r, 1.2, z + Math.sin(a) * r]);
    });
    const mid = Array.from({ length: 8 }, (_, i) => {
      const a = (i / 8) * Math.PI * 2;
      return pt([x + Math.cos(a) * r * 0.7, 1.2 + r * 0.7, z + Math.sin(a) * r * 0.7]);
    });
    const cap = pt([x, 1.2 + r, z]);
    loop(base); loop(mid);
    for (let i = 0; i < 8; i += 2) { line(base[i], mid[i]); line(mid[i], cap); }
  }
  dome(-4.1, -0.6, 0.45);
  dome(-3.2, 0.7, 0.35);
  dome(-1.0, -0.5, 0.3);
  function pod(x, z, l, w, h) {
    frustum(x, [1.2, 1.2 + h, z - w, z + w], x + l, [1.2, 1.2 + h, z - w, z + w]);
  }
  pod(-2.4, -0.2, 0.9, 0.3, 0.25);
  pod(-0.2, 0.6, 1.1, 0.25, 0.2);
  pod(-4.6, 0.6, 0.5, 0.3, 0.35);
  // The long canister low on the port flank, aft.
  const can = [ring(-4.2, -0.9, -1.55, 0.25, 0.25, 6), ring(-2.8, -0.9, -1.55, 0.25, 0.25, 6)];
  can.forEach(loop);
  for (let i = 0; i < 6; i += 2) line(can[0][i], can[1][i]);

  window.SHIP = { v, e };
})();
