// Diagrams drawn natively with CeTZ.
#import "@preview/cetz:0.4.2"

#let col-lam = rgb("#c0392b") // impulses
#let col-vel = rgb("#2e7d32") // velocities
#let col-frame = rgb("#1f5f5b")
#let mu-val = 0.5

// Friction cone (2D cut) with apex at p, height h.
#let cone(p, h, fill-col) = {
  import cetz.draw: *
  let (x, y) = p
  line((x, y), (x - mu-val * h, y + h), (x + mu-val * h, y + h), close: true,
    fill: fill-col.transparentize(80%), stroke: (paint: fill-col, dash: "dashed", thickness: 0.8pt))
}

#let arrow(a, b, col, lbl: none, side: "south", w: 1.4pt) = {
  import cetz.draw: *
  line(a, b, stroke: (paint: col, thickness: w), mark: (end: ">", fill: col, scale: 0.8))
  if lbl != none { content(b, text(fill: col, lbl), anchor: side, padding: 3pt) }
}

// Side view of a cube sliding on the ground, with contact frames and cones.
#let cube-diagram = cetz.canvas(length: 1.6cm, {
  import cetz.draw: *
  // ground
  line((0.5, 0), (8, 0), stroke: 1.2pt)
  for i in range(0, 15) {
    let x = 0.8 + i * 0.5
    line((x, 0), (x - 0.3, -0.3), stroke: 0.5pt + gray)
  }
  // cube
  rect((2, 0), (6, 4), fill: rgb("#eef4f3"), stroke: 1.2pt + col-frame)
  content((4, 3.3), [$m, I$])
  arrow((4.5, 2.6), (6.8, 2.6), col-vel, lbl: $v$, side: "west")
  arrow((4, 2.4), (4, 1.2), black, lbl: $m g$, side: "north", w: 1pt)
  // contact points: cone, frame, impulse
  for (x, tilt) in ((2, -0.45), (6, -0.45)) {
    cone((x, 0), 2.2, col-lam)
    arrow((x, 0), (x, 1.3), col-frame, lbl: $n$, side: "south", w: 1pt)
    arrow((x, 0), (x + 1.1, 0), col-frame, lbl: $t$, side: "north", w: 1pt)
    arrow((x, 0), (x + tilt, 0.9), col-lam, lbl: $lambda_i$, side: "east")
    circle((x, 0), radius: 0.09, fill: black)
  }
})

// One regime: cone, impulse lam and contact velocity c (relative coordinates).
#let regime(lam, c, caption) = {
  set align(center)
  cetz.canvas(length: 1.2cm, {
    import cetz.draw: *
    line((-1.6, 0), (1.6, 0), stroke: 1pt)
    cone((0, 0), 2, col-lam)
    if lam == none { circle((0, 0), radius: 0.12, fill: col-lam, stroke: none) }
    else { arrow((0, 0), lam, col-lam, lbl: $lambda$, side: "south") }
    if c == none { content((0, -0.35), text(fill: col-vel, $c = 0$), anchor: "north") }
    else { arrow((0, 0), c, col-vel, lbl: $c$, side: "west") }
  })
  v(2pt)
  caption
}

#let regimes = grid(
  columns: (1fr, 1fr, 1fr),
  column-gutter: 4mm,
  regime(none, (0.9, 1.4), [*Take-off*\ $lambda = 0, thick c_N > 0$]),
  regime((0.35, 1.5), none, [*Stick*\ $lambda$ inside $K_mu$]),
  regime((-1, 2), (1.3, 0), [*Slide*\ $lambda in partial K_mu$,\ opposite to $c_T$]),
)

// Top view of the tangential plane: disk (cone) vs square (pyramid).
// Maximum dissipation picks the point opposite to c_T: on the square it is a corner.
#let cone-vs-pyramid(len: 2cm) = cetz.canvas(length: len, {
  import cetz.draw: *
  let a = 25deg
  rect((-1, -1), (1, 1), fill: rgb("#f3e5d8"), stroke: (paint: rgb("#e67e22"), thickness: 1.2pt))
  circle((0, 0), radius: 1, fill: col-lam.transparentize(85%), stroke: (paint: col-lam, thickness: 1.2pt))
  arrow((0, 0), (1.3 * calc.cos(a), 1.3 * calc.sin(a)), col-vel, lbl: $c_T$, side: "west")
  arrow((0, 0), (-calc.cos(a), -calc.sin(a)), col-lam, lbl: [cone], side: "east")
  arrow((0, 0), (-1, -1), rgb("#e67e22"), lbl: [pyramid], side: "north")
})

// 3D view of the friction cone K_mu and of its circumscribed n-facet pyramid
// (facet normals at angles 2 pi k / n, edges in between: n = 4 gives
// ||lambda_T||_inf <= mu lambda_N, as in the solver).
#let cone-pyramid-3d(facets: 4, len: 1cm, mu: 0.6, h: 1.6) = cetz.canvas(length: len, {
  import cetz.draw: *
  let col-pyr = rgb("#e67e22")
  let az = -25deg
  let el = 30deg
  // orthographic projection: rotate about the vertical axis, then tilt
  let proj(p) = {
    let (x, y, z) = p
    let xr = x * calc.cos(az) - y * calc.sin(az)
    let depth = x * calc.sin(az) + y * calc.cos(az)
    (xr, z * calc.cos(el) + depth * calc.sin(el))
  }
  let depth-of(p) = p.at(0) * calc.sin(az) + p.at(1) * calc.cos(az)
  let apex = (0, 0, 0)

  // pyramid: top polygon and edges from the apex (back edges dashed)
  let r = mu * h / calc.cos(calc.pi / facets)
  let verts = range(0, facets).map(k => {
    let phi = 2 * calc.pi * k / facets + calc.pi / facets
    (r * calc.cos(phi), r * calc.sin(phi), h)
  })
  line(..verts.map(proj), close: true, fill: col-pyr.transparentize(85%), stroke: none)

  // cone: top circle and its two silhouette lines
  let circle-pts = range(0, 73).map(k => {
    let t = 2 * calc.pi * k / 72
    (mu * h * calc.cos(t), mu * h * calc.sin(t), h)
  })
  let circle-2d = circle-pts.map(proj)
  let xs = circle-2d.map(q => q.at(0))
  let left = circle-2d.at(xs.position(x => x == calc.min(..xs)))
  let right = circle-2d.at(xs.position(x => x == calc.max(..xs)))
  line(proj(apex), left, right, close: true, fill: col-lam.transparentize(85%), stroke: none)
  line(..circle-2d, close: true, fill: col-lam.transparentize(80%), stroke: 1pt + col-lam)
  line(proj(apex), left, stroke: 1pt + col-lam)
  line(proj(apex), right, stroke: 1pt + col-lam)

  line(..verts.map(proj), close: true, stroke: 1.2pt + col-pyr)
  for v in verts {
    let back = depth-of(v) > 0.05
    line(proj(apex), proj(v), stroke: (paint: col-pyr, thickness: 1pt, dash: if back { "dashed" } else { none }))
  }

  // normal axis
  arrow(proj(apex), proj((0, 0, h * 1.35)), col-frame, lbl: $lambda_N$, side: "south", w: 1pt)
  circle(proj(apex), radius: 0.05, fill: black)
})

// CCP while sliding: lambda on the cone boundary, c on the dual cone boundary,
// orthogonal to lambda; its normal part c_N = mu ||c_T|| > 0 lifts the object.
#let ccp-takeoff(len: 1.2cm) = cetz.canvas(length: len, {
  import cetz.draw: *
  // ground
  line((-2.2, 0), (2.6, 0), stroke: 1pt)
  for i in range(0, 10) {
    let x = -2 + i * 0.5
    line((x, 0), (x - 0.25, -0.25), stroke: 0.5pt + gray)
  }
  // friction cone K_mu and dual cone K_mu^* (boundary c_N = mu |c_T|)
  cone((0, 0), 2, col-lam)
  line((0, 0), (2.4, mu-val * 2.4), stroke: (paint: col-vel, dash: "dashed", thickness: 0.8pt))
  line((0, 0), (-2.2, mu-val * 2.2), stroke: (paint: col-vel, dash: "dashed", thickness: 0.8pt))
  content((-2.25, mu-val * 2.2), text(fill: col-vel, size: 0.85em, $K_mu^*$), anchor: "east")
  content((1.05, 2.0), text(fill: col-lam, size: 0.85em, $K_mu$), anchor: "west")
  // lambda opposite to sliding, c orthogonal to lambda
  arrow((0, 0), (-mu-val * 1.6, 1.6), col-lam, lbl: $lambda$, side: "east")
  let c = (1.8, mu-val * 1.8)
  arrow((0, 0), c, col-vel, lbl: $c$, side: "west")
  // normal component of c
  line((c.at(0), 0), c, stroke: (paint: col-vel, thickness: 0.8pt, dash: "dotted"))
  content((c.at(0) + 0.1, c.at(1) / 2), text(fill: col-vel, size: 0.85em, $c_N > 0$), anchor: "west")
})
