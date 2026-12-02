// Poster A1 (portrait) — Signorini project, MVA robotics class.
// Layout: thin title banner, then 2 columns x 2 rows of equal-size panels.

#import "diagrams.typ": cube-diagram, regimes, cone-vs-pyramid, cone-pyramid-3d, ccp-takeoff

// ---------- Theme: "academic" (Libertinus serif, slate green, hairlines) ----------
#let accent = rgb("#1f5f5b")
#let accent-light = rgb("#eef4f3")
#let ink = rgb("#1b1f24")
#let muted = rgb("#5f6670")
#let rule = rgb("#c9d3d2")
#let panel-bg = rgb("#f4f8f7") // background of the 4 parts
#let algo-bg = rgb("#e6efed")  // background of the algorithm blocks
#let body-size = 15pt

#set page(
  paper: "a1",
  margin: (x: 22mm, top: 18mm, bottom: 22mm),
  fill: white,
  footer-descent: 35%,
  footer: align(center, text(size: 13pt, fill: muted)[
    #smallcaps[Reference:] Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, J. Carpentier,
    _Contact Models in Robotics: a Comparative Analysis_, arXiv:2304.06372, 2024.
  ]),
)
#set text(font: "Libertinus Serif", size: body-size, lang: "en", fill: ink)
#set par(justify: true, leading: 0.6em)
#show math.equation: set text(font: "New Computer Modern Math")
#set list(indent: 0.5em, marker: text(fill: accent)[•])

// Panel: centered small-caps title over a hairline, no box.
#let panel(title, body, full: true) = block(
  width: 100%,
  height: if full { 100% } else { auto },
  fill: panel-bg,
  radius: 4pt,
  inset: (x: 6mm, top: 4mm, bottom: 6mm),
  {
    align(center, text(size: 30pt, fill: accent, smallcaps(title)))
    v(-2mm)
    line(length: 100%, stroke: 0.8pt + accent.lighten(40%))
    block(above: 5mm, body)
  },
)

// Sub-heading inside a panel.
#let sub(t) = block(above: 8mm, below: 4mm, text(fill: accent, size: 20pt, style: "italic", t))

// Figure caption, and a full-width figure with its caption.
#let caption(t) = block(above: 2mm, below: 3mm, text(size: 0.85em, fill: muted, t))
#let fig(path, cap) = { image(path, width: 100%); caption(cap) }
// Figures sit on a white card so they stand out from the tinted panels.
#let figure-img(path) = block(above: 3mm, below: 4mm, width: 100%, fill: white,
  stroke: 0.6pt + rule, radius: 3pt, inset: (x: 3mm, y: 2.5mm), image(path, width: 100%))

// Placeholder for a figure that is not generated yet.
#let placeholder(label, height: 60mm) = block(
  width: 100%,
  height: height,
  fill: accent-light,
  align(center + horizon, text(fill: accent, style: "italic", label)),
)

#let yes = text(fill: rgb("#2e7d32"))[✓]
#let no = text(fill: rgb("#c0392b"))[✗]

// One algorithm of a family: italic name + short note, then its update below.
#let alg(name, note, eq: none) = block(above: 3.5mm, below: 0mm, width: 100%, {
  text(fill: accent, weight: "bold", style: "italic")[#name.]
  h(1.5mm)
  text(fill: muted, note)
  if eq != none { block(above: 2.5mm, below: 0mm, width: 100%, inset: (left: 4mm), eq) }
})

// Full name of a model, shown after its acronym in a card header.
#let full(t) = text(size: 0.68em, fill: muted)[#t]

// Law badges: Signorini, Coulomb, Max. dissipation.
#let badges(marks) = {
  let names = ([Signorini], [Coulomb], [MDP])
  for (n, m) in names.zip(marks) {
    text(size: 0.88em, fill: muted)[#n #m]
    h(4mm)
  }
}

// Card describing one contact model. Left: problem, then comment.
// Right: the algorithms of the family, then an optional figure.
#let model-card(name, users, marks, problem, pc, algs, fig: none) = block(
  width: 100%,
  fill: white,
  stroke: 0.6pt + rule,
  radius: 3pt,
  inset: (x: 7mm, y: 5.5mm),
  {
    set par(justify: false, spacing: 0.9em)
    show math.equation.where(block: true): set block(above: 0.6em, below: 0.6em)
    grid(
      columns: (auto, 1fr),
      align: (left + bottom, right + bottom),
      [#text(size: 25pt, fill: accent, name) #h(2mm) #text(size: 0.85em, fill: muted, style: "italic")[#users]],
      badges(marks),
    )
    v(1.5mm)
    grid(
      columns: (1.3fr, 1fr),
      column-gutter: 7mm,
      [#problem #v(1mm) #pc],
      block(width: 100%, fill: algo-bg, radius: 3pt, inset: (x: 4mm, top: 1mm, bottom: 4mm),
        [#algs #if fig != none { v(3mm); align(center, fig) }]),
    )
  },
)

// Minimal pseudo-code box with numbered lines, book style (rules above and below).
#let algo(..lines) = block(
  width: 100%,
  fill: algo-bg,
  radius: 3pt,
  stroke: (top: 0.8pt + ink, bottom: 0.8pt + ink),
  inset: (x: 5mm, y: 5mm),
  {
    set par(justify: false)
    text(fill: accent)[#smallcaps[Algorithm:] _generic PGS_]
    v(1mm)
    line(length: 100%, stroke: 0.4pt + rule)
    v(2mm)
    let ls = lines.pos()
    grid(
      columns: (1.6em, 1fr),
      row-gutter: 4.5mm,
      ..ls.enumerate().map(((k, l)) => (text(size: 0.85em, fill: muted, str(k + 1)), l)).flatten(),
    )
  },
)

// ---------- Title ----------
#let banner = block(width: 100%, below: 0mm, align(center, stack(
  spacing: 5mm,
  text(size: 64pt, bottom-edge: "descender")[Contact Models in Robotics],
  v(1mm),
  text(size: 19pt)[#smallcaps[Arthur Fournier] #h(4mm) · #h(4mm) MVA, Robotics],
  line(length: 40%, stroke: 0.8pt + accent),
)))

// ---------- Banner + two independent columns ----------
// Left: panel 1 sized by its content, panel 3 takes the rest.
// Right: panel 2 sized by its content, panel 4 takes the rest.
#grid(
  columns: (1fr, 1fr),
  rows: (auto, 1fr),
  column-gutter: 16mm,
  row-gutter: 10mm,

  grid.cell(colspan: 2, banner),

  grid(
    rows: (auto, 1fr),
    row-gutter: 8mm,
    // ---- 1. The problem ----
    panel(full: false)[1\. The contact problem][
      *Example: a cube on the ground.* At each time step (semi-implicit Euler,
      $Delta t = 1$ ms) the simulator must find one impulse
      $lambda_i in RR^3$ per contact point, expressed in the local frame $(t_1, t_2, n)$.

      #grid(
        columns: (auto, 1fr),
        column-gutter: 6mm,
        align: horizon,
        cube-diagram,
        [
          Impulses and contact velocities are linked by the *Delassus matrix*:
          $ c = G lambda + g, quad G = J M^(-1) J^top, quad g = J v_f. $
          For the cube, 4 contacts give 12 unknowns for only 6 degrees of freedom:
          $G$ is *singular* and the forces are not unique.
        ],
      )

      #sub[Three physical laws]
      #grid(
        columns: (1fr, 1.25fr),
        column-gutter: 6mm,
        align: horizon,
        [
          - *Signorini* (no interpenetration):
            $ 0 <= lambda_N perp c_N >= 0 $
          - *Coulomb* (friction cone):
            $ lambda in K_mu = {lambda : norm(lambda_T) <= mu lambda_N} $
          - *Maximum dissipation*, when sliding:
            $ lambda_T = -mu lambda_N c_T / norm(c_T) $
        ],
        regimes,
      )

      #sub[The exact problem]
      #grid(
        columns: (1.9fr, 1fr),
        column-gutter: 8mm,
        align: horizon,
        block(
          fill: accent-light,
          radius: 4pt,
          inset: (x: 6mm, y: 4mm),
          [
            #text(fill: accent, weight: "bold")[Nonlinear Complementarity Problem (NCP).] For each contact $i$:
            $
              lambda_i in K_mu, quad
              c_i + Gamma(c_i) in K_mu^*, quad
              lambda_i^top (c_i + Gamma(c_i)) = 0
            $
            with $c = G lambda + g$, the dual cone $K_mu^* = {c : c_N >= mu norm(c_T)}$
            and the De Saxcé correction $Gamma(c) = (0, 0, mu norm(c_T))$.
          ],
        ),
        [The exact problem (NCP) is *non-smooth* and *non-convex*. Simulators
         relax it, and each relaxation gives up at least one physical law.],
      )
    ],

    // ---- 3. Physical artifacts ----
    panel[3\. Physical artifacts][
      #sub[Sliding mass: the CCP takes off]
      A 1 kg point mass is launched at $v_0 = 2$ m/s along the ground ($mu = 0.5$).
      NCP and RaiSim keep it on the ground and follow the analytical energy decay.
      The CCP returns $c_N = mu norm(c_T) > 0$: the mass takes off, bounces up to
      33 mm, and its energy only drops at each impact.
      #figure-img("figures/e1_height_energy.svg")
      The separation per contact step is exactly $Delta t thin mu norm(c_T)$
      (left, Anitescu's law), but the take-off velocity persists: the mean height
      scales like $(mu v)^2 \/ g_0$ and does *not* vanish when $Delta t -> 0$ (right).
      #figure-img("figures/e1_levitation_law.svg")

      #sub[Diagonal push: the pyramid bends the trajectory]
      The same mass is launched at $30 degree$ from the $x$ axis. With the 4-facet
      pyramid, friction points to a vertex ($45 degree$): it deviates by $15 degree$
      to $45 degree$ from $-c_T$ and the trajectory bends towards the $x$ axis.
      With 8 facets the deviation is halved but remains.
      #figure-img("figures/e2_trajectories.svg")

      #sub[Dragged cube: internal forces]
      A 1 kg cube on its 4 corners is dragged along $x$ by a force growing from
      0 to 20 N in 1 s, and starts sliding at $t approx 0.2$ s. By symmetry, the
      $y$ impulses of the corners should vanish. Per-contact solvers converge to
      arbitrary solutions with impulses that cancel pairwise (NCP/PGS behaves
      like CCP/PGS; RaiSim keeps them while sliding); ADMM finds none.
      #figure-img("figures/e3_internal_forces.svg")
    ],
  ),

  grid(
    rows: (auto, 1fr),
    row-gutter: 8mm,
    // ---- 2. Models ----
    panel(full: false)[2\. Four contact models][
      #grid(
        columns: 1fr,
        row-gutter: 4mm,
        model-card([LCP #full[Linear Complementarity Problem]], [ODE, Bullet, PhysX], (yes, no, no),
          [Cone replaced by the pyramid
           $tilde(K)_mu = {lambda_N >= 0, norm(lambda_T)_infinity <= mu lambda_N}$:
           $ tilde(K)_mu in.rev lambda perp c + tilde(Gamma)(c) in tilde(K)_mu^* $],
          [A standard LCP with mature direct solvers, but maximum dissipation on a
           pyramid snaps $lambda_T$ to a corner, making friction *anisotropic*,
           which bends sliding trajectories.
           #v(2mm)
           #grid(
             columns: (1fr, 1fr),
             column-gutter: 4mm,
             align: center + bottom,
             cone-pyramid-3d(facets: 4, len: 2cm),
             cone-pyramid-3d(facets: 8, len: 2cm),
             text(size: 0.85em)[cone and 4-facet pyramid],
             text(size: 0.85em)[cone and 8-facet pyramid],
           )],
          [#alg([PGS], [normal step, then tangential step clipped to the pyramid],
             eq: $ lambda_N & <- max(0, lambda_N - c_N / G_(N N)) \
               lambda_T & <- "clip"_([-mu lambda_N, thin mu lambda_N]) (lambda_T - c_T / G_(T T)) $)
           #alg[Lemke, Dantzig][direct pivoting methods (ODE, Bullet)]],
          fig: cone-vs-pyramid(len: 1.1cm),
        ),
        [
          #v(2mm)
          #grid(
            columns: (1fr, 1.2fr),
            column-gutter: 7mm,
            align: horizon,
            [
              #sub[Projected Gauss–Seidel]
              *One loop for all models:* PGS updates one contact at a time
              using its diagonal block
              $G_(i i)$, the others being frozen. Simple, cheap and
              early-stoppable, it is the default solver of many simulators, but
              it stalls at mild accuracy, fails on ill-conditioned $G$ and
              creates *internal forces* at stiction.
            ],
            algo(
              [*Input:* $G, g, mu$, warm start $lambda$, relaxation $alpha$],
              [*for* $k = 1, ..., k_max$ *do*],
              [#h(1.2em) *for* each contact $i = 1, ..., n_c$ *do*],
              [#h(2.4em) $c_i <- G_(i :) lambda + g_i$ #h(1fr) #text(fill: gray)[current velocity]],
              [#h(2.4em) $lambda_i^* <- Pi_i (G_(i i), lambda_i, c_i, mu_i)$ #h(1fr) #text(fill: gray)[local solve]],
              [#h(2.4em) $lambda_i <- (1 - alpha) lambda_i + alpha lambda_i^*$],
              [#h(1.2em) *if* $epsilon_"abs" (lambda) <= 10^(-6)$ *then return* $lambda$],
            ),
          )
          #v(2mm)
        ],
        model-card([CCP #full[Cone Complementarity Problem]], [MuJoCo, Drake], (no, yes, yes),
          [Drop the De Saxcé term: the KKT conditions of a *convex* QP,
           $ K_mu in.rev lambda perp c in K_mu^* <=> min_(lambda in K_mu) 1/2 lambda^top G lambda + g^top lambda $],
          [Convexity gives robust solvers with guarantees (ADMM, Newton), but
           Signorini is lost when sliding: $c_N = mu norm(c_T) > 0$ and the object
           *takes off*.
           #v(2mm)
           #align(center, ccp-takeoff(len: 1.3cm))
           #align(center, text(size: 0.85em)[sliding: $c perp lambda$ lies on $partial K_mu^*$, so $c_N > 0$])],
          [#alg([PGS], [gradient step, then projection on the cone],
             eq: $ lambda_i <- "proj"_(K_mu) (lambda_i - 3 / ("tr" G_(i i)) thin c_i) $)
           #alg([ADMM], [solves the QP on the left: finds a $lambda$ minimizing
             its unconstrained part, projects it on the cone, then a dual
             variable corrects the gap between the two, until they agree])
           #alg([Newton], [minimizes the primal problem in velocities, which is
             smooth only with a compliance $R > 0$],
             eq: $ min_v 1/2 norm(v - v_f)_M^2 + 1/2 norm(P^R_(K_mu) (y(J v)))_R^2 $)],
        ),
        model-card([RaiSim #full[per-contact model of the RaiSim simulator]], [], (yes, yes, no),
          [The CCP restricted, per contact, to the plane of zero normal velocity:
           $ min_(lambda in K_mu inter {c_N = 0}) 1/2 lambda^top G_(i i) lambda + tilde(g)_i^top lambda $],
          [Restores Signorini with cheap local solves, but friction no longer opposes
           sliding: the MDP is no longer respected. The guessed contact mode can
           be wrong, so convergence is not guaranteed.],
          [#alg([Bisection], [guess the contact mode (take-off, stick or
             slide) from $tilde(g)_i = c_i - G_(i i) lambda_i$],
             eq: [#v(3mm) $ lambda_i = cases(
               gap: #0.9em,
               0 & quad "if" tilde(g)_N > 0,
               -G_(i i)^(-1) tilde(g)_i & quad "if it lies in" K_mu,
               lambda_i^"slide" & quad "otherwise",
             ) $])
           #v(4mm)
           #align(center, text(size: 0.9em)[with $lambda_i^"slide"$ found by bisection \ on $K_mu inter {c_N = 0}$])],
        ),
        model-card([NCP #full[Nonlinear Complementarity Problem]], [reference], (yes, yes, yes),
          [The exact laws, with the De Saxcé correction $Gamma(c) = (0, 0, mu norm(c_T))$:
           $ K_mu in.rev lambda perp c + Gamma(c) in K_mu^* $],
          [The only model satisfying all three laws, hence our reference. It is
           non-convex and non-smooth, so no solver can guarantee convergence.],
          [#alg([PGS], [as for the LCP, but the tangential step is projected on the disk],
             eq: $ lambda_T <- "proj"_(norm(dot) <= mu lambda_N) (lambda_T - c_T / G_(T T)) $)
           #alg([Staggered projections], [fixed point between two convex QPs],
             eq: $ lambda_N^(k+1) = "QP"_N (lambda_T^k), quad
               lambda_T^(k+1) = "QP"_T (lambda_N^(k+1)) $)],
        ),
      )
    ],

    // ---- 4. Robustness & take-home ----
    panel[4\. Robustness & take-home messages][
      #sub[Heavy on light: ill-conditioning]
      A $10^3$ kg mass rests on a $10^(-3)$ kg one. The conditioning
      $"cond"(G) = sigma_max (G) \/ sigma_min (G)$, ratio of the extreme singular
      values of $G$, measures how much a small error on $c$ is amplified on
      $lambda$, and how strongly contacts are coupled. Here it reaches
      $"cond"(G) approx 4 m_2 \/ m_1 = 4 dot 10^6$.
      PGS and RaiSim stall at $10^(-2)$ after $10^4$ iterations, while ADMM
      converges in 16 and the staggered projections in 1. Varying the mass ratio
      (right), PGS breaks down beyond $approx 10^3$ and RaiSim loses accuracy
      from $approx 10$.
      #block(above: 3mm, below: 4mm, width: 100%, fill: white, stroke: 0.6pt + rule,
        radius: 3pt, inset: (x: 3mm, y: 2.5mm), grid(
          columns: (1fr, 1fr),
          column-gutter: 4mm,
          image("figures/e4_convergence.svg", width: 100%),
          image("figures/e4_mass_ratio.svg", width: 100%),
        ))

      #sub[Take-home messages]
      - *Every relaxation leaves an artifact.* The CCP takes off when sliding,
        the LCP pyramid bends trajectories and RaiSim loses maximum dissipation.
      - *Per-contact solvers* (PGS, RaiSim) are cheap but inject internal
        forces and fail on ill-conditioned problems.
      - *Global solvers* (ADMM, staggered projections) are robust, but
        no model–solver pair is both exact and guaranteed to converge.
    ],
  ),
)
