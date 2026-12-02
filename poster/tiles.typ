// Split poster.pdf (A1 portrait) into 8 A4 landscape sheets (2 columns x 4 rows).
// Each tile is scaled so it fits inside the printer's non-printable margins,
// with crop marks at its corners: cut along the marks, then butt the sheets.
#let cols = 2
#let rows = 4
#let tile-w = 594mm / cols // 297 mm
#let tile-h = 841mm / rows // 210.25 mm
#let margin = 7mm
#let s = (297mm - 2 * margin) / tile-w // ~0.953, same scale for every tile
#let w = tile-w * s
#let h = tile-h * s

#set page(paper: "a4", flipped: true, margin: 0mm)
#set text(font: "Libertinus Serif", size: 8pt, fill: luma(110))

#let mark = 0.3pt + black
#let crop-marks = {
  let x0 = margin
  let y0 = (210mm - h) / 2
  for (x, y) in ((x0, y0), (x0 + w, y0), (x0, y0 + h), (x0 + w, y0 + h)) {
    // short ticks outside the tile, along its edges
    let dx = if x == x0 { -1 } else { 1 }
    let dy = if y == y0 { -1 } else { 1 }
    place(line(start: (x + dx * 1mm, y), end: (x + dx * 5mm, y), stroke: mark))
    place(line(start: (x, y + dy * 1mm), end: (x, y + dy * 5mm), stroke: mark))
  }
}

#for r in range(rows) {
  for c in range(cols) {
    let y0 = (210mm - h) / 2
    place(dx: margin, dy: y0, block(width: w, height: h, clip: true,
      // both sizes are given, otherwise the image is fitted (and cropped) to the tile
      place(top + left, dx: -c * w, dy: -r * h,
        image("poster.pdf", width: 594mm * s, height: 841mm * s))))
    crop-marks
    place(bottom + center, dy: -1.5mm,
      [Sheet #(r * cols + c + 1)/8 · row #(r + 1), column #(c + 1) · print at 100 % (actual size)])
    if r * cols + c + 1 < rows * cols { pagebreak() }
  }
}
