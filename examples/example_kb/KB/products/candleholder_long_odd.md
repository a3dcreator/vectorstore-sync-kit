---
kb_type: product_chunk
product: candleHolder
variant: longCandleHolder
subvariant: odd_hole_count
units: inch
tags:
  - cnc
  - gcode
  - parametric
  - odd_holes
---

## Long candle-holder (odd hole count) — spacing logic

### Use when
- The user wants an **odd** number of candle holes (e.g. 5, 7, 9).

### Parameters (macro variables)
- `#1`: **hole spacing** along X (example: `3.375`)
- `#2`: **hole depth** (example: `0.25`)
- `#3`: **hole count** (must be odd)

### Placement pattern
- There is a **center hole at X=0**.
- Remaining holes are placed symmetrically at:
  - \( \pm #1 \), \( \pm 2#1 \), \( \pm 3#1 \), ...

### Quick example
If `#1=3.375` and `#3=7`, hole centers are:
- `X = 0`, `±3.375`, `±6.75`, `±10.125`

