---
kb_type: product_chunk
product: candleHolder
variant: longCandleHolder
subvariant: even_hole_count
units: inch
tags:
  - cnc
  - gcode
  - parametric
  - even_holes
---

## Long candle-holder (even hole count) — spacing logic

### Use when
- The user wants an **even** number of candle holes (e.g. 2, 4, 6, 8).

### Parameters (macro variables)
- `#1`: **hole spacing** along X (example: `3.375`)
- `#2`: **hole depth** (example: `0.25`)
- `#3`: **hole count** (must be even)

### Placement pattern
- There is **no center hole**.
- Holes are centered at:
  - \( \pm(#1/2) \), \( \pm(3#1/2) \), \( \pm(5#1/2) \), ...

### Quick example
If `#1=3.375` and `#3=6`, hole centers are:
- `X = ±1.6875`, `±5.0625`, `±8.4375`

