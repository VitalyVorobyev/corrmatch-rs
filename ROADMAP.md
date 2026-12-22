# Roadmap

corrmatch finds rigid, flat templates in grayscale images on the CPU, with
reproducible results. GPU backends, feature matching and deformable templates are
out of scope.

## Under consideration

- **Least-squares refinement** of the final position, angle and scale. The current
  parabola through the best score and its neighbours is off by 0.09 px in
  the median for objects between pixels, and by up to 0.6 px if the background next to
  the object is uneven.
- **Masked templates** in the main search. Today the whole rectangle counts, so
  background around the object lowers the score. `lowlevel::MaskedTemplate` scores
  masks already, but without a pyramid.
- **Matches that cross the image border**, scored on the visible part.
- **Faster search for small templates.** Those of about 32 pixels cannot be halved
  often, so the exhaustive scan is large, above all with rotation. An early exit
  based on a bound of the score would help.
- **Validation on photographs** with known poses. All current tests use synthetic
  scenes.
- **Benchmarks on x86-64.**

## Known limits

- Scale from 0.5 to 2.
- Fine texture loses contrast when halved. The pyramid then stops early, and the
  search takes longer.
- Repetitive patterns have several equally good places, and which one ranks first
  depends on noise.
