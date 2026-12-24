# Roadmap

corrmatch finds rigid, flat templates in grayscale images on the CPU, with
reproducible results. GPU backends, feature matching and deformable templates are
out of scope.

## Under consideration

- **Masked templates** in the main search. Today the whole rectangle counts, so
  background around the object lowers the score. `lowlevel::MaskedTemplate` scores
  masks already, but without a pyramid.
- **Matches that cross the image border**, scored on the visible part.
- **Faster search for small templates.** Those of about 32 pixels cannot be halved
  often, so the exhaustive scan is large, above all with rotation. An early exit
  based on a bound of the score would help.
- **Validation on camera images** of an object at known poses, with real lighting
  changes and perspective.
- **Benchmarks on x86-64.** The workflow `bench.yml` compares two versions there, but
  no results are published yet.

## Known limits

- Scale from 0.5 to 2.
- Fine texture loses contrast when halved. The pyramid then stops early, and the
  search takes longer.
- Repetitive patterns have several equally good places, and which one ranks first
  depends on noise.
