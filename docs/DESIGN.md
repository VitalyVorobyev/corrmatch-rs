# Design

![Pipeline: compile, coarse scan, select, refine per level, localize](../book/images/pipeline.svg)

## When to stop halving

A template of a few pixels matches anywhere. Halving stops before the shorter
side falls below 12 pixels, or when less than 2 % of the contrast is left.

## How to halve

Averaging 2×2 pixels leaves aliasing: fine detail turns into a pattern that
depends on where the object sits on the pixel grid. The filter `[1 3 3 1]/8`
passes only a quarter as much energy at the new resolution limit. Like the average,
it does not shift the image. Below, a knurled part is halved twice, once as the
template and once as part of the image. The average leaves a false pattern that
differs between the two; the filter removes it:

![Template, image and their difference for both filters](../book/images/pyramid.png)

`u8` and `u16` images are filtered in integers and rounded once per level.

## Rotated and scaled templates

For each level the full-resolution template is filtered like the image but not
halved. Each pose samples it once, at the resolution of the level. The result
covers the rotated rectangle, so nothing is cut off, and pixels outside the
template do not count.

## Reproducible scores

Every score needs three sums: the image pixels under the template, their squares,
and their products with the template. For `u8` and `u16` these are exact integers.
For `f32`, every placement adds its pixels in the same order. The number of threads
and the vector width therefore cannot change a result. Poses are rendered with the
platform's sine, cosine and logarithm, so the last digits can differ between
operating systems.

## From candidates to matches

Candidates are local maxima of the score, so one strong object cannot use up all
places. The coarsest level keeps four times `beam_width` of them, because scores
there are less reliable. `min_score` is applied only at full resolution.

Finally, the angle and scale steps are halved down to their minimum, and a
parabola through the best score and its neighbours gives the fraction. This raises
the score most for objects between two grid poses, which can therefore overtake
others. The template shows by how much: its score against itself, half a step away.
Every candidate within twice that loss of the best ones is refined before the final
ranking.

## The last hundredths of a pixel

The peak of the score is not exactly where the object is: the score is known only
at whole pixels, and uneven lighting or a covered corner shifts it. The last step
therefore compares pixels instead of scores. A least-squares fit finds the position,
angle and scale at which the template explains the image best, together with an
offset, a gain and a linear gradient of the brightness.

- **The template is interpolated, not the image.** Interpolating a noisy image
  smooths it by an amount that depends on the position, which biases the result. A
  cubic B-spline through the template pixels keeps fine detail in place.
- **The pixels are weighted with the gradient of the image, not of the template.**
  Interpolation smooths the template's own noise too, most of all halfway between
  pixels, and a plain fit would prefer such places. The noise of the image is
  independent of the template's, so its gradient has no such preference.
- **Pixels that do not fit lose weight.** This ignores a covered corner or a
  reflection.
- **The fit starts from the refined pose.** From the raw grid, the ends of a long
  template can start half a pixel off, and the fit may settle on a wrong angle.
- **It stays near the start** in directions the template does not determine, such
  as along stripes. If it moves too far away, the result of the parabola is kept.

About 4000 pixels are enough, so the cost hardly grows with the template. The fit
does not change the score, which is that of the best whole-pixel position. So only
the matches that are returned need it. A caller that refines matches itself can
disable it (`least_squares`).
