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
