"""
The shoot: one GPU session that turns a planned story into footage and sound.

For each shot of a story it makes a keyframe still (stills stage), animates it (animate stage), and
generates the shot's sound effects; for the whole scene it generates a music cue. The edit stage
(scripts/film) then cuts the footage with the voices into the finished film.

First used for round-one on 2026-12-19, with one model per step and no bake-off (Shreya: "Keep the
plan, shrink the GPU work... lets do this and see if it's good, and then we can improve").
"""
