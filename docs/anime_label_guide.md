# Anime shot-size labeling guide

One frame, one label. The classes are the same five used for the live-action trailer frames
(`scripts/shotcheck/labels.py`), so one grader can check both modes. This file is the single
source: the labeling page shows it, and the Claude labeler gets it word for word as its
instructions.

## The five classes

Judge by the main character: the largest, sharpest or most central one. Judge by where the frame
edge cuts the body, not by what is hidden behind things in the foreground.

| Key | Class | What fills the frame |
|---|---|---|
| 1 | ECS, extreme close-up | A detail: eyes, a mouth, a hand, or a small object fills the frame. |
| 2 | CS, close-up | A face, or a head and shoulders down to about the chest. |
| 3 | MS, medium shot | A character from about the waist up. |
| 4 | FS, full shot | A character from about the knees up, or the whole body, filling most of the frame height. |
| 5 | LS, long shot | Characters look small in a wide view of the place, or tiny in a landscape. |

Coarse classes, used to grade anime stills: close = ECS + CS, medium = MS, wide = FS + LS.

## Anime cases

- **Several characters.** Use the main one. If two are equally main, use the one closer to the camera.
- **Animals, creatures, robots.** Use the same body proportions on their body: head and chest is a
  close-up, the top half is a medium shot, the whole body filling the frame is a full shot.
- **Chibi or super-deformed bodies.** Go by how much of the body the frame shows, not by real
  proportions. A whole chibi body filling the frame is a full shot.
- **Camera angle does not change the size.** A low angle looking up at a whole body is still a
  full shot.
- **Letterbox bars and black borders** are ignored.
- **No face in frame.** When the frame shows only part of a body, such as hands, an arm, legs or
  feet, and that part fills the frame, it is a detail shot: ECS. If the head is cut off but most
  of the body shows, judge by how much of the body the frame holds, as if the head were there:
  down to the waist is MS, down to the knees or feet is FS.
- **A place with no character.** A wide view of a place is LS. An object filling the frame is ECS.
- **Motion blur and speed lines.** Label the framing if you can still read where the body is cut.
- **Between two classes.** Pick the closer one. On the labeling page, press U as well if you are
  truly unsure (the frame keeps your label and gets an unsure flag).

## Drop the frame (D) when

- effects fill the frame (an explosion, beam, smoke or flash) and no character or place can be read,
- it is text, a title card, a logo or credits,
- it is a split screen, a montage of panels, or a frame mid-transition between two shots,
- it is not animation (live action, a photo, a sketch or storyboard),
- it is too dark, bright or blurred to see the framing.
