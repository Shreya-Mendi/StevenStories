"""
The film stage: voice, music and the edit. A story JSON plus one picture per shot (a clip, or a still
that gets a Ken Burns move) becomes a finished MP4 with each character's lines in their own voice,
music under it, and a film-reel opening and ending.

    timeline.py   where every card, shot and spoken line sits, frame-accurate
    voice.py      each line in its character's edge-tts voice, macOS `say` when offline
    music.py      the score, synthesized in numpy (ported from the SCAI film), ducked under the voice
    reel.py       opening and closing cards in the SCAI film-reel look, rendered with Playwright
    edit.py       the cut: pictures conformed to the shot durations, the mix, H.264 + AAC out
    animatic.py   a story before any stills exist: reference structure as placeholder pictures
"""
