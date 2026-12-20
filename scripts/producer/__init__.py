"""
The producer: what the app (main.py) uses to run a story from idea to film.

Each module is named for the job it does in a production, not for a technical pattern:
  desk.py        the story desk: drives interview, script and shot plan, keeps the costs, handles failures
  fallbacks.py   what happens when Claude is unreachable: paste your own script, a shot plan by rules
  rehearsal.py   a scripted stand-in for Claude (FakeClient), $0, for tests and demos
  framing.py     the framing check: the shotcheck ResNet-50 reads each still's shot size
  references.py  the reference structure for each shot: depth map or pose image, never the trailer frame
  screening.py   finds cached stills, clips and films made on Colab
  plain_words.py turns every number the user sees into a plain sentence
"""
