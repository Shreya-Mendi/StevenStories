# Public-domain films for the cinematic shot LoRA

**Superseded 2026-10-15** by the newer-open-models plan (see `docs/decisions.md`). Kept as a fallback
in case the bake-off shows open models cannot hit planned shot scales.

Checked 2026-10-15. Public-domain status from Wikipedia's "List of films in the public domain in the
United States". Identifiers, resolutions and sizes from the archive.org metadata API. Nothing downloaded
yet. Colorized "4K 60FPS" re-uploads are excluded.

| # | Film | Year | archive.org identifier | File | Resolution | Size | PD reason (Wikipedia) |
|---|---|---|---|---|---|---|---|
| 1 | Charade | 1963 | `charade-1963-cary-grant-audrey-hepburn-comedy-mystery-romance-thriller-full-movie` | `Charade_READY.mp4` | 1280x720 | 0.42 GB | Defective copyright notice (music and story still copyrighted) |
| 2 | McLintock! | 1963 | `mclintok_widescreen` | `McLintock.mp4` | 640x276 | 1.55 GB | Not renewed |
| 3 | The Terror | 1963 | `RogerCormansTheTerror720p` | `theterror720p.mkv` | 1280x720 | 3.51 GB | No registration on file |
| 4 | Santa Claus Conquers the Martians | 1964 | `SantaClausConquerstheMartians1964` | `SantaClausConquerstheMartians1964.mp4` | 640x480 | 0.48 GB | Missing notice |
| 5 | Royal Wedding | 1951 | `royal_wedding` | `royal_wedding.mp4` | 640x480 | 0.57 GB | Not renewed |
| 6 | Life with Father | 1947 | `LifeWithFather` | `LifeWithFather.mp4` | 600x480 | 0.73 GB | Not renewed |
| 7 | The Little Princess | 1939 | `TheLittlePrincess1939` | `The_Little_Princess.mp4` | 605x480 | 0.58 GB | Not renewed |
| 8 | A Star Is Born | 1937 | `AStarIsBorn1937FullHDMovie` | `AStarIsBorn(1937)FullHDMovie.mp4` | 960x720 | 0.76 GB | Not renewed |
| 9 | Nothing Sacred | 1937 | `NothingSacredVideoQualityUpgrade` | `NothingSacredVideoQualityUpgrade.mp4` | 720x536 | 0.63 GB | Not renewed |

Total 9.23 GB, ~15 h of film (sum of runtimes, ~). Swapping The Terror to its 640x360 mp4 (0.49 GB)
brings it to 6.21 GB.

Known issues to check on the first keyframes:
- Charade's upload has a Spanish description, so it may be dubbed or carry burned-in subtitles.
- Only Charade and The Terror are 720p. The rest are 480p or below, so the LoRA trains at a lower bucket
  resolution and may pick up softness and grain. The LoRA-scale sweep in the experiment covers this.
- Era and cast skew: 1937 to 1964 studio films with overwhelmingly white casts. Goes in the ethics
  statement and the error analysis.

Not used for the LoRA (black and white, all public domain, kept as a backup pool): Night of the Living
Dead, His Girl Friday, Carnival of Souls, Detour, The Stranger, Meet John Doe, My Man Godfrey, The Last
Man on Earth.
