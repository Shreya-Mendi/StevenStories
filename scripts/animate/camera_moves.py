"""
The camera move vocabulary for the animate stage, and how each move is graded.

Every tier and every video model is asked for one of eleven moves:
    static, dolly_in, dolly_out, dolly_left, dolly_right, jib_up, jib_down,
    pan_left, pan_right, tilt_up, tilt_down

GRADED CLASSES. The camera grader (camera_grader.py) works on 2D optical flow only. It has no depth
or parallax model, so it cannot tell a pan (camera rotates in place) from a lateral dolly (camera
slides sideways), or a tilt from a jib. In a 2D flow field both look like the image content
translating. So the grader scores seven classes, and every move maps to exactly one of them:
    static -> static
    dolly_in -> in,  dolly_out -> out
    dolly_left, pan_left -> left,   dolly_right, pan_right -> right
    jib_up, tilt_up -> up,          jib_down, tilt_down -> down
A model that pans when asked to dolly left still scores as correct. Telling those apart would need
parallax (foreground and background moving at different speeds), which is future work.

SIGN CONVENTIONS (used by ken_burns.py, flow_interp.py and camera_grader.py):
  - Image coordinates: x grows to the right, y grows downward.
  - Optical flow is the displacement of image content from frame t to frame t+1 (OpenCV's
    Farneback convention: prev(y, x) ~ next(y + flow_y, x + flow_x)).
  - Class names describe the CAMERA, not the content. When the camera moves or turns left, the
    content flows right, so "left" means mean flow dx > 0. When the camera rises or tilts up, the
    content flows down, so "up" means mean flow dy > 0.
  - "in" means the content expands away from the frame center (positive divergence), "out" means it
    contracts toward the center.

LTX-2 CAMERA LORAS. LTX-2 19B is the only model in the video bake-off with dedicated camera control:
seven official LoRAs from Lightricks. Repo ids and file names were checked against the Hugging Face
API on 2026-10-15 (siblings list of each repo, base_model Lightricks/LTX-2). There is no pan or
tilt LoRA, so those four moves fall back to the prompt text alone.
"""

from dataclasses import dataclass

MOVES = (
    "static", "dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up", "jib_down",
    "pan_left", "pan_right", "tilt_up", "tilt_down",
)

GRADED_CLASSES = ("static", "in", "out", "left", "right", "up", "down")

GRADED_CLASS = {
    "static": "static",
    "dolly_in": "in",
    "dolly_out": "out",
    "dolly_left": "left",
    "pan_left": "left",
    "dolly_right": "right",
    "pan_right": "right",
    "jib_up": "up",
    "tilt_up": "up",
    "jib_down": "down",
    "tilt_down": "down",
}

# Expected sign of (mean dx, mean dy, divergence) for each graded class, per the conventions above.
EXPECTED_FLOW_SIGN = {
    "static": (0, 0, 0),
    "in": (0, 0, +1),
    "out": (0, 0, -1),
    "left": (+1, 0, 0),
    "right": (-1, 0, 0),
    "up": (0, +1, 0),
    "down": (0, -1, 0),
}

# One sentence per move, written the way a director of photography would say it. Used as the
# camera instruction in every video model's prompt (and next to the LoRA for LTX-2, whose cards say
# to describe the movement in the prompt as well).
CAMERA_PROMPT = {
    "static": "The camera holds perfectly still, a locked-off tripod shot.",
    "dolly_in": "The camera slowly dollies in toward the subject.",
    "dolly_out": "The camera slowly dollies out, pulling back from the subject.",
    "dolly_left": "The camera trucks left, sliding sideways to the left.",
    "dolly_right": "The camera trucks right, sliding sideways to the right.",
    "jib_up": "The camera cranes up, rising smoothly.",
    "jib_down": "The camera cranes down, lowering smoothly.",
    "pan_left": "The camera pans left from a fixed position.",
    "pan_right": "The camera pans right from a fixed position.",
    "tilt_up": "The camera tilts up from a fixed position.",
    "tilt_down": "The camera tilts down from a fixed position.",
}


@dataclass(frozen=True)
class CameraLora:
    repo_id: str
    weight_name: str
    card_url: str


def _ltx2_lora(slug: str) -> CameraLora:
    repo = f"Lightricks/LTX-2-19b-LoRA-Camera-Control-{slug}"
    return CameraLora(
        repo_id=repo,
        weight_name=f"ltx-2-19b-lora-camera-control-{slug.lower()}.safetensors",
        card_url=f"https://huggingface.co/{repo}",
    )


LTX2_CAMERA_LORA: dict[str, CameraLora | None] = {
    "static": _ltx2_lora("Static"),
    "dolly_in": _ltx2_lora("Dolly-In"),
    "dolly_out": _ltx2_lora("Dolly-Out"),
    "dolly_left": _ltx2_lora("Dolly-Left"),
    "dolly_right": _ltx2_lora("Dolly-Right"),
    "jib_up": _ltx2_lora("Jib-Up"),
    "jib_down": _ltx2_lora("Jib-Down"),
    "pan_left": None,
    "pan_right": None,
    "tilt_up": None,
    "tilt_down": None,
}

# Words a shot list might use for a move. Zoom is an optical move, not a camera move, but in 2D flow
# it looks the same as a dolly, so it maps to the dolly.
_ALIASES = {
    "none": "static", "still": "static", "hold": "static", "locked_off": "static", "lock_off": "static",
    "tripod": "static", "fixed": "static",
    "push_in": "dolly_in", "push": "dolly_in", "zoom_in": "dolly_in", "dolly_forward": "dolly_in",
    "pull_out": "dolly_out", "pull_back": "dolly_out", "zoom_out": "dolly_out", "dolly_back": "dolly_out",
    "truck_left": "dolly_left", "track_left": "dolly_left", "crab_left": "dolly_left",
    "truck_right": "dolly_right", "track_right": "dolly_right", "crab_right": "dolly_right",
    "crane_up": "jib_up", "boom_up": "jib_up", "pedestal_up": "jib_up",
    "crane_down": "jib_down", "boom_down": "jib_down", "pedestal_down": "jib_down",
}


def normalize_move(text: str) -> str:
    """Map a shot list's move text ("Dolly In", "push-in", "pan left") to a canonical move.

    Raises ValueError for anything not in the vocabulary, so a typo in the shot list fails loudly
    instead of silently becoming a static shot.
    """
    key = "_".join(str(text).strip().lower().replace("-", " ").replace("/", " ").split())
    if key in GRADED_CLASS:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"unknown camera move {text!r}; expected one of {MOVES} or a known alias")


def graded_class(move: str) -> str:
    return GRADED_CLASS[normalize_move(move)]
