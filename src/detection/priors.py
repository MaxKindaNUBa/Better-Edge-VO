"""Prior probability that an object of a given COCO class is moving.

LaValle, *Virtual Reality* Sec. 6.4: perception starts from a prior P(h) built from experience
("people move, walls don't") and updates it with cues. This table is that prior; the motion
check (motion_check.py) updates it per tracked object with depth evidence. Objects at or above
SUSPECT_THRESHOLD are "suspects" that may be masked.

Every class not listed gets DEFAULT_PRIOR: small but never 0, because a prior of 0 can never be
raised by evidence (Bayes: 0 x anything = 0).
"""
from __future__ import annotations

DEFAULT_PRIOR = 0.01
SUSPECT_THRESHOLD = 0.3

_GROUPS: list[tuple[float, str]] = [
    (0.8, "person"),                                                   # people
    (0.7, "tie, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe"),  # worn, animals
    (0.6, "sports ball, frisbee, kite"),                               # flying toys
    (0.5, "bicycle, car, motorcycle, airplane, bus, train, truck, boat, skateboard"),  # vehicles
    (0.4, "backpack, umbrella, handbag, suitcase"),                    # carried objects
    (0.3, "chair"),                                                    # movable furniture
    (0.1, "bottle, wine glass, cup, remote, cell phone, book, teddy bear"),  # handheld (not suspects)
]
PRIORS: dict[str, float] = {name.strip(): p for p, names in _GROUPS for name in names.split(",")}


def prior_for(class_name: str) -> float:
    """P(moving) before any motion evidence, for a detector class name."""
    return PRIORS.get(class_name.strip().lower(), DEFAULT_PRIOR)


def is_suspect(prior: float) -> bool:
    return prior >= SUSPECT_THRESHOLD
