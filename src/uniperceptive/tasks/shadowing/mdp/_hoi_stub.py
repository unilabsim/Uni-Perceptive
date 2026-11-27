"""Placeholder for the HOI motion-reference data (not ported).

Only the perceptive_hoi task uses HOI reference data; the ported files import
the names for shared code paths. Raises on use.
"""

from __future__ import annotations


class _NotPorted:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("HOI motion reference data is not ported to Uni-Perceptive.")


HoiMotionReferenceData = _NotPorted
HoiMotionReferenceState = _NotPorted

__all__ = ["HoiMotionReferenceData", "HoiMotionReferenceState"]
