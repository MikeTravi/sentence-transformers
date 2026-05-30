"""Shared utilities for flavor and recommendation services."""

import numpy as np
from firetail_common.models import FlavorProfile


def profile_to_vec(profile: FlavorProfile) -> np.ndarray:
    """Convert flavor profile to numpy vector."""
    return np.array([profile.sweet, profile.sour, profile.salt, profile.bitter, profile.umami, profile.oleo])


def vec_to_profile(vec: np.ndarray) -> FlavorProfile:
    """Convert numpy vector to flavor profile."""
    return FlavorProfile(
        sweet=float(vec[0]),
        sour=float(vec[1]),
        salt=float(vec[2]),
        bitter=float(vec[3]),
        umami=float(vec[4]),
        oleo=float(vec[5]),
    )
