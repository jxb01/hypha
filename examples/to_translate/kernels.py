import numpy as np

def integrate(pos, vel, dt):
    """Semi-implicit Euler for a 3D particle array, shape (n, 3)."""
    return pos + vel * dt


def spring_force(pos, anchor, k):
    """Pull each particle toward its anchor. Returns the force."""
    return (anchor - pos) * k