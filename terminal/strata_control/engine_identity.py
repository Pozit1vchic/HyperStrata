"""Names of the compatible native protocol, independent of host path syntax."""
def is_poly_native(exe):
    base = str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return base.removesuffix(".exe") in ("strata-poly", "strata-glm", "hyperstrata")
