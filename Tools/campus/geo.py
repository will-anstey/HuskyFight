"""WGS84 to campus metres. Must match CampusGeo in Sources/HFCore/Math.swift."""
ORIGIN_LAT, ORIGIN_LON = 42.3390, -71.0885
M_PER_DEG_LAT, M_PER_DEG_LON = 111079.84, 82409.53


def world(lat, lon):
    """Returns (x east, z south) in metres."""
    return (lon - ORIGIN_LON) * M_PER_DEG_LON, -(lat - ORIGIN_LAT) * M_PER_DEG_LAT
