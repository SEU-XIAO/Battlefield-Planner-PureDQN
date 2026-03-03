import numpy as np


class DetectionPhysics:
    @staticmethod
    def compute_discovery_probability(point, enemy: dict) -> float:
        x = float(point[0])
        y = float(point[1])

        if "pos" in enemy and len(enemy["pos"]) >= 2:
            ex = float(enemy["pos"][0])
            ey = float(enemy["pos"][1])
        else:
            ex = float(enemy["x"])
            ey = float(enemy["y"])

        etheta = float(enemy.get("theta", 0.0)) % 360.0
        ealpha = float(enemy.get("alpha", 360.0))
        zones = enemy.get("detection_zones", [])

        if int(x) == int(ex) and int(y) == int(ey):
            return 1.0

        dr = x - ex
        dc = y - ey
        dist = float(np.sqrt(dr * dr + dc * dc))

        if zones:
            radius = float(max(float(zone["r"]) for zone in zones))
        else:
            radius = float(enemy.get("radius", 0.0))

        if radius <= 0.0 or dist > radius:
            return 0.0

        dx = dc
        dy = -dr
        target_angle = (float(np.degrees(np.arctan2(dy, dx))) + 360.0) % 360.0

        diff = abs(target_angle - etheta)
        if diff > 180.0:
            diff = 360.0 - diff
        if diff > (ealpha / 2.0):
            return 0.0

        for zone in zones:
            if dist <= float(zone["r"]):
                return float(zone["p"])

        return max(0.0, min(1.0, 1.0 - dist / radius))
