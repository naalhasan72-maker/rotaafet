
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import heapq
import math
import threading

app = Flask(__name__)

NORMAL_MAP_PATH = "static/normal_harita.png"
RISK_MAP_PATH = "static/risk_haritasi.png"

# 1 pikseli yaklaşık 1 metre kabul eden basit demo varsayımı
PIXEL_TO_METER = 1.0

MODE_CONFIG = {
    "yaya": {
        "speed_mps": 1.4,
        "green_cost": 1.0,
        "yellow_cost": 2.0,
        "red_cost": 9999.0,
        "can_use_red": False,
        "label": "Yaya Ekibi"
    },
    "ambulans": {
        "speed_mps": 8.0,
        "green_cost": 1.0,
        "yellow_cost": 2.0,
        "red_cost": 9999.0,
        "can_use_red": False,
        "label": "Ambulans"
    },
    "itfaiye": {
        "speed_mps": 6.0,
        "green_cost": 1.2,
        "yellow_cost": 2.0,
        "red_cost": 9999.0,
        "can_use_red": False,
        "label": "İtfaiye"
    },
    "zirhli": {
        "speed_mps": 5.0,
        "green_cost": 1.3,
        "yellow_cost": 2.0,
        "red_cost": 6.0,
        "can_use_red": True,
        "label": "Zırhlı Araç"
    }
}

CLOSED_ROADS = set()


def load_masks():
    img = cv2.imread(RISK_MAP_PATH)
    if img is None:
        raise FileNotFoundError("risk_haritasi.png bulunamadı.")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    green = cv2.inRange(hsv, (35, 40, 40), (90, 255, 255))
    yellow = cv2.inRange(hsv, (15, 60, 60), (40, 255, 255))
    red1 = cv2.inRange(hsv, (0, 60, 60), (10, 255, 255))
    red2 = cv2.inRange(hsv, (170, 60, 60), (179, 255, 255))
    red = cv2.bitwise_or(red1, red2)

    kernel = np.ones((3, 3), np.uint8)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, kernel)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, kernel)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)

    return green, yellow, red


GREEN_MASK, YELLOW_MASK, RED_MASK = load_masks()

_DILATE_KERNEL_5 = np.ones((5, 5), np.uint8)
_ASTAR_INF = np.float32(1e30)

# Taban maliyet: morfoloji ve mod bazlı hücre maliyetleri başlangıçta bir kez
_BASE_COST_BY_MODE = {}
_YELLOW_CENTER_POINTS = ()

# A* tamponları (iş parçacığı başına; dict yerine ndarray ile genişletme maliyeti düşer)
_tls = threading.local()
_NEIGHD8 = np.array(
    [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)],
    dtype=np.int32,
)


def _precompute_road_and_base_costs():
    """Maske + dilate + mod başına cost bir kez; istek başına yalnızca kopya + kapanışlar."""
    global _BASE_COST_BY_MODE, _YELLOW_CENTER_POINTS
    h, w = GREEN_MASK.shape
    road_u8 = ((GREEN_MASK > 0) | (YELLOW_MASK > 0) | (RED_MASK > 0)).astype(np.uint8) * 255
    road_walk = cv2.dilate(road_u8, _DILATE_KERNEL_5, iterations=2) > 0

    _BASE_COST_BY_MODE = {}
    for mode, cfg in MODE_CONFIG.items():
        c = np.full((h, w), np.inf, dtype=np.float32)
        c[road_walk] = 10.0
        c[GREEN_MASK > 0] = np.float32(cfg["green_cost"])
        c[YELLOW_MASK > 0] = np.float32(cfg["yellow_cost"])
        if cfg["can_use_red"]:
            c[RED_MASK > 0] = np.float32(cfg["red_cost"])
        else:
            c[RED_MASK > 0] = np.inf
        _BASE_COST_BY_MODE[mode] = c

    _YELLOW_CENTER_POINTS = _compute_yellow_centers_once()


def _compute_yellow_centers_once(min_area=500):
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(YELLOW_MASK)
    centers = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            cx, cy = centroids[i]
            centers.append((int(cx), int(cy)))
    return tuple(centers)


_precompute_road_and_base_costs()


def build_cost_map_cached(mode="yaya"):
    base = _BASE_COST_BY_MODE[mode]
    if not CLOSED_ROADS:
        return base
    cost = np.copy(base, order="C")
    h, w = cost.shape
    for x, y in CLOSED_ROADS:
        if 0 <= y < h and 0 <= x < w:
            cv2.circle(cost, (x, y), 16, np.inf, -1)
    return cost


def nearest_goals(start, goals, limit=3):
    sx, sy = start
    ranked = sorted(goals, key=lambda g: (g[0] - sx) ** 2 + (g[1] - sy) ** 2)
    return ranked[:limit]


def nearest_walkable(point, cost, radius=25):
    x0, y0 = point
    h, w = cost.shape
    if 0 <= x0 < w and 0 <= y0 < h and np.isfinite(cost[y0, x0]):
        return (x0, y0)

    best = None
    best_d = float("inf")
    for r in range(1, radius + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                x = x0 + dx
                y = y0 + dy
                if 0 <= x < w and 0 <= y < h and np.isfinite(cost[y, x]):
                    d = dx * dx + dy * dy
                    if d < best_d:
                        best_d = d
                        best = (x, y)
        if best is not None:
            return best
    return None


def _astar_buffers(h, w):
    b = getattr(_tls, "astar", None)
    if (
        b is None
        or b["h"] != h
        or b["w"] != w
    ):
        b = {
            "h": h,
            "w": w,
            "g": np.full((h, w), _ASTAR_INF, dtype=np.float32),
            "vis": np.zeros((h, w), dtype=np.bool_),
            "px": np.full((h, w), -1, dtype=np.int32),
            "py": np.full((h, w), -1, dtype=np.int32),
        }
        _tls.astar = b
    return b["g"], b["vis"], b["px"], b["py"]


def astar(cost, start, goal):
    h, w = cost.shape
    sx, sy = start
    gx, gy = goal

    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        return None, None

    c0 = cost[sy, sx]
    cg = cost[gy, gx]
    if (not np.isfinite(c0)) or (not np.isfinite(cg)):
        return None, None

    g_score, visited, px_par, py_par = _astar_buffers(h, w)
    g_score.fill(_ASTAR_INF)
    visited.fill(False)
    px_par.fill(-1)
    py_par.fill(-1)

    g_score[sy, sx] = np.float32(0.0)
    pq = [(math.hypot(gx - sx, gy - sy), sx, sy)]

    sqrt2 = np.float32(1.4142)

    while pq:
        _, x, y = heapq.heappop(pq)
        if visited[y, x]:
            continue
        visited[y, x] = True

        if x == gx and y == gy:
            path_rev = []
            cx, cy = x, y
            while True:
                path_rev.append((cx, cy))
                if cx == sx and cy == sy:
                    break
                pp_x = px_par[cy, cx]
                pp_y = py_par[cy, cx]
                cx, cy = int(pp_x), int(pp_y)
            path_rev.reverse()
            return path_rev, float(g_score[gy, gx])

        g_here = g_score[y, x]
        for i in range(8):
            dx = int(_NEIGHD8[i, 0])
            dy = int(_NEIGHD8[i, 1])
            nx = x + dx
            ny = y + dy
            if 0 <= nx < w and 0 <= ny < h:
                if visited[ny, nx]:
                    continue
                cn = cost[ny, nx]
                if not np.isfinite(cn):
                    continue
                step = sqrt2 if (dx != 0 and dy != 0) else np.float32(1.0)
                tentative = g_here + cn * step
                if tentative < g_score[ny, nx]:
                    g_score[ny, nx] = tentative
                    px_par[ny, nx] = x
                    py_par[ny, nx] = y
                    heapq.heappush(
                        pq,
                        (float(tentative + math.hypot(gx - nx, gy - ny)), nx, ny),
                    )

    return None, None


def path_distance_pixels(path):
    if not path or len(path) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(path)):
        x1, y1 = path[i - 1]
        x2, y2 = path[i]
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def classify_score(score):
    if score >= 80:
        return "Çok Güvenli"
    if score >= 60:
        return "Güvenli"
    if score >= 40:
        return "Orta Risk"
    if score >= 20:
        return "Riskli"
    return "Yüksek Risk"


def path_metrics(path):
    """Güvenlik skoru, kırmızı koridor yüzdesi ve etiket — tek geçişte."""
    if not path:
        return 0, 0.0, classify_score(0)
    green_count = yellow_count = red_count = 0
    for x, y in path:
        if GREEN_MASK[y, x] > 0:
            green_count += 1
        elif YELLOW_MASK[y, x] > 0:
            yellow_count += 1
        elif RED_MASK[y, x] > 0:
            red_count += 1
    total = len(path)
    green_ratio = green_count / total
    yellow_ratio = yellow_count / total
    red_ratio = red_count / total
    score = (green_ratio * 100) + (yellow_ratio * 70) - (red_ratio * 120)
    score_i = max(0, min(100, int(round(score))))
    risk_pct = round(100.0 * red_count / total, 1)
    return score_i, risk_pct, classify_score(score_i)


def estimate_time_minutes(distance_pixels, mode):
    meters = distance_pixels * PIXEL_TO_METER
    speed = MODE_CONFIG[mode]["speed_mps"]
    seconds = meters / speed
    return round(seconds / 60.0, 1)


def make_route_payload(start, mode, blocked=None):
    cost = build_cost_map_cached(mode)
    start2 = nearest_walkable(start, cost)
    if start2 is None:
        return None, "Başlangıç noktası geçerli bir yol üstünde değil."

    goals = [nearest_walkable(g, cost) for g in _YELLOW_CENTER_POINTS]
    goals = [g for g in goals if g is not None]
    if not goals:
        return None, "Toplanma alanı bulunamadı."

    candidates = nearest_goals(start2, goals, limit=4)
    solutions = []

    for goal in candidates:
        path, path_cost = astar(cost, start2, goal)
        if path:
            distance_px = path_distance_pixels(path)
            score, risk_pct, safety_text = path_metrics(path)
            solutions.append({
                "goal": goal,
                "path": path,
                "path_cost": round(float(path_cost), 2),
                "distance_px": round(distance_px, 1),
                "eta_min": estimate_time_minutes(distance_px, mode),
                "safety_score": score,
                "safety_text": safety_text,
                "risk_corridor_pct": risk_pct,
            })

    if not solutions:
        return None, "Uygun rota bulunamadı. Yol kapanmış olabilir ya da seçilen mod bu bölgeden geçemiyor olabilir."

    solutions.sort(key=lambda s: (-s["safety_score"], s["path_cost"], s["distance_px"]))
    best = solutions[0]

    alternatives = []
    for s in solutions[1:3]:
        alternatives.append({
            "goal": {"x": s["goal"][0], "y": s["goal"][1]},
            "distance_px": s["distance_px"],
            "eta_min": s["eta_min"],
            "safety_score": s["safety_score"],
            "safety_text": s["safety_text"],
            "path_cost": s["path_cost"],
            "risk_corridor_pct": s["risk_corridor_pct"],
            "path": [{"x": p[0], "y": p[1]} for p in s["path"]]
        })

    cfg = MODE_CONFIG[mode]
    payload = {
        "mode": mode,
        "mode_label": cfg["label"],
        "can_use_red": cfg["can_use_red"],
        "start": {"x": start2[0], "y": start2[1]},
        "best_goal": {"x": best["goal"][0], "y": best["goal"][1]},
        "best_path": [{"x": p[0], "y": p[1]} for p in best["path"]],
        "distance_px": best["distance_px"],
        "eta_min": best["eta_min"],
        "safety_score": best["safety_score"],
        "safety_text": best["safety_text"],
        "path_cost": best["path_cost"],
        "risk_corridor_pct": best["risk_corridor_pct"],
        "alternatives": alternatives,
        "closed_road_count": len(CLOSED_ROADS),
        "blocked_points": [{"x": x, "y": y} for x, y in CLOSED_ROADS]
    }
    return payload, None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/route", methods=["POST"])
def route():
    data = request.get_json()
    start_x = int(data["x"])
    start_y = int(data["y"])
    mode = data.get("mode", "yaya")

    if mode not in MODE_CONFIG:
        return jsonify({"error": "Geçersiz mod."}), 400

    payload, error = make_route_payload((start_x, start_y), mode)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(payload)


@app.route("/close-road", methods=["POST"])
def close_road():
    data = request.get_json()
    x = int(data["x"])
    y = int(data["y"])
    CLOSED_ROADS.add((x, y))
    return jsonify({"ok": True, "closed_road_count": len(CLOSED_ROADS)})


@app.route("/clear-closures", methods=["POST"])
def clear_closures():
    CLOSED_ROADS.clear()
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True)
