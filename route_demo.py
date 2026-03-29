import cv2
import numpy as np
import heapq
import math

RISK_MAP_PATH = "risk_haritasi.png"
NORMAL_MAP_PATH = "normal_harita.png"

# Örnek başlangıç noktaları:
# (50, 421), (176, 194), (443, 471)
START_X = 50
START_Y = 421

def load_masks(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Görsel bulunamadı: {image_path}")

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

    return img, green, yellow, red

def build_cost_map(green, yellow, red):
    h, w = green.shape

    road = ((green > 0) | (yellow > 0) | (red > 0)).astype(np.uint8) * 255
    road = cv2.dilate(road, np.ones((5, 5), np.uint8), iterations=2) > 0

    cost = np.full((h, w), np.inf, dtype=np.float32)
    cost[road] = 8.0       # normal geçilebilir yol
    cost[green > 0] = 1.0  # güvenli yol
    cost[yellow > 0] = 2.0 # toplanma alanı
    cost[red > 0] = 15.0   # riskli, mümkünse kaçın

    return cost

def find_yellow_centers(yellow_mask, min_area=500):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(yellow_mask)
    centers = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            cx, cy = centroids[i]
            centers.append((int(cx), int(cy)))
    return centers

def nearest_goal(start, goals):
    sx, sy = start
    return min(goals, key=lambda g: (g[0] - sx) ** 2 + (g[1] - sy) ** 2)

def astar(cost, start, goal):
    h, w = cost.shape
    sx, sy = start
    gx, gy = goal

    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        raise ValueError("Başlangıç veya hedef koordinatı görsel dışında.")
    if not np.isfinite(cost[sy, sx]):
        raise ValueError("Başlangıç noktası geçilebilir bir yol üstünde değil.")
    if not np.isfinite(cost[gy, gx]):
        raise ValueError("Hedef geçilebilir bir bölge üstünde değil.")

    neighbors = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
    pq = [(0.0, (sx, sy))]
    came_from = {}
    g_score = {(sx, sy): 0.0}
    visited = set()

    while pq:
        _, current = heapq.heappop(pq)
        if current in visited:
            continue
        visited.add(current)

        if current == (gx, gy):
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        x, y = current
        for dx, dy in neighbors:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and np.isfinite(cost[ny, nx]):
                step = 1.4142 if dx != 0 and dy != 0 else 1.0
                tentative = g_score[(x, y)] + cost[ny, nx] * step

                if tentative < g_score.get((nx, ny), float("inf")):
                    g_score[(nx, ny)] = tentative
                    came_from[(nx, ny)] = (x, y)
                    heuristic = math.hypot(gx - nx, gy - ny)
                    f_score = tentative + heuristic
                    heapq.heappush(pq, (f_score, (nx, ny)))

    return None

def draw_result(normal_map_path, risk_map_path, start, goal, path, out_path="sonuc_rota.png"):
    normal_img = cv2.imread(normal_map_path)
    risk_img = cv2.imread(risk_map_path)

    if normal_img is None or risk_img is None:
        raise FileNotFoundError("Harita dosyaları bulunamadı.")

    result = cv2.addWeighted(normal_img, 0.45, risk_img, 0.55, 0)

    for x, y in path:
        cv2.circle(result, (x, y), 1, (255, 0, 0), -1)

    cv2.circle(result, start, 7, (255, 255, 255), -1)
    cv2.circle(result, start, 4, (255, 0, 255), -1)

    cv2.circle(result, goal, 9, (0, 0, 0), -1)
    cv2.circle(result, goal, 6, (0, 255, 255), -1)

    cv2.putText(result, "BASLANGIC", (start[0] + 10, start[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(result, "TOPLANMA ALANI", (goal[0] + 10, goal[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(out_path, result)
    return result

def main():
    start = (START_X, START_Y)

    _, green, yellow, red = load_masks(RISK_MAP_PATH)
    cost = build_cost_map(green, yellow, red)
    goals = find_yellow_centers(yellow)

    if not goals:
        raise ValueError("Toplanma alanı bulunamadı.")

    goal = nearest_goal(start, goals)
    path = astar(cost, start, goal)

    if path is None:
        raise ValueError("Rota bulunamadı. Başlangıç noktasını değiştir.")

    draw_result(NORMAL_MAP_PATH, RISK_MAP_PATH, start, goal, path)

    print("Başlangıç:", start)
    print("Hedef:", goal)
    print("Bulunan rota piksel sayısı:", len(path))
    print("Çıktı dosyası: sonuc_rota.png")

if __name__ == "__main__":
    main()
