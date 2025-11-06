import cv2
import numpy as np
import random
import time
from collections import deque

# =========================
# 0) MEDIAPIPE: El Takibi
# =========================
try:
    import mediapipe as mp
except ImportError:
    raise SystemExit("Mediapipe yüklü değil. Kur:  pip install mediapipe")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# =========================
# 1) Oyun Ayarları
# =========================
POP_RADIUS = 32
BALON_MIN_SPEED, BALON_MAX_SPEED = 1.2, 2.3  # 🐢 daha yavaş çıkış
BALON_SPAWN_INTERVAL_START = 1.1
BALON_SPAWN_INTERVAL_MIN = 0.45
ZORLUK_ARTIS_SURESI = 35  # daha yumuşak hızlanma
MAX_CAN = 3
BALON_R_RANGE = (26, 38)
MISS_PENALTY = 1
PARTICLE_COUNT = 14
PARTICLE_LIFETIME = 0.35
SMOOTHING = 0.75
TRAIL_LEN = 10
FONT = cv2.FONT_HERSHEY_SIMPLEX

# =========================
# 2) Yardımcı Fonksiyonlar
# =========================
def clamp(v, lo, hi): 
    return max(lo, min(hi, v))

def rand_color():
    return (random.randint(100,255), random.randint(100,255), random.randint(100,255))

def draw_text(img, text, org, scale=0.8, color=(255,255,255), thickness=2):
    cv2.putText(img, text, org, FONT, scale, (0,0,0), thickness+2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)

# =========================
# 3) Efekt: Partikül
# =========================
class Particle:
    def __init__(self, x, y, color):
        ang = random.uniform(0, 2*np.pi)
        spd = random.uniform(80, 180)
        self.vx = np.cos(ang) * spd
        self.vy = np.sin(ang) * spd
        self.x, self.y = float(x), float(y)
        self.color = color
        self.birth = time.time()
        self.life = PARTICLE_LIFETIME
        self.size = random.randint(2, 4)
    def alive(self):
        return (time.time() - self.birth) < self.life
    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 300 * dt
    def draw(self, frame):
        age = (time.time() - self.birth) / self.life
        alpha = int(255 * (1 - age))
        c = (int(self.color[0]*0.8), int(self.color[1]*0.8), int(self.color[2]*0.8))
        overlay = frame.copy()
        cv2.circle(overlay, (int(self.x), int(self.y)), self.size, c, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha/255.0, frame, 1 - alpha/255.0, 0, frame)

# =========================
# 4) Balon
# =========================
class Balon:
    def __init__(self, w, h, speed_boost=0.0):
        self.r = random.randint(*BALON_R_RANGE)
        # 🔸 Kenarlardan uzak tutmak için %10-%90 arası spawn
        x_min = int(w * 0.1) + self.r
        x_max = int(w * 0.9) - self.r
        self.x = random.randint(x_min, x_max)
        self.y = h + self.r + random.randint(0, 40)
        base_speed = random.uniform(BALON_MIN_SPEED, BALON_MAX_SPEED) + speed_boost
        self.vy = -base_speed
        self.color = rand_color()
        self.alive = True
    def update(self):
        self.y += self.vy
        if self.y < -self.r - 10:
            self.alive = False
    def draw(self, frame):
        if not self.alive: return
        cv2.circle(frame, (int(self.x), int(self.y)), self.r, self.color, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(self.x-0.3*self.r), int(self.y-0.3*self.r)), int(self.r*0.25), (255,255,255), -1)
    def hit_test(self, px, py, radius=POP_RADIUS):
        if px < 0: return False
        d = np.hypot(self.x - px, self.y - py)
        tol = self.r * 0.65 + radius
        return d < tol

# =========================
# 5) Oyun Durumu
# =========================
class Oyun:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.reset()

    def reset(self):
        self.balonlar = []
        self.partikuller = []
        self.skor = 0
        self.can = MAX_CAN
        self.start_time = time.time()
        self.last_spawn = 0.0
        self.spawn_interval = BALON_SPAWN_INTERVAL_START
        self.game_over = False
        self.show_hand_overlay = True
        self.finger_trail = deque(maxlen=TRAIL_LEN)
        self.prev_px, self.prev_py = -1, -1

    def zorluk_guncelle(self):
        elapsed = time.time() - self.start_time
        t = clamp(elapsed / ZORLUK_ARTIS_SURESI, 0.0, 1.0)
        self.spawn_interval = BALON_SPAWN_INTERVAL_START - t * (BALON_SPAWN_INTERVAL_START - BALON_SPAWN_INTERVAL_MIN)
        speed_boost = t * 1.3
        return speed_boost

    def spawn_balon(self):
        speed_boost = self.zorluk_guncelle()
        self.balonlar.append(Balon(self.w, self.h, speed_boost))

    def update(self, px, py):
        if self.game_over:
            return

        if self.prev_px < 0:
            sx, sy = px, py
        else:
            sx = int(self.prev_px*SMOOTHING + px*(1-SMOOTHING)) if px >= 0 else self.prev_px
            sy = int(self.prev_py*SMOOTHING + py*(1-SMOOTHING)) if py >= 0 else self.prev_py
        self.prev_px, self.prev_py = sx, sy

        if sx >= 0 and sy >= 0:
            self.finger_trail.append((sx, sy))

        now = time.time()
        if now - self.last_spawn >= self.spawn_interval:
            self.spawn_balon()
            self.last_spawn = now

        yeni = []
        for b in self.balonlar:
            b.update()
            if not b.alive:
                if b.y < -b.r:
                    self.can -= MISS_PENALTY
                    if self.can <= 0:
                        self.game_over = True
                continue
            if b.hit_test(sx, sy):
                self.skor += 1
                for _ in range(PARTICLE_COUNT):
                    self.partikuller.append(Particle(b.x, b.y, b.color))
                continue
            yeni.append(b)
        self.balonlar = yeni

        dt = 1/60.0
        self.partikuller = [p for p in self.partikuller if p.alive()]
        for p in self.partikuller:
            p.update(dt)

        if self.can <= 0:
            self.game_over = True

    def draw(self, frame, px, py):
        for b in self.balonlar:
            b.draw(frame)
        for p in self.partikuller:
            p.draw(frame)

        draw_text(frame, f"Skor: {self.skor}", (10, 30), 1.0)
        draw_text(frame, f"Can:  {self.can}", (10, 65), 0.9, (0,255,255))
        elapsed = int(time.time() - self.start_time)
        draw_text(frame, f"Süre: {elapsed}s", (10, 100), 0.8, (180,255,180))

        if px >= 0 and py >= 0:
            for i in range(1, len(self.finger_trail)):
                cv2.line(frame, self.finger_trail[i-1], self.finger_trail[i], (255,255,255), 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), POP_RADIUS, (0,255,0), 2)
            cv2.circle(frame, (px, py), 5, (0,0,255), -1)

        if self.game_over:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, int(self.h*0.35)), (self.w, int(self.h*0.65)), (0,0,0), -1)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
            draw_text(frame, "OYUN BITTI", (int(self.w*0.34), int(self.h*0.46)), 1.4, (0,200,255), 3)
            draw_text(frame, f"Skor: {self.skor}", (int(self.w*0.42), int(self.h*0.56)), 1.0)
            draw_text(frame, "R: yeniden baslat  |  Q: cikis", (int(self.w*0.25), int(self.h*0.72)), 0.8, (255,255,255), 2)

# =========================
# 6) Ana Döngü
# =========================
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Hata: Kamera açılamadı.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w, h = 640, 480
    oyun = Oyun(w, h)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.75
    )

    print("--- Parmağınla Balon Patlat ---")
    print("Q: Çıkış | R: Yeniden başlat | P: El çizimi Aç/Kapa")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        rgb_small = cv2.cvtColor(cv2.resize(frame, (320,240)), cv2.COLOR_BGR2RGB)
        res = hands.process(rgb_small)

        px, py = -1, -1
        if res.multi_hand_landmarks:
            hand_landmarks = res.multi_hand_landmarks[0]
            h_img, w_img = frame.shape[:2]
            tip = hand_landmarks.landmark[8]
            px, py = int(tip.x * w_img), int(tip.y * h_img)

            if oyun.show_hand_overlay:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

        oyun.update(px, py)
        oyun.draw(frame, oyun.prev_px, oyun.prev_py)

        key = cv2.waitKey(16) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            oyun.reset()
        elif key == ord('p'):
            oyun.show_hand_overlay = not oyun.show_hand_overlay

        cv2.imshow("Parmakla Balon Patlat", frame)

    hands.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
