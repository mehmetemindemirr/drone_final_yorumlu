#!/usr/bin/env python3
"""
MAVROS (ArduPilot / SITL) kalkış - YAVAŞ navigasyon - pad tespiti - iniş (v4).

Akış:
  WAIT_CONNECT -> STREAMS -> SYNC -> GUIDED -> ARM -> TAKEOFF -> CLIMB
  -> NAVIGATE (yavaş, havuç setpoint) -> HOVER (dur, pad'i oku) -> LAND -> DONE

v3'ten farklar:
  * NAVIGATE: hedef tek seferde verilmez; setpoint NAV_SPEED hızıyla adım adım
    ilerletilir (havuç). Drone yavaş ve kontrollü gider, kamera pad'i yakalar.
  * HOVER: hedefe varınca / pad görülünce drone gerçekten durur (hız ~0),
    en az HOVER_SECONDS bekler, sonra LAND. -> eğri iniş biter.
  * Pad tespiti: PAD_TOPIC (geometry_msgs/Point: x=u px, y=v px, z=1 tespit var)
    dinlenir; pad'in yer konumu hesaplanıp CSV'ye kaydedilir.
  * HEDEF_YAW = None -> kalkıştaki yön korunur (yol boyunca dönmez).

Koordinat sistemi (MAVROS ENU): x = Doğu, y = Kuzey, z = Yukarı
Yaw (ENU): 0° = DOĞU, 90° = KUZEY, 180° = BATI, -90° = GÜNEY
"""
import subprocess
import time
import math
import os
import signal
import atexit

import rclpy
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, HistoryPolicy,
                       DurabilityPolicy, qos_profile_sensor_data)
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode, StreamRate
from geometry_msgs.msg import PoseStamped, TwistStamped, Point

# ========================= AYARLAR =========================
FCU_URL = 'udp://127.0.0.1:14550@14555'   # SITL
# FCU_URL = '/dev/ttyS0:115200'            # Gerçek drone

# -- Kalkış --
TARGET_ALT = 10.0
ALT_TOLERANCE = 0.3
CLIMB_TIMEOUT = 30.0

# -- Navigasyon (kalkış noktasına GÖRE, metre) --
HEDEF_X = 5.0
HEDEF_Y = 00.0
HEDEF_YAW = 90.0          # None yaparsan kalkıştaki yönü korur (önerilir)

NAV_SPEED = 0.5           # m/s - setpoint'in ilerleme hızı (kamera için yavaş)
CARROT_MAX_LEAD = 1.0     # m - setpoint drone'dan en fazla bu kadar önde olabilir
WAYPOINT_TOLERANCE = 0.3  # m
NAVIGATE_TIMEOUT = 90.0   # sn (yavaş gittiği için arttırıldı)

# -- Hover (LAND öncesi durma) --
HOVER_SECONDS = 3.0       # en az bu kadar havada dur
HOVER_SPEED_MAX = 0.15    # m/s - bu hızın altına inmeden LAND yok
HOVER_MAX_SECONDS = 15.0  # duramazsa yine de LAND

# -- Pad tespiti --
PAD_TOPIC = '/pad_tespit'       # geometry_msgs/Point: x=u(px), y=v(px), z=1 tespit var
PAD_STOP_ON_DETECT = True       # pad görülünce hedefe gitmeyi bırakıp üstünde dur
PAD_KAYIT_DOSYASI = 'pad_konumlari.csv'
# Kamera iç parametreleri (KALİBRASYONDAN alın! bunlar örnek 640x480 değerler)
CAM_FX, CAM_FY = 600.0, 600.0
CAM_CX, CAM_CY = 320.0, 240.0
# Kamera aşağı bakıyor, görüntünün üstü drone'un önü varsayılıyor.
# Montaj farklıysa pad_yer_konumu() içindeki işaretleri düzeltin.

# -- Veri akışı --
STREAM_RATE_HZ = 10
ALT_DATA_TIMEOUT = 15.0

# -- SYNC --
SYNC_MIN_SECONDS = 15.0
SYNC_STABLE_SECONDS = 8.0
STABLE_GAP = 1.0
SYNC_MAX_SECONDS = 90.0

# -- Havadayken veri kesintisi --
STALE_WARN_SECONDS = 2.0
STALE_LAND_SECONDS = 10.0

# -- İniş --
GROUND_ALT = 0.3
GROUND_WAIT_SECONDS = 5.0
# ===========================================================

mavros_proc = None


def yaw_derece_to_quaternion(yaw_derece):
    yaw_rad = math.radians(yaw_derece)
    return 0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0)


def quaternion_to_yaw_derece(x, y, z, w):
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


def cleanup():
    global mavros_proc
    if mavros_proc and mavros_proc.poll() is None:
        print('\n[CLEANUP] MAVROS kapatılıyor...')
        try:
            os.killpg(os.getpgid(mavros_proc.pid), signal.SIGTERM)
            mavros_proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(mavros_proc.pid), signal.SIGKILL)
            except Exception:
                pass
        print('[CLEANUP] MAVROS kapatıldı.')


def start_mavros():
    global mavros_proc
    print('[BAŞLAT] MAVROS başlatılıyor...')
    cmd = ['ros2', 'launch', 'mavros', 'apm.launch', f'fcu_url:={FCU_URL}']
    mavros_proc = subprocess.Popen(cmd, preexec_fn=os.setsid)
    atexit.register(cleanup)
    for i in range(5, 0, -1):
        print(f'\r[BAŞLAT] {i} saniye bekleniyor...', end='', flush=True)
        time.sleep(1)
    print('\n[BAŞLAT] Servisler bekleniyor...\n')


class NavigasyonTest(Node):
    def __init__(self):
        super().__init__('mavros_nav_test')

        state_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10)

        # ---- Drone durum verileri ----
        self.state = None
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.alt = 0.0
        self.yaw = 0.0
        self.vel = (0.0, 0.0, 0.0)   # ENU hız (m/s)
        self.alt_time = 0.0
        self.alt_ref = 0.0
        self.last_gap_time = 0.0

        # ---- Navigasyon ----
        self.goal_x = 0.0            # nihai hedef
        self.goal_y = 0.0
        self.target_x = 0.0          # anlık setpoint (havuç)
        self.target_y = 0.0
        self.target_z = 0.0
        self.target_yaw = HEDEF_YAW if HEDEF_YAW is not None else 0.0
        self.navigating = False
        self.last_nav_tick = 0.0

        # ---- Pad ----
        self.pad_tahminler = []      # HOVER sırasında toplanan (x, y) tahminleri
        self.pad_goruldu = False
        self.pad_son_tespit = 0.0

        # ---- Faz yönetimi ----
        self.phase = 'WAIT_CONNECT'
        self.finished = False
        self.streams_start = 0.0
        self.sync_start = 0.0
        self.pending = None
        self.pending_tag = None
        self.last_req = 0.0
        self.last_warn = 0.0
        self.climb_start = 0.0
        self.navigate_start = 0.0
        self.hover_start = 0.0
        self.ground_since = 0.0

        # ---- Abonelikler ----
        self.create_subscription(State, '/mavros/state', self.state_cb, state_qos)
        self.create_subscription(PoseStamped, '/mavros/local_position/pose',
                                 self.pose_cb, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, '/mavros/local_position/velocity_local',
                                 self.vel_cb, qos_profile_sensor_data)
        self.create_subscription(Point, PAD_TOPIC, self.pad_cb, 10)

        # ---- Yayıncılar ----
        self.setpoint_pub = self.create_publisher(
            PoseStamped, '/mavros/setpoint_position/local', 10)

        # ---- Servis istemcileri ----
        self.arm_client = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.takeoff_client = self.create_client(CommandTOL, '/mavros/cmd/takeoff')
        self.mode_client = self.create_client(SetMode, '/mavros/set_mode')
        self.stream_client = self.create_client(StreamRate, '/mavros/set_stream_rate')

        for name, cli in (('arming', self.arm_client),
                          ('takeoff', self.takeoff_client),
                          ('set_mode', self.mode_client)):
            while not cli.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f'{name} servisi bekleniyor...')

        # ---- Zamanlayıcılar ----
        self.create_timer(0.2, self.tick)
        self.create_timer(1.0, self.print_status)
        self.create_timer(0.1, self.publish_setpoint)

    # ==================== CALLBACK'LER ====================

    def state_cb(self, msg):
        self.state = msg

    def pose_cb(self, msg):
        now = time.time()
        if self.alt_time > 0.0 and (now - self.alt_time) > STABLE_GAP:
            self.last_gap_time = now
        self.alt_time = now

        self.pos_x = msg.pose.position.x
        self.pos_y = msg.pose.position.y
        self.alt = msg.pose.position.z

        o = msg.pose.orientation
        self.yaw = quaternion_to_yaw_derece(o.x, o.y, o.z, o.w)

    def vel_cb(self, msg):
        v = msg.twist.linear
        self.vel = (v.x, v.y, v.z)

    def pad_cb(self, msg):
        """Tespit kodundan gelen piksel konumu. z >= 0.5 ise pad görüldü."""
        if msg.z < 0.5:
            return
        if self.phase not in ('NAVIGATE', 'HOVER'):
            return
        h = self.rel_alt()
        if h < 0.5:
            return

        px, py = self.pad_yer_konumu(msg.x, msg.y, h)
        self.pad_son_tespit = time.time()

        if not self.pad_goruldu:
            self.pad_goruldu = True
            print(f'[PAD] ★ Pad görüldü! Tahmini konum: x={px:.2f} y={py:.2f}')
            if PAD_STOP_ON_DETECT and self.phase == 'NAVIGATE':
                # Hedefe gitmeyi bırak, bulunduğun yerde dur
                self.target_x = self.pos_x
                self.target_y = self.pos_y
                self.start_hover('pad görüldü')

        # Sadece HOVER'da (drone dururken) toplanan tahminler kayda girer:
        # hareket halindeki kareler bulanık ve gecikmeli olabilir.
        if self.phase == 'HOVER':
            self.pad_tahminler.append((px, py))

    # ==================== PAD HESABI ====================

    def pad_yer_konumu(self, u, v, h):
        """
        Piksel (u, v) + yükseklik h -> pad'in ENU yer konumu (x, y).
        Varsayım: kamera tam aşağı bakıyor, görüntünün üstü = drone'un önü,
        zemin düz. (Eğim/roll-pitch telafisi yok; hover'da ihmal edilebilir.)
        """
        ileri = -(v - CAM_CY) / CAM_FY * h   # görüntüde yukarı = ileri
        sag = (u - CAM_CX) / CAM_FX * h      # görüntüde sağ = sağ
        psi = math.radians(self.yaw)
        # gövde (ileri, sağ) -> ENU (doğu, kuzey)
        dx = ileri * math.cos(psi) + sag * math.sin(psi)
        dy = ileri * math.sin(psi) - sag * math.cos(psi)
        return self.pos_x + dx, self.pos_y + dy

    def pad_kaydet(self):
        if not self.pad_tahminler:
            print('[PAD] Hover sırasında pad tespiti yok, kayıt yapılmadı.')
            return
        n = len(self.pad_tahminler)
        mx = sum(p[0] for p in self.pad_tahminler) / n
        my = sum(p[1] for p in self.pad_tahminler) / n
        yeni = not os.path.exists(PAD_KAYIT_DOSYASI)
        with open(PAD_KAYIT_DOSYASI, 'a') as f:
            if yeni:
                f.write('zaman,x_enu,y_enu,x_kalkisa_gore,y_kalkisa_gore,ornek_sayisi\n')
            f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")},{mx:.3f},{my:.3f},'
                    f'{mx - self.home_x:.3f},{my - self.home_y:.3f},{n}\n')
        print(f'[PAD] ✓ Konum kaydedildi ({n} örnek ortalaması): '
              f'x={mx:.2f} y={my:.2f} -> {PAD_KAYIT_DOSYASI}')

    # ==================== SETPOINT YAYINLAMA ====================

    def publish_setpoint(self):
        if not self.navigating:
            return

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = self.target_x
        msg.pose.position.y = self.target_y
        msg.pose.position.z = self.target_z

        qx, qy, qz, qw = yaw_derece_to_quaternion(self.target_yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw

        self.setpoint_pub.publish(msg)

    # ==================== YARDIMCILAR ====================

    def alt_age(self):
        if self.alt_time <= 0.0:
            return float('inf')
        return time.time() - self.alt_time

    def rel_alt(self):
        return self.alt - self.alt_ref

    def speed(self):
        return math.sqrt(sum(c * c for c in self.vel))

    def can_send(self, interval):
        return self.pending is None and (time.time() - self.last_req) > interval

    def send(self, client, req, tag):
        self.pending = client.call_async(req)
        self.pending_tag = tag
        self.last_req = time.time()

    def set_mode(self, mode):
        req = SetMode.Request()
        req.custom_mode = mode
        self.send(self.mode_client, req, f'mode:{mode}')

    def set_phase(self, new_phase):
        print(f'\n[FAZ] {self.phase} -> {new_phase}')
        self.phase = new_phase

    def start_hover(self, sebep):
        # setpoint yayını DEVAM ediyor (navigating True) -> drone yerinde durur
        self.hover_start = time.time()
        self.pad_tahminler = []
        print(f'[HOVER] Duruluyor ({sebep}). Hedef: x={self.target_x:.2f} y={self.target_y:.2f}')
        self.set_phase('HOVER')

    def start_land(self):
        self.navigating = False
        self.ground_since = 0.0
        self.set_phase('LAND')

    def distance_to_target(self):
        dx = self.target_x - self.pos_x
        dy = self.target_y - self.pos_y
        dz = self.target_z - self.alt
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def distance_to_goal(self):
        return math.hypot(self.goal_x - self.pos_x, self.goal_y - self.pos_y)

    def advance_carrot(self):
        """Setpoint'i nihai hedefe doğru NAV_SPEED hızıyla ilerlet."""
        now = time.time()
        dt = min(now - self.last_nav_tick, 0.5)
        self.last_nav_tick = now

        # Drone setpoint'in çok gerisinde kaldıysa bekle (havuç kaçmasın)
        lead = math.hypot(self.target_x - self.pos_x, self.target_y - self.pos_y)
        if lead > CARROT_MAX_LEAD:
            return

        rx = self.goal_x - self.target_x
        ry = self.goal_y - self.target_y
        kalan = math.hypot(rx, ry)
        if kalan < 1e-3:
            self.target_x, self.target_y = self.goal_x, self.goal_y
            return
        adim = min(NAV_SPEED * dt, kalan)
        self.target_x += rx / kalan * adim
        self.target_y += ry / kalan * adim

    def carrot_at_goal(self):
        return math.hypot(self.goal_x - self.target_x, self.goal_y - self.target_y) < 1e-3

    def handle_result(self, tag, res):
        if res is None:
            print(f'[HATA] {tag}: cevap alınamadı')
            return
        if tag == 'takeoff':
            if res.success:
                print(f'[SONUÇ] Kalkış komutu kabul edildi ({TARGET_ALT} m)')
                self.climb_start = time.time()
                self.set_phase('CLIMB')
            else:
                print('[SONUÇ] Kalkış komutu reddedildi, tekrar denenecek')
        elif tag == 'stream':
            print("[SONUÇ] Veri akışı isteği Pixhawk'a iletildi")
        elif tag == 'arm':
            print('[SONUÇ] Arm komutu kabul edildi' if res.success
                  else '[SONUÇ] Arm reddedildi (pre-arm: GPS/EKF hazır mı?), tekrar denenecek')
        elif tag == 'disarm':
            print('[SONUÇ] Disarm kabul edildi' if res.success
                  else '[SONUÇ] Disarm reddedildi')

    # ==================== DURUM MAKİNESİ ====================
    def tick(self):
        if self.pending is not None:
            if not self.pending.done():
                return
            try:
                res = self.pending.result()
            except Exception as e:
                print(f'[HATA] {self.pending_tag}: {e}')
                res = None
            tag = self.pending_tag
            self.pending = None
            self.handle_result(tag, res)

        if self.state is None or self.finished:
            return

        s = self.state
        age = self.alt_age()

        # ---- Havadayken güvenlik kontrolleri ----
        if self.phase in ('CLIMB', 'NAVIGATE', 'HOVER'):
            if s.mode != 'GUIDED':
                print(f'[UYARI] Mod {s.mode} oldu (GUIDED değil). '
                      'Kontrol pilota bırakıldı, komut gönderilmiyor.')
                self.navigating = False
                self.set_phase('DONE')
                self.finished = True
                return
            if age > STALE_LAND_SECONDS:
                print(f'[UYARI] İrtifa verisi {age:.0f} sn kesildi! LAND moduna geçiliyor')
                self.start_land()
                return
            if age > STALE_WARN_SECONDS:
                if time.time() - self.last_warn > 2.0:
                    print(f'[UYARI] Veri {age:.1f} sn gelmedi, bekleniyor '
                          f'({STALE_LAND_SECONDS:.0f} sn aşılırsa LAND)')
                    self.last_warn = time.time()
                return

        # -------- WAIT_CONNECT --------
        if self.phase == 'WAIT_CONNECT':
            if s.connected:
                self.streams_start = time.time()
                self.set_phase('STREAMS')

        # -------- STREAMS --------
        elif self.phase == 'STREAMS':
            if age < STALE_WARN_SECONDS:
                print(f'[BİLGİ] İrtifa verisi geliyor ({self.alt:.2f} m)')
                self.sync_start = time.time()
                self.last_gap_time = time.time()
                self.set_phase('SYNC')
            elif time.time() - self.streams_start > ALT_DATA_TIMEOUT:
                print('[HATA] İrtifa verisi gelmiyor! ARM EDİLMEDİ, çıkılıyor.')
                print('       Kontrol: ros2 topic hz /mavros/local_position/pose')
                self.finished = True
            elif self.can_send(3.0):
                if self.stream_client.service_is_ready():
                    req = StreamRate.Request()
                    req.stream_id = 0
                    req.message_rate = STREAM_RATE_HZ
                    req.on_off = True
                    print(f'[KOMUT] Veri akışı isteniyor ({STREAM_RATE_HZ} Hz)...')
                    self.send(self.stream_client, req, 'stream')
                else:
                    print('[UYARI] /mavros/set_stream_rate servisi yok, veri kendiliğinden bekleniyor')
                    self.last_req = time.time()

        # -------- SYNC --------
        elif self.phase == 'SYNC':
            now = time.time()
            elapsed = now - self.sync_start
            stable = (age < STABLE_GAP and
                      (now - self.last_gap_time) >= SYNC_STABLE_SECONDS)
            if elapsed >= SYNC_MIN_SECONDS and stable:
                print(f'[BİLGİ] Veri akışı kararlı ({elapsed:.0f} sn), ARM aşamasına geçiliyor')
                self.set_phase('GUIDED')
            elif elapsed > SYNC_MAX_SECONDS:
                print('[HATA] Veri akışı kararlı hale gelmedi! ARM EDİLMEDİ, çıkılıyor.')
                self.finished = True

        # -------- GUIDED --------
        elif self.phase == 'GUIDED':
            if s.mode == 'GUIDED':
                self.set_phase('ARM')
            elif self.can_send(2.0):
                print('[KOMUT] GUIDED moduna geçiliyor...')
                self.set_mode('GUIDED')

        # -------- ARM --------
        elif self.phase == 'ARM':
            if s.armed:
                self.alt_ref = self.alt
                self.home_x, self.home_y = self.pos_x, self.pos_y
                print(f'[BİLGİ] İrtifa sıfır noktası: z_ref={self.alt_ref:.2f}')
                self.set_phase('TAKEOFF')
            elif self.can_send(3.0):
                print('[KOMUT] Arm isteği gönderiliyor...')
                req = CommandBool.Request()
                req.value = True
                self.send(self.arm_client, req, 'arm')

        # -------- TAKEOFF --------
        elif self.phase == 'TAKEOFF':
            if not s.armed:
                print('[UYARI] Dron disarm oldu, arm aşamasına dönülüyor')
                self.set_phase('ARM')
            elif self.can_send(1.0):
                print(f'[KOMUT] Kalkış: {TARGET_ALT} m')
                req = CommandTOL.Request()
                req.altitude = float(TARGET_ALT)
                self.send(self.takeoff_client, req, 'takeoff')

        # -------- CLIMB --------
        elif self.phase == 'CLIMB':
            if self.rel_alt() >= TARGET_ALT - ALT_TOLERANCE:
                # Nihai hedef
                self.goal_x = self.pos_x + HEDEF_X
                self.goal_y = self.pos_y + HEDEF_Y
                # Havuç şu anki konumdan başlar
                self.target_x = self.pos_x
                self.target_y = self.pos_y
                self.target_z = self.alt_ref + TARGET_ALT
                if HEDEF_YAW is None:
                    self.target_yaw = self.yaw   # dönmeden git

                self.navigate_start = time.time()
                self.last_nav_tick = time.time()
                self.navigating = True

                toplam = math.hypot(HEDEF_X, HEDEF_Y)
                print(f'[BİLGİ] Hedef irtifaya ulaşıldı ({self.rel_alt():.2f} m)')
                print(f'[NAV]   Hedef: x={self.goal_x:.2f} y={self.goal_y:.2f} | '
                      f'{toplam:.1f} m, {NAV_SPEED} m/s ile ~{toplam / NAV_SPEED:.0f} sn')
                self.set_phase('NAVIGATE')

            elif time.time() - self.climb_start > CLIMB_TIMEOUT:
                print('[UYARI] İrtifaya çıkma zaman aşımı, iniş başlatılıyor')
                self.start_land()

        # -------- NAVIGATE: yavaş ilerle --------
        elif self.phase == 'NAVIGATE':
            self.advance_carrot()

            if self.carrot_at_goal() and self.distance_to_goal() < WAYPOINT_TOLERANCE:
                print(f'[NAV] ✓ Hedefe ulaşıldı (kalan: {self.distance_to_goal():.2f} m)')
                self.start_hover('hedefe varıldı')

            elif time.time() - self.navigate_start > NAVIGATE_TIMEOUT:
                print(f'[UYARI] Navigasyon zaman aşımı! (kalan: {self.distance_to_goal():.2f} m)')
                self.target_x, self.target_y = self.pos_x, self.pos_y
                self.start_hover('zaman aşımı')

        # -------- HOVER: tam dur, pad'i oku, sonra in --------
        elif self.phase == 'HOVER':
            elapsed = time.time() - self.hover_start
            durdu = self.speed() < HOVER_SPEED_MAX
            if elapsed >= HOVER_SECONDS and durdu:
                print(f'[HOVER] Durdu (hız {self.speed():.2f} m/s, {elapsed:.1f} sn), iniş başlıyor')
                self.pad_kaydet()
                self.start_land()
            elif elapsed > HOVER_MAX_SECONDS:
                print(f'[UYARI] Hover {HOVER_MAX_SECONDS:.0f} sn sürdü ama tam durmadı, yine de iniliyor')
                self.pad_kaydet()
                self.start_land()

        # -------- LAND --------
        elif self.phase == 'LAND':
            if not s.armed:
                print('[SONUÇ] DRON İNDİ VE DISARM OLDU!')
                self.set_phase('DONE')
                self.finished = True
            elif s.mode != 'LAND':
                if self.can_send(2.0):
                    print('[KOMUT] LAND moduna geçiliyor...')
                    self.set_mode('LAND')
            else:
                on_ground = age < STALE_WARN_SECONDS and self.rel_alt() < GROUND_ALT
                if not on_ground:
                    self.ground_since = 0.0
                elif self.ground_since == 0.0:
                    self.ground_since = time.time()
                elif (time.time() - self.ground_since > GROUND_WAIT_SECONDS
                      and self.can_send(3.0)):
                    print('[KOMUT] Yerde ama hâlâ armed, disarm gönderiliyor...')
                    req = CommandBool.Request()
                    req.value = False
                    self.send(self.arm_client, req, 'disarm')

    def emergency_land(self):
        self.navigating = False
        if self.state and self.state.armed:
            print('\n[ACİL] Ctrl+C: LAND moduna geçiliyor...')
            req = SetMode.Request()
            req.custom_mode = 'LAND'
            fut = self.mode_client.call_async(req)
            end = time.time() + 3.0
            while not fut.done() and time.time() < end:
                rclpy.spin_once(self, timeout_sec=0.1)

    def print_status(self):
        if self.state is None:
            print('Bağlantı  : BEKLENİYOR...')
            return
        age = self.alt_age()
        veri = 'güncel' if age < STALE_WARN_SECONDS else f'VERİ YOK ({age:.1f} sn)'
        print('═' * 60)
        print(f'Faz         : {self.phase}')
        print(f'Bağlantı    : {"BAĞLI" if self.state.connected else "KOPUK"}')
        print(f'Mod         : {self.state.mode}')
        print(f'Armed       : {self.state.armed}')
        print(f'Pozisyon    : x={self.pos_x:+.2f}  y={self.pos_y:+.2f}  z={self.rel_alt():.2f} m ({veri})')
        print(f'Hız         : {self.speed():.2f} m/s')
        print(f'Yaw (ENU)   : {self.yaw:+.1f}° (hedef: {self.target_yaw:.1f}°)')
        print(f'Pad         : {"GÖRÜLDÜ" if self.pad_goruldu else "yok"}'
              + (f' ({len(self.pad_tahminler)} örnek)' if self.phase == 'HOVER' else ''))
        if self.phase == 'SYNC':
            now = time.time()
            print(f'Senkron     : {now - self.sync_start:.0f} sn, '
                  f'kesintisiz süre: {now - self.last_gap_time:.0f}/{SYNC_STABLE_SECONDS:.0f} sn')
        if self.navigating:
            print(f'Setpoint    : x={self.target_x:+.2f}  y={self.target_y:+.2f}  '
                  f'z={self.target_z - self.alt_ref:.2f} m')
            print(f'Hedefe kalan: {self.distance_to_goal():.2f} m')
        print('═' * 60)


def main():
    start_mavros()
    rclpy.init()
    node = NavigasyonTest()
    node.home_x = node.home_y = 0.0
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.emergency_land()
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()