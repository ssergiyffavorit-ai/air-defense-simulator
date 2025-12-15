# app.py - Streamlit версія для онлайн симулятора протиповітряної оборони з DQN агентами

import streamlit as st
import numpy as np
import math
import random
import time
import threading
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import json

#try imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False
    st.warning("PyTorch недоступний, використовується спрощений режим без AI агентів")

try:
    from geopy.distance import geodesic
except Exception:
    geodesic = None

# ---------------- CONFIG ----------------
SIM_STEP_S = 1.0
NUM_MISSILES = 8  # зменшено для швидшого розгортання
CITY_CENTER_LAT = 50.40
CITY_CENTER_LON = 30.52
CITY_RADIUS_KM = 15.0

# DQN / rollout hyperparams (tune for speed vs quality)
ROLLOUT_EPISODES = 10  # зменшено для швидшого розгортання
ROLLOUT_HORIZON = 2
TOPK_TARGETS = 3
DQN_LR = 1e-3
DQN_GAMMA = 0.95
DQN_BATCH = 16
DQN_TARGET_SYNC = 100
EPS_START = 1.0
EPS_FINAL = 0.05
EPS_DECAY_FRAMES = 10000

# RNG
RNG_SEED = 1
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)
if _HAS_TORCH:
    torch.manual_seed(RNG_SEED)

# ---------------- Data classes ----------------
@dataclass
class Asset:
    id: str
    lon: float
    lat: float
    value: float

@dataclass
class Weapon:
    id: str
    lon: float
    lat: float
    range_km: float
    ammo: int
    p_hit_base: float
    cost_per_shot: float
    mobility: bool = False
    move_speed_m_s: float = 0.0

    def as_dict(self):
        return {"id": self.id, "lon": self.lon, "lat": self.lat, "range_km": self.range_km, "ammo": self.ammo}

@dataclass
class Missile:
    id: str
    coords: List[Tuple[float, float, float]]  # (lon, lat, alt)
    target_asset_id: str
    revealed_index: int = 0
    revealed_path: List[Tuple[float, float]] = field(default_factory=list)
    destroyed: bool = False

    def has_next(self) -> bool:
        return (not self.destroyed) and (self.revealed_index < len(self.coords))

    def reveal_next(self) -> Optional[Tuple[float, float, float]]:
        if not self.has_next():
            return None
        pt = self.coords[self.revealed_index]
        self.revealed_index += 1
        # store path as (lat, lon) for Leaflet
        self.revealed_path.append((pt[1], pt[0]))
        return pt

    def current_point(self) -> Optional[Tuple[float, float, float]]:
        if self.revealed_index == 0:
            return None
        idx = min(self.revealed_index, len(self.coords)) - 1
        return self.coords[idx]

    def previous_point(self) -> Optional[Tuple[float, float, float]]:
        if self.revealed_index <= 1:
            return None
        return self.coords[self.revealed_index - 2]

# ---------------- Physics / PK model ----------------
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1 = math.radians(lat1); phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1); dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2.0)**2
    return 2 * R * math.asin(math.sqrt(a))

def estimate_speed_m_s(prev, cur, step_s=SIM_STEP_S):
    if prev is None or cur is None:
        return 0.0
    lat1, lon1 = prev[1], prev[0]
    lat2, lon2 = cur[1], cur[0]
    d = haversine_m(lat1, lon1, lat2, lon2)
    return d / step_s

def compute_pk(weapon: Weapon, missile: Missile, step_s=SIM_STEP_S):
    cur = missile.current_point()
    if cur is None:
        return 0.0
    # distance (weapon lat/lon vs missile lat/lon)
    d = haversine_m(weapon.lat, weapon.lon, cur[1], cur[0])
    if d > weapon.range_km * 1000.0:
        return 0.0
    decay_scale = max(1.0, 0.5 * weapon.range_km * 1000.0)
    p_dist = math.exp(-d / decay_scale)
    preferred_alt = 1000.0
    alt_diff = abs(cur[2] - preferred_alt)
    alt_factor = math.exp(- (alt_diff**2) / (2 * (1500.0**2)))
    spd = estimate_speed_m_s(missile.previous_point(), missile.current_point(), step_s)
    maneuver_factor = 1.0 / (1.0 + 0.002 * spd)
    pk = weapon.p_hit_base * p_dist * alt_factor * maneuver_factor
    return max(0.0, min(0.9999, pk))

def estimate_evs(weapon: Weapon, missile: Missile, assets: List[Asset]):
    pk = compute_pk(weapon, missile)
    if pk <= 0.0:
        return -1e9
    asset = next((a for a in assets if a.id == missile.target_asset_id), None)
    if asset is None:
        return -1e9
    cur = missile.current_point()
    d_asset = haversine_m(cur[1], cur[0], asset.lat, asset.lon)
    sigma = 300.0
    p_hit_asset = math.exp(- (d_asset**2) / (2 * sigma**2))
    evs = asset.value * p_hit_asset * pk - weapon.cost_per_shot
    return evs

# ---------------- DQN network & replay ----------------
if _HAS_TORCH:
    class QNetwork(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, hidden: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, output_dim)
            )
        def forward(self, x):
            return self.net(x)

    class ReplayBuffer:
        def __init__(self, capacity: int = 10000):
            self.buf = []
            self.pos = 0
            self.capacity = capacity

        def push(self, s, a, r, s2, done):
            if len(self.buf) < self.capacity:
                self.buf.append((s, a, r, s2, done))
            else:
                self.buf[self.pos] = (s, a, r, s2, done)
                self.pos = (self.pos + 1) % self.capacity

        def sample(self, batch_size: int):
            idx = random.sample(range(len(self.buf)), batch_size)
            s, a, r, s2, done = zip(*(self.buf[i] for i in idx))
            return np.array(s, dtype=np.float32), np.array(a, dtype=np.int64), np.array(r, dtype=np.float32), np.array(s2, dtype=np.float32), np.array(done, dtype=np.float32)

        def __len__(self):
            return len(self.buf)

# ---------------- Per-weapon DQN agent ----------------
class DQNWeaponAgent:
    def __init__(self, weapon_idx: int, sim, obs_dim: int = 6, topk: int = TOPK_TARGETS,
                 lr: float = DQN_LR, gamma: float = DQN_GAMMA, batch_size: int = DQN_BATCH,
                 device: str = 'cpu'):
        self.weapon_idx = weapon_idx
        self.sim = sim
        self.topk = topk
        self.obs_dim = obs_dim
        self.device = torch.device(device) if _HAS_TORCH else None
        self.batch_size = batch_size
        self.gamma = gamma

        input_dim = (self.topk + 1) * self.obs_dim
        output_dim = self.topk + 1

        if _HAS_TORCH:
            self.q = QNetwork(input_dim, output_dim).to(self.device)
            self.q_target = QNetwork(input_dim, output_dim).to(self.device)
            self.q_target.load_state_dict(self.q.state_dict())
            self.opt = optim.Adam(self.q.parameters(), lr=lr)
            self.replay = ReplayBuffer()
        else:
            self.w = np.zeros(input_dim)
            self.replay = None

        self.epsilon_start = EPS_START
        self.epsilon_final = EPS_FINAL
        self.epsilon_decay = EPS_DECAY_FRAMES
        self.frame = 0
        self.updates = 0

    def _featurize(self, weapon_idx: Optional[int], missile_idx: Optional[int]):
        # features: bias, dist_norm, asset_risk, ammo_norm, range_norm, pk_est
        if weapon_idx is None or missile_idx is None:
            return np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        w = self.sim.weapons[weapon_idx]
        m = self.sim.missiles[missile_idx]
        cur = m.current_point()
        if cur is None:
            return np.zeros(6, dtype=np.float32)
        # distance norm
        lat1, lon1 = math.radians(w.lat), math.radians(w.lon)
        lat2, lon2 = math.radians(cur[1]), math.radians(cur[0])
        a = math.sin((lat2 - lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2 - lon1)/2)**2
        R = 6371000.0
        d_m = 2 * R * math.asin(math.sqrt(a))
        dist_norm = float(min(1.0, d_m / max(1.0, w.range_km * 1000.0)))
        # asset risk
        asset = next((a for a in self.sim.assets if a.id == m.target_asset_id), None)
        if asset:
            lat_a, lon_a = math.radians(asset.lat), math.radians(asset.lon)
            a2 = math.sin((lat2 - lat_a)/2)**2 + math.cos(lat_a)*math.cos(lat2)*math.sin((lon2 - lon_a)/2)**2
            d_asset = 2 * R * math.asin(math.sqrt(a2))
            sigma = 300.0
            asset_risk = float(math.exp(- (d_asset ** 2) / (2 * sigma ** 2)))
        else:
            asset_risk = 0.0
        ammo_norm = float(min(1.0, w.ammo / 50.0))
        range_norm = float(min(1.0, (w.range_km * 1000.0) / 50000.0))
        decay = max(1.0, 0.5 * w.range_km * 1000.0)
        p_dist = math.exp(-d_m / decay)
        pk = float(max(0.0, min(0.9999, w.p_hit_base * p_dist)))
        return np.array([1.0, dist_norm, asset_risk, ammo_norm, range_norm, pk], dtype=np.float32)

    def candidate_targets(self):
        w = self.sim.weapons[self.weapon_idx]
        heur = []
        for mi, m in enumerate(self.sim.missiles):
            if m.destroyed: continue
            cur = m.current_point()
            if cur is None: continue
            evs = estimate_evs(w, m, self.sim.assets)
            if evs < -1e8: continue
            heur.append((evs, mi))
        heur.sort(reverse=True, key=lambda x: x[0])
        return [mi for _, mi in heur[:self.topk]]

    def build_obs_for_candidates(self, cand_list: List[int]):
        obs = []
        obs.append(self._featurize(None, None))  # NO_OP features
        for mi in cand_list:
            obs.append(self._featurize(self.weapon_idx, mi))
        # pad to fixed length topk+1 if fewer candidates
        while len(obs) < (self.topk + 1):
            obs.append(self._featurize(None, None))
        return np.stack(obs)

    def epsilon(self):
        return self.epsilon_final + (self.epsilon_start - self.epsilon_final) * math.exp(-1.0 * self.frame / self.epsilon_decay)

    def act(self, explore: bool = True):
        cand = self.candidate_targets()
        obs_stack = self.build_obs_for_candidates(cand)
        state_vec = obs_stack.flatten()

        if not _HAS_TORCH:
            if not cand or random.random() < 0.1:
                return (None, None, cand)
            return (self.weapon_idx, cand[0], cand)

        eps = self.epsilon() if explore else 0.0
        self.frame += 1

        if random.random() < eps or not cand:
            if not cand:
                return (None, None, cand)
            a = random.randint(0, len(cand))
            if a == 0:
                return (None, None, cand)
            return (self.weapon_idx, cand[a - 1], cand)

        s = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            qvals = self.q(s).cpu().numpy().squeeze()
        best_a = int(np.argmax(qvals))
        if best_a == 0 or not cand:
            return (None, None, cand)
        if best_a - 1 < len(cand):
            return (self.weapon_idx, cand[best_a - 1], cand)
        return (None, None, cand)
    
    def store(self, state_vec, action_idx, reward, next_state_vec, done):
        if not _HAS_TORCH:
            return
        self.replay.push(state_vec, action_idx, reward, next_state_vec, done)

    def update(self):
        if not _HAS_TORCH:
            return
        if len(self.replay) < self.batch_size:
            return
        s, a, r, s2, done = self.replay.sample(self.batch_size)
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.int64, device=self.device).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32, device=self.device).unsqueeze(1)
        s2 = torch.tensor(s2, dtype=torch.float32, device=self.device)
        done = torch.tensor(done, dtype=torch.float32, device=self.device).unsqueeze(1)

        qvals = self.q(s).gather(1, a)
        with torch.no_grad():
            qnext = self.q_target(s2).max(1)[0].unsqueeze(1)
            target = r + (1.0 - done) * self.gamma * qnext
        loss = nn.functional.mse_loss(qvals, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.updates += 1
        if self.updates % DQN_TARGET_SYNC == 0:
            self.q_target.load_state_dict(self.q.state_dict())

# ---------------- Simplified OnlineDQNSim for Streamlit ----------------
class StreamlitSimulator:
    def __init__(self, missiles: List[Missile], assets: List[Asset], weapons: List[Weapon]):
        self.missiles = missiles
        self.assets = assets
        self.weapons = weapons
        self.time_s = 0.0
        self.running = False
        self.events: List[Tuple[float, str]] = []
        self.last_state = {}
        # create agents
        self.agents: List[DQNWeaponAgent] = []
        for i in range(len(weapons)):
            self.agents.append(DQNWeaponAgent(i, self, obs_dim=6, topk=TOPK_TARGETS, device='cpu'))

    def step(self):
        """Один крок симуляції"""
        if not self.running:
            return
            
        any_active = False
        
        # 1) reveal one point per missile
        for m in self.missiles:
            if m.has_next():
                pt = m.reveal_next()
                any_active = True
                if pt:
                    self.events.append((self.time_s, f"📍 {m.id}: ({pt[0]:.4f},{pt[1]:.4f}) -> {m.target_asset_id}"))
        
        if not any_active:
            self.running = False
            self.events.append((self.time_s, "🛑 Симуляція завершена"))
            return

        # 2) прийняття рішень агентами
        for wi, ag in enumerate(self.agents):
            w = self.weapons[wi]
            act = ag.act(explore=False)
            
            if act is None or act[0] is None or act[1] is None:
                self.events.append((self.time_s, f"🎯 {w.id}: чекаємо"))
                continue
                
            weapon_idx, missile_idx, cand = act
            if missile_idx >= len(self.missiles):
                continue
                
            m = self.missiles[missile_idx]
            if w.ammo <= 0:
                self.events.append((self.time_s, f"❌ {w.id}: немає боєприпасів"))
                continue
                
            evs = estimate_evs(w, m, self.assets)
            pk = compute_pk(w, m)
            w.ammo -= 1
            hit = random.random() < pk
            
            if hit:
                m.destroyed = True
                m.revealed_index = len(m.coords)
                reward = next((a.value for a in self.assets if a.id == m.target_asset_id), 0.0) - w.cost_per_shot
                self.events.append((self.time_s, f"💥 {w.id} ЗАХОПИВ {m.id} (p={pk:.2f})"))
            else:
                self.events.append((self.time_s, f"❌ {w.id} промахнувся по {m.id} (p={pk:.2f})"))
                reward = -0.1 * w.cost_per_shot
            
            # store transition
            cand_now = ag.build_obs_for_candidates(cand)
            s = cand_now.flatten()
            cand_next = ag.build_obs_for_candidates(ag.candidate_targets())
            s2 = cand_next.flatten()
            done = not any(mm.has_next() for mm in self.missiles)
            
            try:
                a_idx = cand.index(missile_idx) + 1
            except ValueError:
                a_idx = 0
                
            ag.store(s, a_idx, reward, s2, float(done))
            ag.update()

        # 3) advance time
        self.time_s += SIM_STEP_S

    def start(self):
        self.running = True
        self.events.append((0.0, "🚀 Симуляція розпочалась"))

    def stop(self):
        self.running = False

    def get_state(self):
        missiles_state = []
        for m in self.missiles:
            cur = m.current_point()
            missiles_state.append({
                "id": m.id,
                "target_asset_id": m.target_asset_id,
                "destroyed": m.destroyed,
                "current": {"lon": cur[0], "lat": cur[1], "alt": cur[2]} if cur else None,
                "path": list(m.revealed_path),
                "remaining": max(0, len(m.coords) - m.revealed_index)
            })
        
        return {
            "time_s": self.time_s,
            "missiles": missiles_state,
            "weapons": [w.as_dict() for w in self.weapons],
            "assets": [{"id": a.id, "lon": a.lon, "lat": a.lat, "value": a.value} for a in self.assets],
            "events": list(self.events[-20:]),  # останні 20 подій
            "running": self.running
        }

# ---------------- Scenario builders ----------------
def realistic_weapons_mobile_primary() -> List[Weapon]:
    weapons: List[Weapon] = []
    # підтримка ППО
    weapons.append(Weapon("S-300", lon=30.40, lat=50.35, range_km=40.0, ammo=3, p_hit_base=0.75, cost_per_shot=1.5e6))
    weapons.append(Weapon("Patriot", lon=30.72, lat=50.44, range_km=20.0, ammo=2, p_hit_base=0.90, cost_per_shot=4.0e6))
    
    # мобільні кулеметні групи
    for i in range(4):
        lon = 30.45 + (i * 0.01)
        lat = 50.36 + (i * 0.01)
        weapons.append(Weapon(f"MG-{i+1}", lon=lon, lat=lat, range_km=1.5, ammo=50, p_hit_base=0.28, cost_per_shot=50.0))
    return weapons

def random_outside(center_lat: float, center_lon: float, min_km: float) -> Tuple[float, float]:
    angle = random.uniform(0, 2*math.pi)
    r = min_km + random.random() * 8.0
    dlat = (r / 111.0) * math.cos(angle)
    dlon = (r / (111.0 * math.cos(math.radians(center_lat)))) * math.sin(angle)
    return center_lon + dlon, center_lat + dlat

def generate_curved_path_to_target(start_lon: float, start_lat: float, target_lon: float, target_lat: float, points: int = 40):
    coords = []
    for i in range(points):
        frac = i / max(1, points - 1)
        lon = start_lon + (target_lon - start_lon) * frac + math.sin(frac*2*math.pi) * 0.01
        lat = start_lat + (target_lat - start_lat) * frac + math.cos(frac*2*math.pi) * 0.01
        alt = 30.0 * math.sin(frac * 4 * math.pi)
        if i == points - 1:
            coords.append((target_lon, target_lat, 0.0))
        else:
            coords.append((lon, lat, alt))
    return coords

def build_scenario(num_missiles: int = NUM_MISSILES):
    assets = [
        Asset("HQ", 30.520, 50.390, 100.0),
        Asset("Завод", 30.580, 50.410, 60.0),
        Asset("Склад", 30.720, 50.440, 30.0),
        Asset("Міст", 30.560, 50.370, 40.0),
        Asset("Станція", 30.500, 50.420, 50.0),
    ]
    weapons = realistic_weapons_mobile_primary()
    missiles = []
    for i in range(num_missiles):
        slon, slat = random_outside(CITY_CENTER_LAT, CITY_CENTER_LON, CITY_RADIUS_KM)
        tgt = random.choice(assets)
        coords = generate_curved_path_to_target(slon, slat, tgt.lon, tgt.lat, points=40)
        missiles.append(Missile(f"M{i+1}", coords, tgt.id))
    return missiles, assets, weapons

# ---------------- Streamlit App ----------------
st.set_page_config(
    page_title="Протиповітряна оборона - AI Симулятор",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Симулятор протиповітряної оборони з DQN агентами")
st.markdown("**Реальний час онлайн симуляція з AI прийняттям рішень**")

# Ініціалізація симулятора
if 'simulator' not in st.session_state:
    missiles, assets, weapons = build_scenario()
    st.session_state.simulator = StreamlitSimulator(missiles, assets, weapons)
    st.session_state.last_update = time.time()

simulator = st.session_state.simulator

# Бокова панель з керуванням
with st.sidebar:
    st.header("🎮 Керування симуляцією")
    
    if st.button("🚀 Розпочати симуляцію", type="primary", disabled=simulator.running):
        simulator.start()
        st.rerun()
    
    if st.button("⏸️ Пауза", disabled=not simulator.running):
        simulator.stop()
        st.rerun()
    
    if st.button("🔄 Новий сценарій"):
        missiles, assets, weapons = build_scenario()
        st.session_state.simulator = StreamlitSimulator(missiles, assets, weapons)
        st.rerun()
    
    st.divider()
    
    st.subheader("📊 Статистика")
    state = simulator.get_state()
    
    alive_missiles = len([m for m in state['missiles'] if not m['destroyed']])
    total_ammo = sum(w['ammo'] for w in state['weapons'])
    assets_protected = len(state['assets'])
    
    st.metric("Активні ракети", alive_missiles)
    st.metric("Боєприпаси", total_ammo)
    st.metric("Об'єкти захисту", assets_protected)
    
    st.divider()
    
    if _HAS_TORCH:
        st.success("✅ PyTorch доступний - AI агенти активні")
    else:
        st.warning("⚠️ PyTorch недоступний - спрощений режим")

# Основна область
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("🗺️ Карта ситуації")
    
    # Показ карти з подіями
    state = simulator.get_state()
    
    # Відображення статистики на карті
    if state['missiles']:
        st.markdown("### 🚀 Ракети")
        for missile in state['missiles'][:5]:  # показуємо перші 5
            status = "💥 знищена" if missile['destroyed'] else f"🎯 {missile['remaining']} кроків"
            st.markdown(f"**{missile['id']}** → {missile['target_asset_id']} | {status}")
    
    if state['weapons']:
        st.markdown("### 🎯 Озброєння")
        for weapon in state['weapons'][:6]:  # показуємо перші 6
            st.markdown(f"**{weapon['id']}**: {weapon['ammo']} боєприпасів")

with col2:
    st.subheader("📋 Події в реальному часі")
    
    # Автооновлення
    if st.button("🔄 Оновити стан"):
        if simulator.running:
            simulator.step()
        st.rerun()
    
    # Автоматичне оновлення
    if simulator.running and time.time() - st.session_state.get('last_update', 0) > 2:
        simulator.step()
        st.session_state.last_update = time.time()
        st.rerun()
    
    # Показ останніх подій
    events = state['events']
    if events:
        for time_s, event in reversed(events[-10:]):  # останні 10 подій
            st.markdown(f"**{time_s:.1f}s**: {event}")
    else:
        st.info("Натисніть 'Розпочати симуляцію' щоб побачити події")

# Футер з інформацією
st.divider()
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🤖 AI-агенти використовують Deep Q-Network для оптимального прийняття рішень</p>
    <p>🛡️ Симулятор створено для демонстрації машинного навчання в реальному часі</p>
</div>
""", unsafe_allow_html=True)