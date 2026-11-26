"""Núcleo de IA de Arena Omega (Fase 3). 100% Python puro: sin Pygame.

Ciclo del agente autónomo (AgentController.tick), ejecutado cada fotograma por robot:

    perceive -> update_memory -> plan -> decide -> execute -> evaluate

* perceive:       percepción LOCAL (radio PERCEPTION_RADIUS) + avistamientos compartidos por
                  radio entre aliados (TeamBoard). Estado de estaciones e "inteligencia" sobre
                  la táctica rival llegan como señales públicas de la arena.
* update_memory:  AgentMemory registra eventos (estaciones apagadas, cambio de táctica rival,
                  zonas disputadas, Última Ronda) y decide qué eventos obligan a replanificar.
* plan:           decide SI hay que replanificar (evento, objetivo cumplido, sin ruta, revisión
                  periódica) y construye el SimplifiedGameState para el razonamiento adversario.
* decide:         aliados -> Minimax recursivo con poda Alfa-Beta; rivales -> su estrategia.
* execute:        fija el objetivo y calcula la ruta con A*/Dijkstra (Fase 2, telemetría intacta).
* evaluate:       comprueba el resultado (ruta, llegada, contacto) y alimenta la replanificación.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Dict, FrozenSet, List, Optional, Tuple

import config
from core.entities import Robot, RobotRole, RivalStrategy, Team
from core.graph import Node
from core.pathfinding import manhattan

if TYPE_CHECKING:  # evita importación circular con world.py
    from core.world import World

CAPTURAR_CENTRAL = "CAPTURAR_CENTRAL"
CAPTURAR_SECUNDARIA = "CAPTURAR_SECUNDARIA"
RECOLECTAR_ENERGIA = "RECOLECTAR_ENERGIA"
DEFENDER_ZONA = "DEFENDER_ZONA"
INTERCEPTAR_RIVAL = "INTERCEPTAR_RIVAL"
ACTIONS: Tuple[str, ...] = (CAPTURAR_CENTRAL, CAPTURAR_SECUNDARIA, RECOLECTAR_ENERGIA,
                            DEFENDER_ZONA, INTERCEPTAR_RIVAL)

TERMINAL_BASE = 1000.0   # magnitud de victoria/derrota: domina cualquier heurística


# =============================================================================
#  Estado simplificado y Minimax
# =============================================================================
@dataclass
class MinimaxStats:
    max_depth: int
    pruning: bool
    depth_reached: int = 0        # mayor profundidad alcanzada en la recursión
    nodes_evaluated: int = 0      # estados visitados (llamadas a minimax)
    leaf_evaluations: int = 0     # estados evaluados con la heurística (casos base)
    pruned_branches: int = 0      # cortes Alfa-Beta
    chosen_action: str = ""
    value: float = 0.0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class ZoneInfo:
    name: str
    center: Node
    radius: int
    rate: float        # puntos por segundo
    central: bool


def _cheb(a: Node, b: Node) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _inside(pos: Node, zone: ZoneInfo) -> bool:
    return _cheb(pos, zone.center) <= zone.radius


def _clamp_into(pos: Node, zone: ZoneInfo) -> Node:
    cx, cy = zone.center
    r = zone.radius
    return (min(max(pos[0], cx - r), cx + r), min(max(pos[1], cy - r), cy + r))


def _step_toward(pos: Node, target: Node, n: float) -> Node:
    """Avanza hasta n pasos ortogonales (primero en x, luego en y)."""
    n = int(n)
    x, y = pos
    dx = max(-n, min(n, target[0] - x))
    x += dx
    n -= abs(dx)
    dy = max(-n, min(n, target[1] - y))
    return (x, y + dy)


@dataclass
class SimplifiedGameState:
    """Modelo abstracto de la partida (posiciones aproximadas, zonas, estaciones, puntajes).

    Maximizador = equipo del agente ("aliado"); minimizador = equipo contrario. Cada ply dura
    MODEL_PLY_SECONDS; el reloj avanza tras mover el minimizador (par de plies).
    """
    time_left: float
    goal: int
    ally_score: float
    rival_score: float
    ally_pos: Node
    rival_pos: Node
    ally_home: Node
    rival_home: Node
    zones: Tuple[ZoneInfo, ...]
    stations: Tuple[Node, ...]
    station_rate: float
    ally_zone_mult: float = 1.0
    ally_station_mult: float = 1.0
    enemy_known: bool = True
    use_pruning: bool = True
    stats: MinimaxStats = field(default_factory=lambda: MinimaxStats(config.MINIMAX_DEPTH, config.MINIMAX_PRUNING))
    last_action: str = ""

    # -- utilidades ----------------------------------------------------------
    @property
    def speed(self) -> float:
        return config.MODEL_PLY_SECONDS * config.MODEL_SPEED_CELLS_PER_S

    def is_terminal(self) -> bool:
        return self.time_left <= 0 or max(self.ally_score, self.rival_score) >= self.goal

    def _zone(self, central: bool) -> ZoneInfo:
        return next(z for z in self.zones if z.central == central)

    def _target(self, action: str, pos: Node, opp: Node) -> Optional[Node]:
        if action == CAPTURAR_CENTRAL:
            return _clamp_into(pos, self._zone(True))
        if action == CAPTURAR_SECUNDARIA:
            return _clamp_into(pos, self._zone(False))
        if action == RECOLECTAR_ENERGIA:
            free = [s for s in self.stations if s != opp]
            return min(free, key=lambda s: (manhattan(pos, s), s)) if free else None
        if action == DEFENDER_ZONA:
            if pos in self.stations or any(_inside(pos, z) for z in self.zones):
                return pos                                     # mantener la posición actual
            pool = [z for z in self.zones if not _inside(opp, z)] or list(self.zones)
            z = min(pool, key=lambda z: _cheb(pos, z.center) - z.radius)
            return _clamp_into(pos, z)
        if action == INTERCEPTAR_RIVAL:
            return opp if self.enemy_known else None
        return None

    def legal_actions(self, maximizing: bool) -> List[str]:
        pos, opp = (self.ally_pos, self.rival_pos) if maximizing else (self.rival_pos, self.ally_pos)
        return [a for a in ACTIONS if self._target(a, pos, opp) is not None]

    def _income(self, pos: Node, opp: Node, t_on: float, maximizing: bool) -> float:
        if t_on <= 0:
            return 0.0
        last = self.time_left <= config.LAST_ROUND_SECONDS
        zmult = self.ally_zone_mult if maximizing else 1.0
        smult = self.ally_station_mult if maximizing else 1.0
        for z in self.zones:
            if _inside(pos, z) and not _inside(opp, z):        # zona disputada => 0 puntos
                bonus = config.LAST_ROUND_CENTRAL_MULTIPLIER if (z.central and last) else 1
                return z.rate * bonus * zmult * t_on
        if pos in self.stations and pos != opp:
            return self.station_rate * smult * t_on
        return 0.0

    def apply(self, action: str, maximizing: bool) -> "SimplifiedGameState":
        """Transición: devuelve un NUEVO estado tras aplicar `action` al jugador indicado."""
        pos, opp = (self.ally_pos, self.rival_pos) if maximizing else (self.rival_pos, self.ally_pos)
        opp_home = self.rival_home if maximizing else self.ally_home
        target = self._target(action, pos, opp)
        new_pos, new_opp, t_on = pos, opp, 0.0
        if target is not None:
            d0 = manhattan(pos, target)
            if action == INTERCEPTAR_RIVAL:
                new_pos = _step_toward(pos, target, max(0, min(self.speed, d0 - 1)))
                if manhattan(new_pos, opp) <= config.INTERCEPT_RANGE:      # intercepción: empuja al rival
                    new_opp = _step_toward(opp, opp_home, config.INTERCEPT_PUSH)
            else:
                new_pos = _step_toward(pos, target, self.speed)
                if d0 <= self.speed:
                    t_on = config.MODEL_PLY_SECONDS * (1.0 - d0 / self.speed)
        gain = self._income(new_pos, new_opp, t_on, maximizing)
        child = replace(self, last_action=action)              # copia superficial (stats compartido)
        if maximizing:
            child.ally_pos, child.rival_pos = new_pos, new_opp
            child.ally_score += gain
        else:
            child.rival_pos, child.ally_pos = new_pos, new_opp
            child.rival_score += gain
            child.time_left -= config.MODEL_PLY_SECONDS
        return child

    # -- función de evaluación heurística (punto de vista del maximizador) ----
    def _potential(self, pos: Node, opp: Node, maximizing: bool, horizon: float) -> float:
        zmult = self.ally_zone_mult if maximizing else 1.0
        smult = self.ally_station_mult if maximizing else 1.0
        last = self.time_left <= config.LAST_ROUND_SECONDS
        best = 0.0
        for z in self.zones:
            if _inside(opp, z):
                continue
            rate = z.rate * (config.LAST_ROUND_CENTRAL_MULTIPLIER if (z.central and last) else 1) * zmult
            best = max(best, rate * horizon / (1 + max(0, _cheb(pos, z.center) - z.radius)))
        for s in self.stations:
            if s != opp:
                best = max(best, self.station_rate * smult * horizon / (1 + manhattan(pos, s)))
        return best

    def terminal_value(self) -> float:
        diff = self.ally_score - self.rival_score
        return 0.0 if diff == 0 else math.copysign(TERMINAL_BASE + abs(diff), diff)

    def evaluate(self) -> float:
        if self.is_terminal():
            return self.terminal_value()
        horizon = min(self.time_left, config.MODEL_HORIZON_SECONDS)
        value = self.ally_score - self.rival_score
        last = self.time_left <= config.LAST_ROUND_SECONDS
        for z in self.zones:                                    # ingreso esperado por control de zonas
            rate = z.rate * (config.LAST_ROUND_CENTRAL_MULTIPLIER if (z.central and last) else 1)
            a_in, r_in = _inside(self.ally_pos, z), _inside(self.rival_pos, z)
            if a_in and not r_in:
                value += rate * horizon * self.ally_zone_mult
            elif r_in and not a_in:
                value -= rate * horizon
        for s in self.stations:                                 # ingreso esperado por estaciones
            if s == self.ally_pos and s != self.rival_pos:
                value += self.station_rate * horizon * self.ally_station_mult
            elif s == self.rival_pos and s != self.ally_pos:
                value -= self.station_rate * horizon
        value += 0.25 * (self._potential(self.ally_pos, self.rival_pos, True, horizon)
                         - self._potential(self.rival_pos, self.ally_pos, False, horizon))
        return value


def minimax(state: SimplifiedGameState, depth: int, max_depth: int, alpha: float, beta: float,
            maximizing_player: bool, excluded: FrozenSet[str] = frozenset()) -> Tuple[float, str]:
    """Minimax recursivo de profundidad limitada con poda Alfa-Beta opcional.

    Devuelve (valor, acción). En el nodo raíz (depth == 0) `excluded` descarta acciones (se usa
    para coordinar aliados y evitar tácticas sin ruta); en los demás niveles se ignora.

    Caso base (explícito): depth >= max_depth, o estado terminal (meta alcanzada / tiempo agotado),
    o sin acciones legales. Devuelve state.evaluate() y la acción que produjo el estado.

    Terminación: cada llamada recursiva incrementa `depth` en 1 y el caso base se cumple al llegar
    a max_depth, así que la recursión tiene como máximo max_depth + 1 niveles: nunca es infinita.

    Complejidad (b = acciones legales por nodo, <= 5; d = max_depth):
      * Tiempo:  O(b^d) estados sin poda. Con Alfa-Beta y buen orden, O(b^(d/2)) en el mejor caso.
      * Espacio: O(d) por la pila de recursión (cada nivel guarda un estado hijo y alfa/beta).
    """
    stats = state.stats
    stats.nodes_evaluated += 1
    if depth > stats.depth_reached:
        stats.depth_reached = depth

    # ---- caso base ----
    if depth >= max_depth or state.is_terminal():
        stats.leaf_evaluations += 1
        return state.evaluate(), state.last_action
    actions = [a for a in state.legal_actions(maximizing_player) if not (depth == 0 and a in excluded)]
    if not actions:
        stats.leaf_evaluations += 1
        return state.evaluate(), state.last_action

    # ---- caso recursivo ----
    best_action = actions[0]
    if maximizing_player:
        best = -math.inf
        for a in actions:
            value, _ = minimax(state.apply(a, True), depth + 1, max_depth, alpha, beta, False)
            if value > best:
                best, best_action = value, a
            alpha = max(alpha, best)
            if state.use_pruning and beta <= alpha:
                stats.pruned_branches += 1
                break
    else:
        best = math.inf
        for a in actions:
            value, _ = minimax(state.apply(a, False), depth + 1, max_depth, alpha, beta, True)
            if value < best:
                best, best_action = value, a
            beta = min(beta, best)
            if state.use_pruning and beta <= alpha:
                stats.pruned_branches += 1
                break
    return best, best_action


def run_minimax(state: SimplifiedGameState, excluded: FrozenSet[str] = frozenset()
                ) -> Tuple[float, str, MinimaxStats]:
    """Ejecuta Minimax desde la raíz registrando métricas (profundidad, estados, tiempo)."""
    state.stats = MinimaxStats(config.MINIMAX_DEPTH, config.MINIMAX_PRUNING)
    state.use_pruning = config.MINIMAX_PRUNING
    t0 = time.perf_counter()
    value, action = minimax(state, 0, config.MINIMAX_DEPTH, -math.inf, math.inf, True, excluded)
    state.stats.chosen_action, state.stats.value = action, value
    state.stats.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return value, action, state.stats


# =============================================================================
#  Percepción, memoria y coordinación
# =============================================================================
@dataclass
class Percept:
    time_s: float
    time_left: float
    last_round: bool
    position: Node
    enemies: List[Tuple[str, Node]]       # locales + compartidos por radio (vigentes)
    local_enemies: int
    allies: List[Tuple[str, Node]]
    stations: Dict[str, bool]
    zone_owner: Dict[str, str]            # PROPIA / ENEMIGA / DISPUTADA / LIBRE
    my_score: int
    enemy_score: int
    rival_strategy: str

    def summary(self) -> str:
        active = sum(1 for v in self.stations.values() if v)
        return (f"{len(self.enemies)} enemigo(s) ({self.local_enemies} local) · Central: "
                f"{self.zone_owner.get('Zona Central', '?')} · Energía {active}/{len(self.stations)}")


class AgentMemory:
    MAX = 60

    def __init__(self) -> None:
        self.events: List[str] = []
        self.plan_changes: List[str] = []
        self.results: List[str] = []
        self.last_goal: Optional[Node] = None
        self.last_goal_label = ""
        self.last_tactic: Optional[str] = None
        self.known_station_state: Dict[str, bool] = {}
        self.known_rival_strategy: Optional[str] = None
        self.zone_owner: Dict[str, str] = {}
        self.last_enemy_pos: Optional[Node] = None
        self.enemy_visible = False
        self.last_round_seen = False

    @staticmethod
    def _push(lst: List[str], text: str) -> None:
        lst.append(text)
        if len(lst) > AgentMemory.MAX:
            del lst[0]

    def log_event(self, t: float, text: str) -> None:
        self._push(self.events, f"[{t:5.1f}s] {text}")

    def log_plan_change(self, t: float, text: str) -> None:
        self._push(self.plan_changes, f"[{t:5.1f}s] {text}")

    def log_result(self, t: float, text: str) -> None:
        self._push(self.results, f"[{t:5.1f}s] {text}")

    @property
    def last_plan_change(self) -> str:
        return self.plan_changes[-1] if self.plan_changes else "(sin cambios de plan)"

    @property
    def last_event(self) -> str:
        return self.events[-1] if self.events else "(sin eventos)"


class TeamBoard:
    """Pizarra de radio del equipo: avistamientos de enemigos compartidos entre aliados."""

    def __init__(self) -> None:
        self.sightings: Dict[str, Tuple[Node, int]] = {}


@dataclass
class Decision:
    action: str
    value: float
    stats: Optional[MinimaxStats]
    reason: str
    goal: Optional[Node]
    label: str
    used_minimax: bool


RIVAL_ACTION = {RivalStrategy.AGRESIVA: CAPTURAR_CENTRAL,
                RivalStrategy.DEFENSIVA: DEFENDER_ZONA,
                RivalStrategy.OPORTUNISTA: RECOLECTAR_ENERGIA}


# =============================================================================
#  Controlador del agente
# =============================================================================
class AgentController:
    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.memory = AgentMemory()
        self.state: Optional[SimplifiedGameState] = None
        self.last_percept: Optional[Percept] = None
        self.last_decision: Optional[Decision] = None
        self.force_reason: Optional[str] = None
        self.deferred_reason: Optional[str] = None
        self.last_decision_ms = -10 ** 9
        self.blacklist: Dict[str, int] = {}
        self._arrival_logged = False
        self._noroute_logged = False

    @property
    def uses_minimax(self) -> bool:
        return self.robot.team == Team.ALIADO

    def request_replan(self, reason: str) -> None:
        self.force_reason = reason

    def holding_contact(self) -> bool:
        """True si interceptaba y ya está pegado al rival (no replanificar por 'bloqueo')."""
        p = self.last_percept
        return bool(p and self.memory.last_tactic == INTERCEPTAR_RIVAL
                    and any(manhattan(self.robot.position, pos) <= 1 for _, pos in p.enemies))

    # ------------------------------------------------------------------ ciclo
    def tick(self, world: "World") -> None:
        percept = self.perceive(world)
        events = self.update_memory(world, percept)
        reason = self.plan(world, percept, events)
        if reason is not None:
            decision = self.decide(world, percept, reason)
            self.execute(world, decision)
        self.evaluate(world, percept)

    # 1) percepción -----------------------------------------------------------
    def perceive(self, world: "World") -> Percept:
        r, team, now = self.robot, self.robot.team, world.now_ms
        board = world.boards[team]
        enemies_all = [x for x in world.robots if x.team != team]
        local = [e for e in enemies_all if manhattan(r.position, e.position) <= config.PERCEPTION_RADIUS]
        for e in local:
            board.sightings[e.name] = (e.position, now)             # compartir por radio
        shared = [(n, pos) for n, (pos, t) in board.sightings.items() if now - t <= config.SIGHTING_TTL_MS]
        allies = [(x.name, x.position) for x in world.robots if x.team == team and x is not r]
        mine = [r.position] + [p for _, p in allies]
        owner: Dict[str, str] = {}
        for z in world.zones:
            m = sum(1 for p in mine if z.contains(p))
            e = sum(1 for _, p in shared if z.contains(p))
            owner[z.name] = ("DISPUTADA" if (m and e and m == e) else "PROPIA" if m > e
                             else "ENEMIGA" if e > m else "LIBRE")
        my, en = (world.scores[Team.ALIADO], world.scores[Team.RIVAL])
        if team == Team.RIVAL:
            my, en = en, my
        p = Percept(world.elapsed_ms / 1000.0, world.time_left_s, world.is_last_round, r.position, shared,
                    len(local), allies, {s.name: s.active for s in world.stations}, owner, my, en,
                    world.rival_strategy.value)
        self.last_percept = p
        return p

    # 2) memoria ----------------------------------------------------------------
    def update_memory(self, world: "World", p: Percept) -> List[Tuple[str, bool]]:
        mem, t = self.memory, p.time_s
        events: List[Tuple[str, bool]] = []
        for name, active in p.stations.items():
            prev = mem.known_station_state.get(name)
            if prev is not None and prev != active:
                txt = f"{name} {'reactivada' if active else 'apagada'}"
                events.append((txt, True))
            mem.known_station_state[name] = active
        if mem.known_rival_strategy is not None and mem.known_rival_strategy != p.rival_strategy:
            events.append((f"Táctica rival: {mem.known_rival_strategy} → {p.rival_strategy}", True))
        mem.known_rival_strategy = p.rival_strategy
        for zname, now_owner in p.zone_owner.items():
            old = mem.zone_owner.get(zname)
            if old is not None and old != now_owner:
                threat = {"ENEMIGA", "DISPUTADA"}
                events.append((f"{zname}: {old} → {now_owner}", zname == "Zona Central"
                               and (now_owner in threat or old in threat)))
            mem.zone_owner[zname] = now_owner
        if p.last_round and not mem.last_round_seen:
            events.append(("¡Última Ronda! Zona Central x%d" % config.LAST_ROUND_CENTRAL_MULTIPLIER, True))
        mem.last_round_seen = p.last_round
        if p.enemies and not mem.enemy_visible:
            events.append((f"Enemigo avistado: {p.enemies[0][0]}", False))
        elif not p.enemies and mem.enemy_visible:
            events.append(("Enemigos fuera de alcance", False))
        mem.enemy_visible = bool(p.enemies)
        if p.enemies:
            mem.last_enemy_pos = min((pos for _, pos in p.enemies), key=lambda q: manhattan(p.position, q))
        for text, _ in events:
            mem.log_event(t, text)
            if len(mem.events) and text.startswith(("Estación", "Táctica")):
                self.blacklist.clear()                    # el mundo cambió: reintentar tácticas
        return events

    # 3) planificación ------------------------------------------------------------
    def plan(self, world: "World", p: Percept, events: List[Tuple[str, bool]]) -> Optional[str]:
        """Decide si replanificar y, para aliados, construye el estado simplificado."""
        r, now = self.robot, world.now_ms
        gap_ok = now - self.last_decision_ms >= config.MIN_REPLAN_GAP_MS
        triggers = [text for text, replan in events if replan]
        reason: Optional[str] = None
        if self.force_reason:
            reason = self.force_reason
        elif r.goal is None:
            reason = "Sin objetivo"
        else:
            if triggers:
                self.deferred_reason = triggers[0]
            if self.deferred_reason and gap_ok:
                reason = self.deferred_reason
            elif r.status == "Sin ruta" and gap_ok:
                reason = "Sin ruta: replanificando"
            elif (r.status in ("Objetivo alcanzado", "Interceptando")
                  and now - self.last_decision_ms >= config.DECISION_INTERVAL_MS):
                reason = "Revisión periódica en posición"
        self.force_reason = None
        if reason is not None:
            self.deferred_reason = None
            if self.uses_minimax:
                self.state = self._build_state(world, p)
        return reason

    def _build_state(self, world: "World", p: Percept) -> SimplifiedGameState:
        r, n = self.robot, world.size
        occupied = {x.position for x in world.robots if x is not r}
        claimed = {x.goal for x in world.robots if x is not r and x.team == r.team and x.goal is not None}
        rival_home = (n - 1 - r.home[0], n - 1 - r.home[1])           # espejo aproximado
        known = bool(p.enemies)
        enemy_pos = (min((pos for _, pos in p.enemies), key=lambda q: manhattan(r.position, q)) if known
                     else (self.memory.last_enemy_pos or rival_home))
        zones = tuple(ZoneInfo(z.name, z.center, z.radius,
                               (config.POINTS_CENTRAL_ZONE if z.is_central else config.POINTS_SECONDARY_ZONE)
                               / config.SCORE_TICK_SECONDS, z.is_central) for z in world.zones)
        stations = tuple(s.position for s in world.stations
                         if s.active and s.position not in occupied and s.position not in claimed)
        bonus = config.ROLE_SKILL_BONUS
        return SimplifiedGameState(
            time_left=p.time_left, goal=config.SCORE_GOAL, ally_score=p.my_score, rival_score=p.enemy_score,
            ally_pos=r.position, rival_pos=enemy_pos, ally_home=r.home, rival_home=rival_home,
            zones=zones, stations=stations, station_rate=config.POINTS_STATION / config.SCORE_TICK_SECONDS,
            ally_zone_mult=bonus if r.role == RobotRole.DEFENSOR else 1.0,
            ally_station_mult=bonus if r.role == RobotRole.EXPLORADOR else 1.0,
            enemy_known=known, use_pruning=config.MINIMAX_PRUNING)

    # 4) decisión ---------------------------------------------------------------------
    def decide(self, world: "World", p: Percept, reason: str) -> Decision:
        r = self.robot
        if not self.uses_minimax:                                   # rivales: según su estrategia
            world.assign_goal(r)
            return Decision(RIVAL_ACTION[r.strategy], 0.0, None, reason, r.goal, r.goal_label, False)  # type: ignore[attr-defined]
        assert self.state is not None
        now = world.now_ms
        excluded = {a for a, until in self.blacklist.items() if until > now}
        mates_central = sum(1 for x in world.robots if x is not r and x.team == r.team
                            and world.controllers[x].memory.last_tactic == CAPTURAR_CENTRAL
                            and (x.goal is not None and world.zones[0].contains(x.goal)))
        if mates_central >= config.CENTRAL_MAX_ALLIES:       # coordinación: no saturar la zona central
            excluded.add(CAPTURAR_CENTRAL)
        stats: Optional[MinimaxStats] = None
        value = 0.0
        for _ in ACTIONS:
            value, action, stats = run_minimax(self.state, frozenset(excluded))
            goal, label = self._goal_for(world, action, p)
            if goal is not None:
                return Decision(action, value, stats, reason, goal, label, True)
            excluded.add(action)                                    # sin objetivo válido: siguiente mejor
        central = world.zones[0]
        occ = {x.position for x in world.robots if x is not r}
        return Decision(CAPTURAR_CENTRAL, value, stats, reason + " (respaldo)",
                        world.zone_cell(central, r.position, occ, set()), "Capturar Zona Central", True)

    def _goal_for(self, world: "World", action: str, p: Percept) -> Tuple[Optional[Node], str]:
        r = self.robot
        occupied = {x.position for x in world.robots if x is not r}
        claimed = {x.goal for x in world.robots if x is not r and x.team == r.team and x.goal is not None}
        central, secondary = world.zones[0], world.zones[1]
        if action == CAPTURAR_CENTRAL:
            return world.zone_cell(central, r.position, occupied, claimed), "Capturar Zona Central"
        if action == CAPTURAR_SECUNDARIA:
            return world.zone_cell(secondary, r.position, occupied, claimed), "Capturar Zona Secundaria"
        if action == RECOLECTAR_ENERGIA:
            free = [s for s in world.active_stations()
                    if s.position not in occupied and s.position not in claimed]
            if not free:
                return None, ""
            s = min(free, key=lambda s: (manhattan(r.position, s.position), s.name))
            return s.position, f"Recolectar en {s.name}"
        if action == DEFENDER_ZONA:
            on_station = any(s.active and s.position == r.position for s in world.stations)
            if on_station or any(z.contains(r.position) for z in world.zones):
                return r.position, "Defender posición actual"
            zone = min(world.zones, key=lambda z: manhattan(r.position, z.center))
            return world.zone_cell(zone, r.position, occupied, claimed), f"Defender {zone.name}"
        if action == INTERCEPTAR_RIVAL:
            if not p.enemies:
                return None, ""
            name, pos = min(p.enemies, key=lambda e: manhattan(r.position, e[1]))
            return pos, f"Interceptar {name}"
        return None, ""

    # 5) ejecución -----------------------------------------------------------------------
    def execute(self, world: "World", d: Decision) -> None:
        r, mem = self.robot, self.memory
        r.goal, r.goal_label = d.goal, d.label
        world.plan_route(r)                                         # A*/Dijkstra + comparativa (Fase 2)
        if d.action != mem.last_tactic or d.goal != mem.last_goal:
            mem.log_plan_change(world.elapsed_ms / 1000.0,
                                f"{d.action} → {d.label} {d.goal} · {d.reason}")
        mem.last_tactic, mem.last_goal, mem.last_goal_label = d.action, d.goal, d.label
        self.last_decision, self.last_decision_ms = d, world.now_ms
        self._arrival_logged = self._noroute_logged = False

    # 6) evaluación ------------------------------------------------------------------------
    def evaluate(self, world: "World", p: Percept) -> None:
        r, mem, t = self.robot, self.memory, world.elapsed_ms / 1000.0
        if r.status == "Sin ruta" and not self._noroute_logged and mem.last_tactic:
            self.blacklist[mem.last_tactic] = world.now_ms + config.BLACKLIST_MS
            mem.log_result(t, f"{mem.last_tactic}: sin ruta a {r.goal}")
            self._noroute_logged = True
        elif r.status == "Objetivo alcanzado" and not self._arrival_logged and mem.last_tactic:
            mem.log_result(t, f"{mem.last_tactic} cumplida en {r.goal}")
            self._arrival_logged = True
        if mem.last_tactic == INTERCEPTAR_RIVAL and self.holding_contact():
            r.status = "Interceptando"
