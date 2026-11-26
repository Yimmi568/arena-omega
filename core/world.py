"""Composición del mundo: grafo + entidades + reglas de partida + agentes. Sin Pygame."""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import config
from core.ai_agent import AgentController, TeamBoard
from core.entities import (Captain, ControlZone, Defender, EnergyStation, Explorer,
                           Rival, RivalStrategy, Robot, RobotRole, Team)
from core.graph import Graph, Node
from core.pathfinding import (ALG_ASTAR, ALG_DIJKSTRA, SearchResult, astar, dijkstra, manhattan)

BLOCK_REPLAN_MS = 350       # tiempo bloqueado por otro robot antes de replanificar
SEARCH_LOG_LIMIT = 200

VICTORIA, DERROTA, EMPATE = "VICTORIA", "DERROTA", "EMPATE"


class World:
    def __init__(self, size_key: str, seed: int) -> None:
        """Construye el mundo. Debe llamarse justo después de `random.seed(seed)`."""
        self.size_key = size_key
        self.size = config.MAP_SIZES[size_key]
        self.seed = seed
        n, c = self.size, self.size // 2

        self.zones: List[ControlZone] = [
            ControlZone("Zona Central", (c, c), 2, config.CENTRAL_ZONE_VALUE, True),
            ControlZone("Zona Secundaria", (n // 4, n // 4), 1, config.SECONDARY_ZONE_VALUE),
        ]
        d = max(3, n // 4)
        self.stations: List[EnergyStation] = [
            EnergyStation("Estación Oeste", (c - d, c)),
            EnergyStation("Estación Este", (c + d, c)),
            EnergyStation("Estación Norte", (c, c - d)),
            EnergyStation("Estación Sur", (c, c + d)),
        ]
        self.rival_strategy = RivalStrategy.AGRESIVA
        self.algorithm = ALG_ASTAR
        self.captain = Captain("Capitán", (1, n - 2))
        self.robots: List[Robot] = [
            self.captain,
            Explorer("Explorador", (1, n - 3)),
            Defender("Defensor", (2, n - 2)),
            Rival("Rival 1", (n - 2, 1), self.rival_strategy),
            Rival("Rival 2", (n - 3, 1), self.rival_strategy),
        ]
        self.inspected: Robot = self.robots[1]
        self.search_log: List[Tuple[str, SearchResult]] = []

        # --- reglas de partida -------------------------------------------------
        self.now_ms = 0
        self._start_ms: Optional[int] = None
        self.elapsed_ms = 0
        self._next_tick_ms = int(config.SCORE_TICK_SECONDS * 1000)
        self.scores: Dict[Team, int] = {Team.ALIADO: 0, Team.RIVAL: 0}
        self.breakdown: Dict[Team, Dict[str, int]] = {
            t: {"central": 0, "secundaria": 0, "energia": 0} for t in Team}
        self.outcome: Optional[str] = None
        self.outcome_reason = ""

        # --- agentes ---------------------------------------------------------------
        self.boards: Dict[Team, TeamBoard] = {t: TeamBoard() for t in Team}
        self.controllers: Dict[Robot, AgentController] = {r: AgentController(r) for r in self.robots}

        protected: Set[Node] = {r.position for r in self.robots}
        protected |= {s.position for s in self.stations}
        for z in self.zones:
            protected |= set(z.cells())
        self.graph = Graph(n, n)
        self.graph.generate_terrain(protected=protected, root=(c, c))
        self.last_event = "Partida iniciada."
        self.replan_all("Inicio de partida")

    # ------------------------------------------------------------ estado de partida
    @property
    def time_left_s(self) -> float:
        return max(0.0, config.MATCH_TIME_SECONDS - self.elapsed_ms / 1000.0)

    @property
    def is_last_round(self) -> bool:
        return self.time_left_s <= config.LAST_ROUND_SECONDS

    @property
    def finished(self) -> bool:
        return self.outcome is not None

    def zone_presence(self, zone: ControlZone) -> Tuple[int, int]:
        a = sum(1 for r in self.robots if r.team == Team.ALIADO and zone.contains(r.position))
        v = sum(1 for r in self.robots if r.team == Team.RIVAL and zone.contains(r.position))
        return a, v

    def _score_tick(self) -> None:
        last = self.is_last_round
        for zone in self.zones:
            a, v = self.zone_presence(zone)
            if a == v:
                continue                                     # vacía o disputada: nadie puntúa
            team = Team.ALIADO if a > v else Team.RIVAL
            pts = config.POINTS_CENTRAL_ZONE if zone.is_central else config.POINTS_SECONDARY_ZONE
            if zone.is_central and last:
                pts *= config.LAST_ROUND_CENTRAL_MULTIPLIER  # bonificación "Última Ronda"
            self.scores[team] += pts
            self.breakdown[team]["central" if zone.is_central else "secundaria"] += pts
        for s in self.stations:
            if not s.active:
                continue
            for r in self.robots:
                if r.position == s.position:
                    self.scores[r.team] += config.POINTS_STATION
                    self.breakdown[r.team]["energia"] += config.POINTS_STATION

    def _check_end(self) -> None:
        a, v = self.scores[Team.ALIADO], self.scores[Team.RIVAL]
        goal = config.SCORE_GOAL
        if a >= goal or v >= goal:
            reason = f"Meta de {goal} puntos alcanzada"
        elif self.time_left_s <= 0:
            reason = "Tiempo agotado"
        else:
            return
        self.outcome = VICTORIA if a > v else DERROTA if v > a else EMPATE
        self.outcome_reason = reason
        self.last_event = f"{self.outcome}: {reason}."

    # --------------------------------------------------------------- mecánicas
    def active_stations(self) -> List[EnergyStation]:
        return [s for s in self.stations if s.active]

    def toggle_next_station(self) -> Optional[EnergyStation]:
        """Tecla E: desactiva la siguiente estación activa (o las reactiva todas).

        Los agentes lo perciben en su siguiente ciclo y replanifican de inmediato."""
        for s in self.stations:
            if s.active:
                s.deactivate()
                self.last_event = f"{s.name} desactivada."
                return s
        for s in self.stations:
            s.activate()
        self.last_event = "Todas las estaciones reactivadas."
        return None

    def cycle_rival_strategy(self) -> RivalStrategy:
        """Tecla R: cambia la estrategia del equipo rival (los agentes replanifican al percibirlo)."""
        self.rival_strategy = self.rival_strategy.next()
        for r in self.robots:
            if isinstance(r, Rival):
                r.strategy = self.rival_strategy
        self.last_event = f"Estrategia rival: {self.rival_strategy.value}."
        return self.rival_strategy

    def toggle_algorithm(self) -> str:
        """Tecla TAB: alterna el algoritmo de navegación entre A* y Dijkstra."""
        self.algorithm = ALG_DIJKSTRA if self.algorithm == ALG_ASTAR else ALG_ASTAR
        self.last_event = f"Algoritmo aliado: {self.algorithm}."
        self.replan_all(f"Algoritmo: {self.algorithm}")
        return self.algorithm

    def toggle_captain_ai(self) -> bool:
        ai = self.captain.toggle_ai()
        self.last_event = "Capitán delegado a la IA." if ai else "Capitán en control manual."
        if ai:
            ctrl = self.controllers[self.captain]
            ctrl.request_replan("Modo IA activado")
            ctrl.tick(self)
        else:
            self._reset_manual(self.captain)
        return ai

    def move_captain(self, dx: int, dy: int, now_ms: int) -> bool:
        if self.captain.ai_controlled or self.finished:
            return False
        occupied = {r.position for r in self.robots if r is not self.captain}
        return self.captain.try_move(self.graph, dx, dy, now_ms, occupied)

    # -------------------------------------------------------------- inspección
    def inspect(self, robot: Robot) -> None:
        self.inspected = robot

    def cycle_inspected(self) -> Robot:
        i = self.robots.index(self.inspected)
        self.inspected = self.robots[(i + 1) % len(self.robots)]
        return self.inspected

    # -------------------------------------------------------------- ciclo del juego
    def _is_autonomous(self, robot: Robot) -> bool:
        return robot is not self.captain or self.captain.ai_controlled

    def _reset_manual(self, robot: Robot) -> None:
        robot.goal = None
        robot.goal_label = "Sin objetivo"
        robot.clear_path()
        robot.blocked_since = None
        robot.status = "Control manual"

    def replan_all(self, reason: str = "Replanificación global") -> None:
        """Obliga a todos los agentes autónomos a ejecutar un ciclo completo ahora mismo."""
        for r in self.robots:
            if self._is_autonomous(r):
                ctrl = self.controllers[r]
                ctrl.request_replan(reason)
                ctrl.tick(self)
            else:
                self._reset_manual(r)

    def update(self, now_ms: int) -> None:
        """Avanza reloj, puntuación y agentes (ciclo percibir→...→evaluar y movimiento)."""
        self.now_ms = now_ms
        if self.finished:
            return
        if self._start_ms is None:
            self._start_ms = now_ms
        self.elapsed_ms = now_ms - self._start_ms
        step = int(config.SCORE_TICK_SECONDS * 1000)
        while self.outcome is None and self.elapsed_ms >= self._next_tick_ms:
            self._score_tick()
            self._next_tick_ms += step
            self._check_end()
        self._check_end()
        if self.finished:
            return
        for robot in self.robots:
            if self._is_autonomous(robot):
                self.controllers[robot].tick(self)
                self._advance(robot, now_ms)

    def _advance(self, robot: Robot, now_ms: int) -> None:
        if robot.goal is None:
            return
        occupied = {r.position for r in self.robots if r is not robot}
        outcome = robot.follow_path(self.graph, now_ms, occupied)
        if outcome == "moved":
            robot.blocked_since = None
            if robot.position == robot.goal:
                robot.clear_path()
                robot.status = "Objetivo alcanzado"
        elif outcome == "blocked":
            ctrl = self.controllers[robot]
            if ctrl.holding_contact():
                robot.blocked_since = None
            elif robot.blocked_since is None:
                robot.blocked_since = now_ms
            elif now_ms - robot.blocked_since > BLOCK_REPLAN_MS:
                robot.blocked_since = None
                ctrl.request_replan("Bloqueado por otro robot")
        else:
            robot.blocked_since = None

    # ------------------------------------------------------------- navegación
    def _run(self, algorithm: str, start: Node, goal: Node, blocked: Optional[Set[Node]]) -> SearchResult:
        fn = astar if algorithm == ALG_ASTAR else dijkstra
        return fn(self.graph, start, goal, blocked=blocked)

    def plan_route(self, robot: Robot) -> None:
        """Calcula la ruta con el algoritmo activo (y el otro como referencia comparativa)."""
        goal = robot.goal
        if goal is None:
            robot.clear_path()
            robot.status = "Sin objetivo"
            return
        if robot.position == goal:
            robot.clear_path()
            robot.status = "Objetivo alcanzado"
            return
        others = {r.position for r in self.robots if r is not robot}
        blocked: Optional[Set[Node]] = others
        primary = self._run(self.algorithm, robot.position, goal, blocked)
        if not primary.found:                      # sin ruta evitando robots: ignorarlos
            blocked = None
            primary = self._run(self.algorithm, robot.position, goal, blocked)
        other_alg = ALG_DIJKSTRA if self.algorithm == ALG_ASTAR else ALG_ASTAR
        reference = self._run(other_alg, robot.position, goal, blocked)

        robot.last_search = primary
        robot.reference_search = reference
        self.search_log.append((robot.name, primary))
        if len(self.search_log) > SEARCH_LOG_LIMIT:
            del self.search_log[: len(self.search_log) - SEARCH_LOG_LIMIT]
        if primary.found:
            robot.set_path(primary.path)
            robot.status = "En ruta"
        else:
            robot.clear_path()
            robot.status = "Sin ruta"

    # ----------------------------------------------------------------- objetivos
    def assign_goal(self, robot: Robot) -> None:
        """Objetivo según rol/estrategia (Fase 2). Los rivales lo usan como su 'decisión'."""
        occupied = {r.position for r in self.robots if r is not robot}
        claimed = {r.goal for r in self.robots if r is not robot and r.goal is not None}
        central, secondary = self.zones[0], self.zones[1]

        station: Optional[EnergyStation] = None
        goal: Optional[Node] = None
        label = ""

        if robot.role == RobotRole.DEFENSOR:
            goal, label = self.zone_cell(central, robot.position, occupied, claimed), "Cubrir Zona Central"
        elif robot.role == RobotRole.RIVAL:
            strategy = robot.strategy  # type: ignore[attr-defined]
            if strategy == RivalStrategy.AGRESIVA:
                goal, label = self.zone_cell(central, robot.position, occupied, claimed), "Atacar Zona Central"
            elif strategy == RivalStrategy.DEFENSIVA:
                station = self.nearest_station(robot.home, occupied, claimed)
                label = "Custodiar "
            else:
                station = self.nearest_station(robot.position, occupied, claimed)
                label = "Oportunista: "
            if station is not None:
                label += station.name
                goal = station.position
            elif goal is None:
                goal, label = self.zone_cell(central, robot.position, occupied, claimed), "Zona Central (sin estaciones)"
        else:
            station = self.nearest_station(robot.position, occupied, claimed)
            if station is not None:
                goal, label = station.position, station.name
            elif robot.role == RobotRole.EXPLORADOR:
                goal, label = self.zone_cell(secondary, robot.position, occupied, claimed), "Zona Secundaria (sin estaciones)"
            else:
                goal, label = self.zone_cell(central, robot.position, occupied, claimed), "Zona Central (sin estaciones)"

        robot.goal = goal
        robot.goal_label = label

    def nearest_station(self, origin: Node, occupied: Set[Node], claimed: Set[Node]) -> Optional[EnergyStation]:
        candidates = [s for s in self.stations if s.active and s.position not in occupied]
        if not candidates:
            return None
        pool = [s for s in candidates if s.position not in claimed] or candidates
        return min(pool, key=lambda s: (manhattan(origin, s.position), s.name))

    def zone_cell(self, zone: ControlZone, origin: Node, occupied: Set[Node], claimed: Set[Node]) -> Node:
        """Celda libre de la zona más cercana a `origin`, evitando celdas ya reclamadas por aliados."""
        free = [c for c in zone.cells() if self.graph.is_walkable(c) and c not in occupied]
        if not free:
            return zone.center
        pool = [c for c in free if c not in claimed] or free
        return min(pool, key=lambda c: (manhattan(origin, c), c))
