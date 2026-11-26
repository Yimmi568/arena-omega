"""Entidades del juego. Lógica pura: sin Pygame ni código de dibujo."""
from __future__ import annotations

from enum import Enum
from typing import Iterable, List, Optional, Set

import config
from core.graph import Graph, Node
from core.pathfinding import SearchResult


class Team(Enum):
    ALIADO = "Aliado"
    RIVAL = "Rival"


class RobotRole(Enum):
    CAPITAN = "Capitán"
    EXPLORADOR = "Explorador"
    DEFENSOR = "Defensor"
    RIVAL = "Rival"


class RivalStrategy(Enum):
    AGRESIVA = "Agresiva"
    DEFENSIVA = "Defensiva"
    OPORTUNISTA = "Oportunista"

    def next(self) -> "RivalStrategy":
        members = list(RivalStrategy)
        return members[(members.index(self) + 1) % len(members)]


class Robot:
    ROLE: RobotRole = RobotRole.EXPLORADOR
    TEAM: Team = Team.ALIADO
    MOVE_DELAY_FACTOR: float = 1.0

    def __init__(self, name: str, position: Node) -> None:
        self.name = name
        self.position: Node = position
        self.home: Node = position           # punto de aparición
        self.max_energy = 100
        self.energy = 100
        self.ai_controlled = True
        self.path: List[Node] = []           # ruta restante: path[0] es la posición actual
        self.goal: Optional[Node] = None
        self.goal_label = "Sin objetivo"
        self.status = "Inactivo"
        self.last_search: Optional[SearchResult] = None       # búsqueda del algoritmo activo
        self.reference_search: Optional[SearchResult] = None  # mismo problema, otro algoritmo
        self.blocked_since: Optional[int] = None
        self.steps_taken = 0
        self.total_move_cost = 0.0
        self.next_move_at = 0                # ms; el movimiento cuesta tiempo según el terreno

    @property
    def role(self) -> RobotRole:
        return self.ROLE

    @property
    def team(self) -> Team:
        return self.TEAM

    def set_path(self, path: Iterable[Node]) -> None:
        self.path = list(path)

    def clear_path(self) -> None:
        self.path = []

    def try_move(self, graph: Graph, dx: int, dy: int, now_ms: int,
                 occupied: Optional[Set[Node]] = None) -> bool:
        """Mueve una casilla si el terreno es transitable, no está ocupada y ya pasó el enfriamiento."""
        if now_ms < self.next_move_at or (dx, dy) == (0, 0):
            return False
        target = (self.position[0] + dx, self.position[1] + dy)
        if not graph.is_walkable(target) or (occupied and target in occupied):
            return False
        cost = graph.cost(target)
        self.position = target
        self.steps_taken += 1
        self.total_move_cost += cost
        self.next_move_at = now_ms + int(config.BASE_MOVE_DELAY_MS * self.MOVE_DELAY_FACTOR * cost)
        return True

    def follow_path(self, graph: Graph, now_ms: int, occupied: Set[Node]) -> str:
        """Avanza un paso por la ruta. Devuelve: 'idle', 'cooldown', 'moved' o 'blocked'.

        Entrar a una casilla de costo 3 fija un enfriamiento 3 veces mayor, de modo que
        el terreno difícil se cruza más lento.
        """
        if len(self.path) < 2:
            return "idle"
        if now_ms < self.next_move_at:
            return "cooldown"
        nxt = self.path[1]
        dx, dy = nxt[0] - self.position[0], nxt[1] - self.position[1]
        if abs(dx) + abs(dy) != 1:
            return "blocked"
        if self.try_move(graph, dx, dy, now_ms, occupied):
            self.path.pop(0)
            return "moved"
        return "blocked"


class Captain(Robot):
    ROLE = RobotRole.CAPITAN

    def __init__(self, name: str, position: Node) -> None:
        super().__init__(name, position)
        self.ai_controlled = False          # arranca en modo manual
        self.status = "Control manual"

    def toggle_ai(self) -> bool:
        self.ai_controlled = not self.ai_controlled
        return self.ai_controlled


class Explorer(Robot):
    ROLE = RobotRole.EXPLORADOR
    MOVE_DELAY_FACTOR = 0.8                 # más veloz


class Defender(Robot):
    ROLE = RobotRole.DEFENSOR
    MOVE_DELAY_FACTOR = 1.2                 # más lento


class Rival(Robot):
    ROLE = RobotRole.RIVAL
    TEAM = Team.RIVAL

    def __init__(self, name: str, position: Node,
                 strategy: RivalStrategy = RivalStrategy.AGRESIVA) -> None:
        super().__init__(name, position)
        self.strategy = strategy


class EnergyStation:
    def __init__(self, name: str, position: Node, energy_value: int = config.ENERGY_STATION_VALUE) -> None:
        self.name = name
        self.position = position
        self.energy_value = energy_value
        self.active = True

    def activate(self) -> None:
        self.active = True

    def deactivate(self) -> None:
        self.active = False


class ControlZone:
    """Zona cuadrada de control (distancia de Chebyshev <= radius desde el centro)."""

    def __init__(self, name: str, center: Node, radius: int, value: int, is_central: bool = False) -> None:
        self.name = name
        self.center = center
        self.radius = radius
        self.value = value
        self.is_central = is_central

    def contains(self, node: Node) -> bool:
        return (abs(node[0] - self.center[0]) <= self.radius
                and abs(node[1] - self.center[1]) <= self.radius)

    def cells(self) -> List[Node]:
        cx, cy = self.center
        r = self.radius
        return [(x, y) for y in range(cy - r, cy + r + 1) for x in range(cx - r, cx + r + 1)]
