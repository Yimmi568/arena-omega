"""Grafo ponderado del mapa. Lógica pura en Python: no importa Pygame ni NetworkX.

Modelo
------
* Nodo: tupla (x, y) de una cuadrícula width x height.
* Aristas dirigidas entre vecinos en 4 direcciones.
* Peso de la arista (a -> b) = costo de ENTRAR a la casilla b (>= 0).
  Terreno normal = 1, difícil = 3, obstáculo = infinito.
* Representación: lista de adyacencia  dict[Nodo] -> list[(vecino, peso)]
  más una matriz de costos por casilla (fuente de verdad del terreno).
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

import config

Node = Tuple[int, int]
Edge = Tuple[Node, float]

DIRECTIONS: Tuple[Node, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


class Graph:
    def __init__(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Las dimensiones del grafo deben ser positivas.")
        self.width = width
        self.height = height
        self._costs: List[List[float]] = [[config.COST_NORMAL] * width for _ in range(height)]
        self._adj: Dict[Node, List[Edge]] = {}
        self._rebuild_adjacency()

    # ------------------------------------------------------------------ básicos
    def in_bounds(self, node: Node) -> bool:
        x, y = node
        return 0 <= x < self.width and 0 <= y < self.height

    def nodes(self) -> Iterator[Node]:
        for y in range(self.height):
            for x in range(self.width):
                yield (x, y)

    def cost(self, node: Node) -> float:
        """Costo de entrar al nodo (infinito si está fuera del mapa o es obstáculo)."""
        if not self.in_bounds(node):
            return math.inf
        return self._costs[node[1]][node[0]]

    def is_walkable(self, node: Node) -> bool:
        return math.isfinite(self.cost(node))

    def is_obstacle(self, node: Node) -> bool:
        return self.in_bounds(node) and not math.isfinite(self._costs[node[1]][node[0]])

    # --------------------------------------------------------------- adyacencia
    def _raw_neighbors(self, node: Node) -> List[Node]:
        x, y = node
        return [(x + dx, y + dy) for dx, dy in DIRECTIONS if self.in_bounds((x + dx, y + dy))]

    def _rebuild_adjacency(self) -> None:
        self._adj = {n: [(m, self.cost(m)) for m in self._raw_neighbors(n)] for n in self.nodes()}

    def adjacent(self, node: Node) -> List[Edge]:
        """Todas las aristas salientes, incluidas las de peso infinito."""
        return list(self._adj.get(node, []))

    def neighbors(self, node: Node) -> List[Edge]:
        """Aristas transitables (peso finito) desde `node`. Vacío si el nodo es obstáculo."""
        if not self.is_walkable(node):
            return []
        return [(m, w) for m, w in self._adj[node] if math.isfinite(w)]

    def edge_cost(self, a: Node, b: Node) -> float:
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            raise ValueError(f"{a} y {b} no son nodos adyacentes.")
        return self.cost(b)

    def path_cost(self, path: Iterable[Node]) -> float:
        """Suma de pesos de una ruta (lista de nodos adyacentes consecutivos)."""
        nodes = list(path)
        return sum(self.edge_cost(a, b) for a, b in zip(nodes, nodes[1:]))

    # ------------------------------------------------------------------ terreno
    def set_cost(self, node: Node, cost: float) -> None:
        """Cambia el costo de una casilla y actualiza las aristas que entran a ella."""
        if not self.in_bounds(node):
            raise ValueError(f"Nodo fuera del mapa: {node}")
        if cost != cost or cost < 0:
            raise ValueError("El costo debe ser no negativo.")
        self._costs[node[1]][node[0]] = float(cost)
        for m in self._raw_neighbors(node):
            self._adj[m] = [(v, float(cost) if v == node else w) for v, w in self._adj[m]]

    def reachable_from(self, start: Node) -> Set[Node]:
        """BFS sobre aristas transitables."""
        if not self.is_walkable(start):
            return set()
        seen = {start}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for nxt, _ in self.neighbors(current):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return seen

    def count_cells(self, cost: float) -> int:
        return sum(1 for n in self.nodes() if self.cost(n) == cost)

    def generate_terrain(
        self,
        protected: Iterable[Node] = (),
        root: Optional[Node] = None,
        obstacle_density: float = config.OBSTACLE_DENSITY,
        difficult_density: float = config.DIFFICULT_DENSITY,
        max_attempts: int = config.GENERATION_MAX_ATTEMPTS,
    ) -> bool:
        """Genera terreno aleatorio con el módulo `random` (reproducible con random.seed).

        Las casillas `protected` siempre quedan con costo normal y deben ser mutuamente
        alcanzables desde `root`. Si tras `max_attempts` no se logra, genera un mapa sin
        obstáculos (solo terreno difícil) y devuelve False.
        """
        protected_set = set(protected)
        if root is None:
            root = (self.width // 2, self.height // 2)
        protected_set.add(root)

        for attempt in range(max_attempts + 1):
            allow_obstacles = attempt < max_attempts
            grid = self._random_grid(protected_set, obstacle_density, difficult_density, allow_obstacles)
            self._costs = grid
            self._rebuild_adjacency()
            if not allow_obstacles:
                return False
            if protected_set <= self.reachable_from(root):
                return True
        return False

    def _random_grid(self, protected: Set[Node], p_obstacle: float, p_difficult: float,
                     allow_obstacles: bool) -> List[List[float]]:
        grid = [[config.COST_NORMAL] * self.width for _ in range(self.height)]
        for (x, y) in self.nodes():
            if (x, y) in protected:
                continue
            r = random.random()
            if r < p_obstacle:
                if allow_obstacles:
                    grid[y][x] = config.COST_OBSTACLE
            elif r < p_obstacle + p_difficult:
                grid[y][x] = config.COST_DIFFICULT
        return grid
