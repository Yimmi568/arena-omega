"""Búsqueda de rutas sobre `core.graph.Graph`. Python puro: solo heapq, time y dataclasses.

Dijkstra y A* comparten la misma implementación (`_search`); la única diferencia es la
heurística: h(n) = 0 para Dijkstra y h(n) = distancia Manhattan para A*.

Heurística Manhattan: h(n) = |x_n - x_g| + |y_n - y_g|
-----------------------------------------------------
Hipótesis: movimiento ortogonal (4 direcciones) y costo mínimo de cualquier arista = 1
(terreno normal = 1, difícil = 3, obstáculo = inf, que nunca se recorre).

* Admisibilidad: todo camino de n a la meta debe dar al menos |dx| + |dy| pasos, porque
  cada paso ortogonal reduce esa suma como máximo en 1. Como cada paso cuesta >= 1, el
  costo real h*(n) >= |dx| + |dy| = h(n). Luego h nunca sobreestima: h(n) <= h*(n).
* Consistencia: para toda arista (a, b) con costo c(a, b): un paso ortogonal cambia la
  distancia Manhattan en exactamente 1, así que h(a) <= h(b) + 1 <= h(b) + c(a, b).
  Además h(meta) = 0. La consistencia implica admisibilidad, y garantiza que f = g + h
  no decrece a lo largo de una ruta, por lo que cada nodo se expande una sola vez con su
  g óptimo y A* devuelve un camino de costo mínimo (igual al de Dijkstra).

Complejidad (V nodos, E aristas, con E <= 4V en la cuadrícula)
--------------------------------------------------------------
* Tiempo: O((V + E) log V) con montículo binario (heapq) y eliminación perezosa de
  entradas obsoletas. A* expande en la práctica muchos menos nodos que Dijkstra.
* Espacio: O(V) para g_score, padres, conjunto cerrado y la cola de prioridad.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set

import config
from core.graph import Graph, Node

ALG_ASTAR = "A*"
ALG_DIJKSTRA = "Dijkstra"
HEURISTIC_MANHATTAN = "Manhattan"
HEURISTIC_NONE = "Ninguna (h=0)"

# Costo mínimo de una arista transitable del grafo (terreno normal).
MIN_STEP_COST = config.COST_NORMAL


@dataclass
class SearchResult:
    path: List[Node]            # [inicio, ..., meta]; vacía si no hay ruta
    cost: float                 # costo total (inf si no hay ruta)
    nodes_expanded: int         # nodos extraídos de la cola y expandidos
    elapsed_ms: float           # tiempo medido con time.perf_counter()
    algorithm: str
    heuristic: str

    @property
    def found(self) -> bool:
        return len(self.path) > 0


def manhattan(a: Node, b: Node) -> float:
    """Distancia Manhattan escalada por el costo mínimo de paso (=1 en este grafo)."""
    return MIN_STEP_COST * (abs(a[0] - b[0]) + abs(a[1] - b[1]))


def zero_heuristic(a: Node, b: Node) -> float:
    return 0.0


def _search(graph: Graph, start: Node, goal: Node, algorithm: str, heuristic_name: str,
            h: Callable[[Node, Node], float], blocked: Optional[Set[Node]]) -> SearchResult:
    t0 = time.perf_counter()
    blocked = blocked or set()
    expanded = 0
    path: List[Node] = []
    cost = math.inf

    if graph.is_walkable(start) and graph.is_walkable(goal):
        g_score: Dict[Node, float] = {start: 0.0}
        parent: Dict[Node, Optional[Node]] = {start: None}
        closed: Set[Node] = set()
        tie = 0
        # Entradas del montículo: (f, h, desempate, nodo)
        heap = [(h(start, goal), h(start, goal), tie, start)]
        while heap:
            _, _, _, node = heapq.heappop(heap)
            if node in closed:
                continue                     # entrada obsoleta
            closed.add(node)
            expanded += 1
            if node == goal:
                cost = g_score[node]
                cur: Optional[Node] = node
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                break
            g = g_score[node]
            for nxt, w in graph.neighbors(node):
                if nxt in closed or (nxt in blocked and nxt != goal):
                    continue
                new_g = g + w
                if new_g < g_score.get(nxt, math.inf):
                    g_score[nxt] = new_g
                    parent[nxt] = node
                    hv = h(nxt, goal)
                    tie += 1
                    heapq.heappush(heap, (new_g + hv, hv, tie, nxt))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResult(path, cost, expanded, elapsed_ms, algorithm, heuristic_name)


def dijkstra(graph: Graph, start: Node, goal: Node, blocked: Optional[Set[Node]] = None) -> SearchResult:
    """Camino de costo mínimo sin heurística (h = 0). `blocked`: nodos a evitar (opcional).

    Tiempo O((V + E) log V), espacio O(V).
    """
    return _search(graph, start, goal, ALG_DIJKSTRA, HEURISTIC_NONE, zero_heuristic, blocked)


def astar(graph: Graph, start: Node, goal: Node, blocked: Optional[Set[Node]] = None) -> SearchResult:
    """A* con f(n) = g(n) + h(n), h = distancia Manhattan (admisible y consistente).

    Demostración: ver el docstring del módulo. Como el costo mínimo de cualquier arista es 1,
    Manhattan nunca sobreestima el costo real, y |h(a) - h(b)| = 1 <= c(a, b) en cada paso.
    Tiempo O((V + E) log V), espacio O(V).
    """
    return _search(graph, start, goal, ALG_ASTAR, HEURISTIC_MANHATTAN, manhattan, blocked)
