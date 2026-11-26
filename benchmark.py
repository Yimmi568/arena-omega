#!/usr/bin/env python3
"""Arena Omega - experimentación automatizada (headless, sin Pygame, solo librería estándar).

Uso:
    python benchmark.py            # corrida completa (~1-3 min)
    python benchmark.py --quick    # corrida reducida para verificar rápido

Experimentos
  1. Dijkstra vs A* (Manhattan): 3 tamaños x 5 semillas x varios pares origen-destino.
     Mide costo (debe ser idéntico), nodos expandidos, tiempo (perf_counter) y pico de memoria (tracemalloc).
  2. Minimax con y sin poda Alfa-Beta sobre estados tácticos de prueba (misma acción y mismo valor).
  3. Aceptación de adaptación dinámica: E (apagar estación) y R (cambiar estrategia rival), con asserts.

Salidas: resultados/experimentos.csv y resultados/reporte_experimental.md
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config
from core.ai_agent import MinimaxStats, SimplifiedGameState, ZoneInfo, minimax
from core.entities import Rival, RivalStrategy
from core.graph import Node
from core.pathfinding import ALG_ASTAR, ALG_DIJKSTRA, astar, dijkstra, manhattan
from core.world import World

SEEDS = [10, 20, 30, 40, 50]
SIZE_KEYS = list(config.MAP_SIZES)
OUT_DIR = ROOT / "resultados"
FIELDS = ["experimento", "tamano", "semilla", "caso", "variante", "origen", "destino", "costo_valor",
          "nodos", "profundidad", "tiempo_ms", "memoria_kb", "accion", "resultado"]

Row = Dict[str, object]


def new_row(**kw) -> Row:
    row: Row = {k: "" for k in FIELDS}
    row.update(kw)
    return row


def build_world(size_key: str, seed: int) -> World:
    random.seed(seed)                       # misma generación que main.new_world, sin importar pygame
    return World(size_key, seed)


def mean(xs: Sequence[float]) -> float:
    return statistics.mean(xs) if xs else float("nan")


def sd(xs: Sequence[float]) -> float:
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# =============================================================================
#  Experimento 1: Dijkstra vs A*
# =============================================================================
def sample_pairs(graph, size: int, seed: int, n_pairs: int) -> List[Tuple[Node, Node]]:
    rng = random.Random(seed * 7919 + size)
    reach = sorted(graph.reachable_from((size // 2, size // 2)))
    min_d = max(4, size // 2)
    pairs: List[Tuple[Node, Node]] = []
    seen = set()
    attempts = 0
    while len(pairs) < n_pairs and attempts < n_pairs * 300:
        attempts += 1
        a, b = rng.choice(reach), rng.choice(reach)
        if a != b and manhattan(a, b) >= min_d and (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b))
    return pairs


def peak_kb(fn, graph, a: Node, b: Node) -> float:
    gc.collect()
    tracemalloc.start()
    fn(graph, a, b)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024.0


def experiment1(n_pairs: int, repeats: int, rows: List[Row], failures: List[str]) -> None:
    algs = ((dijkstra, ALG_DIJKSTRA), (astar, ALG_ASTAR))
    for size_key in SIZE_KEYS:
        for seed in SEEDS:
            world = build_world(size_key, seed)
            g = world.graph
            pairs = sample_pairs(g, world.size, seed, n_pairs)
            print(f"  [Exp1] {size_key:8s} semilla {seed}: {len(pairs)} pares", flush=True)
            for i, (a, b) in enumerate(pairs):
                for fn, _ in algs:
                    fn(g, a, b)                                   # calentamiento
                times = {ALG_DIJKSTRA: [], ALG_ASTAR: []}
                last = {}
                for _ in range(repeats):                          # intercalado: reduce el sesgo temporal
                    for fn, name in algs:
                        r = fn(g, a, b)
                        times[name].append(r.elapsed_ms)
                        last[name] = r
                rd, ra = last[ALG_DIJKSTRA], last[ALG_ASTAR]
                ok = (rd.found and ra.found and abs(rd.cost - ra.cost) < 1e-9
                      and abs(g.path_cost(rd.path) - rd.cost) < 1e-9
                      and abs(g.path_cost(ra.path) - ra.cost) < 1e-9)
                if not ok:
                    failures.append(f"Exp1 {size_key} s{seed} par{i}: costos distintos o ruta inválida")
                for fn, name in algs:
                    r = last[name]
                    rows.append(new_row(
                        experimento=1, tamano=size_key, semilla=seed, caso=f"par{i:02d}", variante=name,
                        origen=f"{a[0]}:{a[1]}", destino=f"{b[0]}:{b[1]}", costo_valor=round(r.cost, 6),
                        nodos=r.nodes_expanded, tiempo_ms=round(statistics.median(times[name]), 6),
                        memoria_kb=round(peak_kb(fn, g, a, b), 3),
                        resultado="OK" if ok else "FALLO"))


# =============================================================================
#  Experimento 2: Minimax con y sin poda
# =============================================================================
def build_states(size_key: str, seed: int) -> List[Tuple[str, SimplifiedGameState]]:
    world = build_world(size_key, seed)
    n = world.size
    rng = random.Random(seed * 31 + n)
    reach = sorted(world.graph.reachable_from((n // 2, n // 2)))
    zones = tuple(ZoneInfo(z.name, z.center, z.radius,
                           (config.POINTS_CENTRAL_ZONE if z.is_central else config.POINTS_SECONDARY_ZONE)
                           / config.SCORE_TICK_SECONDS, z.is_central) for z in world.zones)
    rate = config.POINTS_STATION / config.SCORE_TICK_SECONDS
    all_st = tuple(s.position for s in world.stations)
    ah, rh = (1, n - 2), (n - 2, 1)

    def make(time_left, a_sc, r_sc, ap, rp, sts, zm, sm):
        return SimplifiedGameState(time_left=time_left, goal=config.SCORE_GOAL, ally_score=a_sc, rival_score=r_sc,
                                   ally_pos=ap, rival_pos=rp, ally_home=ah, rival_home=rh, zones=zones,
                                   stations=sts, station_rate=rate, ally_zone_mult=zm, ally_station_mult=sm,
                                   enemy_known=True)

    def rpos():
        return rng.choice(reach), rng.choice(reach)

    out = [("inicio", make(120.0, 0, 0, ah, rh, all_st, 1.0, 1.0))]
    ap, rp = rpos()
    out.append(("medio", make(70.0, 150, 210, ap, rp, tuple(rng.sample(all_st, 3)), rng.choice([1.0, 2.0]), rng.choice([1.0, 2.0]))))
    ap, rp = rpos()
    out.append(("ultima_ronda", make(24.0, 300, 320, ap, rp, tuple(rng.sample(all_st, 2)), rng.choice([1.0, 2.0]), 1.0)))
    ap, rp = rpos()
    out.append(("meta_cercana", make(40.0, 494, 300, ap, rp, all_st, 1.0, rng.choice([1.0, 2.0]))))
    return out


def experiment2(depths: Sequence[int], rows: List[Row], failures: List[str]) -> None:
    for size_key in SIZE_KEYS:
        for seed in SEEDS:
            print(f"  [Exp2] {size_key:8s} semilla {seed}", flush=True)
            for variant, state in build_states(size_key, seed):
                for depth in depths:
                    reps = 3 if depth <= 4 else 1
                    res = {}
                    for pruning in (False, True):
                        times = []
                        for _ in range(reps):
                            st = replace(state, stats=MinimaxStats(depth, pruning), use_pruning=pruning)
                            t0 = time.perf_counter()
                            value, action = minimax(st, 0, depth, -math.inf, math.inf, True)
                            times.append((time.perf_counter() - t0) * 1000.0)
                        res[pruning] = (value, action, st.stats, statistics.median(times))
                    same = res[False][1] == res[True][1] and abs(res[False][0] - res[True][0]) < 1e-9
                    if not same:
                        failures.append(f"Exp2 {size_key} s{seed} {variant} d{depth}: poda cambia la decisión")
                    for pruning, label in ((False, "sin_poda"), (True, "alfa_beta")):
                        value, action, stats, ms = res[pruning]
                        rows.append(new_row(
                            experimento=2, tamano=size_key, semilla=seed, caso=f"{variant}@d{depth}",
                            variante=label, costo_valor=round(value, 6), nodos=stats.nodes_evaluated,
                            profundidad=stats.depth_reached, tiempo_ms=round(ms, 6), accion=action,
                            resultado="OK" if same else "FALLO"))


# =============================================================================
#  Experimento 3: aceptación de adaptación dinámica (headless)
# =============================================================================
def advance(world: World, ms: int) -> None:
    t = world.now_ms
    for _ in range(ms // 16):
        t += 16
        world.update(t)


def plan_core(entry: str) -> str:
    """Parte 'TÁCTICA → objetivo' de una entrada de plan_changes (sin marca de tiempo ni motivo)."""
    return entry.split("] ", 1)[1].rsplit(" · ", 1)[0]


def no_mechanical_repeat(world: World) -> bool:
    for r in world.robots:
        ch = [plan_core(e) for e in world.controllers[r].memory.plan_changes]
        if any(a == b for a, b in zip(ch, ch[1:])):
            return False
    return True


class Checks:
    def __init__(self, rows: List[Row], failures: List[str], seed: int, variant: str) -> None:
        self.rows, self.failures, self.seed, self.variant = rows, failures, seed, variant

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        try:
            assert cond, name
            ok = True
        except AssertionError:
            ok = False
            self.failures.append(f"Exp3 {self.variant} s{self.seed}: {name} {detail}")
        self.rows.append(new_row(experimento=3, tamano="mediano", semilla=self.seed, caso=name,
                                 variante=self.variant, accion=detail, resultado="OK" if ok else "FALLO"))


def scenario_station_off(seed: int, rows: List[Row], failures: List[str]) -> None:
    c = Checks(rows, failures, seed, "E_estacion")
    world = build_world("mediano", seed)
    world.toggle_captain_ai()
    world.cycle_rival_strategy()
    world.cycle_rival_strategy()                                   # Oportunista: los rivales buscan estaciones
    advance(world, 8000)
    target = next((s for r in world.robots for s in world.stations if s.active and r.goal == s.position), None)
    c.check("preparacion_hay_agente_con_objetivo_estacion", target is not None)
    if target is None:
        return
    auto = [r for r in world.robots if world._is_autonomous(r)]
    affected = [r for r in world.robots if r.goal == target.position]
    before = {r.name: (r.goal, world.controllers[r].memory.last_tactic,
                       len(world.controllers[r].memory.plan_changes), r.last_search) for r in world.robots}
    world.stations.sort(key=lambda s: s is not target)             # preparación: la estación elegida va primera
    deactivated = world.toggle_next_station()                      # tecla E
    advance(world, 2500)
    c.check("estacion_desactivada", deactivated is target and not target.active)
    c.check("evento_percibido_por_todos", all(
        any(f"{target.name} apagada" in e for e in world.controllers[r].memory.events) for r in auto))
    c.check("afectados_registran_plan_changes", all(
        len(world.controllers[r].memory.plan_changes) > before[r.name][2]
        and any(target.name in e for e in world.controllers[r].memory.plan_changes[before[r.name][2]:])
        for r in affected), f"afectados={[r.name for r in affected]}")
    c.check("afectados_cambian_objetivo", all(
        r.goal != before[r.name][0] and r.goal != target.position for r in affected))
    c.check("afectados_recalculan_ruta", all(r.last_search is not before[r.name][3] for r in affected))
    c.check("afectados_con_ruta_valida", all(
        r.status in ("En ruta", "Objetivo alcanzado") and (r.position == r.goal or (r.path and r.path[-1] == r.goal))
        for r in affected))
    c.check("sin_repeticion_mecanica", no_mechanical_repeat(world))


def scenario_rival_strategy(seed: int, rows: List[Row], failures: List[str]) -> None:
    c = Checks(rows, failures, seed, "R_estrategia")
    world = build_world("mediano", seed)
    world.toggle_captain_ai()
    advance(world, 8000)                                           # estrategia inicial: Agresiva
    rivals = [r for r in world.robots if isinstance(r, Rival)]
    auto_allies = [r for r in world.robots if r.team.value == "Aliado" and world._is_autonomous(r)]
    before = {r.name: (r.goal, world.controllers[r].memory.last_tactic,
                       len(world.controllers[r].memory.plan_changes)) for r in rivals}
    t_r = world.now_ms
    world.cycle_rival_strategy()                                   # tecla R: Agresiva -> Defensiva
    advance(world, 2500)
    msg = "Táctica rival: Agresiva → Defensiva"
    c.check("estrategia_cambiada", world.rival_strategy == RivalStrategy.DEFENSIVA
            and all(r.strategy == RivalStrategy.DEFENSIVA for r in rivals))
    c.check("rivales_registran_plan_changes", all(
        len(world.controllers[r].memory.plan_changes) > before[r.name][2]
        and any(msg in e for e in world.controllers[r].memory.plan_changes[before[r.name][2]:])
        for r in rivals))
    c.check("rivales_cambian_objetivo_y_tactica", all(
        r.goal != before[r.name][0] and world.controllers[r].memory.last_tactic != before[r.name][1]
        for r in rivals), f"{[(r.name, before[r.name][1], world.controllers[r].memory.last_tactic) for r in rivals]}")
    c.check("aliados_perciben_cambio", all(
        any(msg in e for e in world.controllers[r].memory.events) for r in auto_allies))
    c.check("aliados_replanifican", all(world.controllers[r].last_decision_ms >= t_r for r in auto_allies))
    c.check("sin_repeticion_mecanica", no_mechanical_repeat(world))


def experiment3(rows: List[Row], failures: List[str]) -> None:
    for seed in SEEDS:
        print(f"  [Exp3] semilla {seed}", flush=True)
        scenario_station_off(seed, rows, failures)
        scenario_rival_strategy(seed, rows, failures)


# =============================================================================
#  Reporte
# =============================================================================
def sel(rows: List[Row], **kw) -> List[Row]:
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def fmt(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}"


def build_report(rows: List[Row], failures: List[str], meta: Dict[str, str], n_pairs: int,
                 depths: Sequence[int]) -> str:
    L: List[str] = ["# Reporte experimental - Arena Omega", "",
                    "## 1. Entorno y parámetros", "",
                    md_table(["Parámetro", "Valor"], [[k, v] for k, v in meta.items()]), ""]

    # ---- Exp 1 ----
    L += ["## 2. Experimento 1 - Dijkstra vs A* (Manhattan)", "",
          f"{len(SIZE_KEYS)} tamaños x {len(SEEDS)} semillas = {len(SIZE_KEYS) * len(SEEDS)} escenarios; "
          f"hasta {n_pairs} pares origen-destino por escenario (distancia Manhattan >= max(4, N/2)). "
          "Tiempo = mediana de varias repeticiones con `time.perf_counter()`; memoria = pico de `tracemalloc` en una búsqueda.", ""]
    tab, tot_d, tot_a, red_all, ok_all, n_all = [], [], [], [], 0, 0
    by_size: Dict[str, Tuple[float, float, float]] = {}
    for size in SIZE_KEYS:
        d = sel(rows, experimento=1, tamano=size, variante=ALG_DIJKSTRA)
        a = sel(rows, experimento=1, tamano=size, variante=ALG_ASTAR)
        nd, na = [r["nodos"] for r in d], [r["nodos"] for r in a]
        td, ta = [r["tiempo_ms"] for r in d], [r["tiempo_ms"] for r in a]
        md_, ma_ = [r["memoria_kb"] for r in d], [r["memoria_kb"] for r in a]
        ok = sum(1 for x in d if x["resultado"] == "OK")
        per_seed = []
        for s in SEEDS:
            ds = [r["nodos"] for r in d if r["semilla"] == s]
            as_ = [r["nodos"] for r in a if r["semilla"] == s]
            if ds and mean(ds) > 0:
                per_seed.append(100.0 * (1 - mean(as_) / mean(ds)))
        red = 100.0 * (1 - mean(na) / mean(nd))
        tot_d += nd
        tot_a += na
        red_all += per_seed
        ok_all += ok
        n_all += len(d)
        by_size[size] = (red, mean(td) / mean(ta), mean(md_) / mean(ma_))
        tab.append([f"{size} ({config.MAP_SIZES[size]}x{config.MAP_SIZES[size]})", str(len(d)), f"{ok}/{len(d)}",
                    f"{fmt(mean(nd), 1)} ± {fmt(sd(nd), 1)}", f"{fmt(mean(na), 1)} ± {fmt(sd(na), 1)}",
                    f"{fmt(red, 1)} % (±{fmt(sd(per_seed), 1)} entre semillas)",
                    fmt(mean(td), 3), fmt(mean(ta), 3), f"x{fmt(mean(td) / mean(ta), 2)}",
                    fmt(mean(md_), 1), fmt(mean(ma_), 1)])
    L += [md_table(["Mapa", "Pares", "Costo idéntico", "Nodos Dijkstra (media ± σ)", "Nodos A* (media ± σ)",
                    "Reducción de nodos", "t Dijkstra (ms)", "t A* (ms)", "Aceleración",
                    "Mem. pico Dijkstra (KB)", "Mem. pico A* (KB)"], tab), ""]
    # por semilla
    seed_tab = []
    for size in SIZE_KEYS:
        for s in SEEDS:
            d = [r["nodos"] for r in sel(rows, experimento=1, tamano=size, semilla=s, variante=ALG_DIJKSTRA)]
            a = [r["nodos"] for r in sel(rows, experimento=1, tamano=size, semilla=s, variante=ALG_ASTAR)]
            if d:
                seed_tab.append([size, str(s), fmt(mean(d), 1), fmt(mean(a), 1), fmt(100 * (1 - mean(a) / mean(d)), 1) + " %"])
    L += ["Detalle por escenario (nodos expandidos promedio):", "",
          md_table(["Mapa", "Semilla", "Dijkstra", "A*", "Reducción"], seed_tab), ""]
    le = sum(1 for x, y in zip(sel(rows, experimento=1, variante=ALG_DIJKSTRA), sel(rows, experimento=1, variante=ALG_ASTAR))
             if y["nodos"] <= x["nodos"])
    L += [f"**Verificación de optimalidad:** costo idéntico en {ok_all}/{n_all} búsquedas "
          f"(y `Graph.path_cost(path)` coincide con el costo informado). "
          f"A* expandió igual o menos nodos que Dijkstra en {le}/{n_all} pares.", ""]

    # ---- Exp 2 ----
    L += ["## 3. Experimento 2 - Minimax con y sin poda Alfa-Beta", "",
          "Estados tácticos de prueba: 4 variantes (`inicio`, `medio`, `ultima_ronda`, `meta_cercana`, esta última "
          "alcanza estados terminales dentro del árbol) x 15 escenarios = 60 estados por profundidad. "
          f"Ramificación máxima b = {5}.", ""]
    t2, prev = [], None
    tot_same, tot_n = 0, 0
    for depth in depths:
        s = [r for r in sel(rows, experimento=2, variante="sin_poda") if r["caso"].endswith(f"@d{depth}")]
        p = [r for r in sel(rows, experimento=2, variante="alfa_beta") if r["caso"].endswith(f"@d{depth}")]
        ns, np_ = [r["nodos"] for r in s], [r["nodos"] for r in p]
        ts, tp = [r["tiempo_ms"] for r in s], [r["tiempo_ms"] for r in p]
        same = sum(1 for r in s if r["resultado"] == "OK")
        tot_same += same
        tot_n += len(s)
        growth = "-" if prev is None else f"x{fmt(mean(ns) / prev, 2)}"
        prev = mean(ns)
        t2.append([str(depth), str(max(r["profundidad"] for r in s)), f"{fmt(mean(ns), 1)}", growth, fmt(mean(np_), 1),
                   fmt(100 * (1 - mean(np_) / mean(ns)), 1) + " %", fmt(mean(ts), 3), fmt(mean(tp), 3),
                   f"{same}/{len(s)}"])
    L += [md_table(["Prof. d", "Prof. alcanzada", "Estados sin poda", "Crecimiento", "Estados con poda",
                    "Reducción", "t sin poda (ms)", "t con poda (ms)", "Misma acción y valor"], t2), ""]
    L += [f"**Verificación:** la poda eligió exactamente la misma acción y el mismo valor minimax en {tot_same}/{tot_n} comparaciones. "
          "El crecimiento de estados sin poda por nivel se aproxima a b (O(b^d)); la poda lo reduce sin alterar la decisión.", ""]

    # ---- Exp 3 ----
    L += ["## 4. Experimento 3 - Aceptación de adaptación dinámica", "",
          "Simulación headless (mapa mediano, Capitán en modo IA). Escenario **E**: se apaga la estación que un agente tenía como objetivo "
          "(`World.toggle_next_station`). Escenario **R**: los rivales cambian de Agresiva a Defensiva (`World.cycle_rival_strategy`).", ""]
    e3 = []
    names = sorted({r["caso"] for r in sel(rows, experimento=3)})
    for variant in ("E_estacion", "R_estrategia"):
        for name in names:
            rs = [r for r in sel(rows, experimento=3, variante=variant, caso=name)]
            if rs:
                e3.append([variant, name, f"{sum(1 for r in rs if r['resultado'] == 'OK')}/{len(rs)}"])
    L += [md_table(["Escenario", "Aserción", "Semillas OK"], e3), ""]

    # ---- Conclusiones ----
    L += ["## 5. Conclusiones", ""]
    L.append(f"1. **Optimalidad:** Dijkstra y A* obtuvieron el mismo costo en {ok_all}/{n_all} búsquedas; la heurística Manhattan "
             "(admisible y consistente con costo mínimo de arista 1) no sacrifica optimalidad.")
    reds = [by_size[k][0] for k in SIZE_KEYS]
    trend = ("crece con el tamaño del mapa" if reds == sorted(reds) else
             "no es monótona con el tamaño del mapa (depende de la distribución de obstáculos y de las parejas muestreadas)")
    L.append(f"2. **Eficiencia de A*:** expandió en promedio {fmt(100 * (1 - mean(tot_a) / mean(tot_d)), 1)} % menos nodos que Dijkstra "
             "en el conjunto total de pares; por tamaño: "
             + ", ".join(f"{k} {fmt(by_size[k][0], 1)} %" for k in SIZE_KEYS) + f". La reducción {trend}.")
    L.append("3. **Tiempo y memoria:** aceleración media de A* sobre Dijkstra por tamaño: "
             + ", ".join(f"{k} x{fmt(by_size[k][1], 2)}" for k in SIZE_KEYS)
             + "; el pico de memoria de Dijkstra es "
             + ", ".join(f"x{fmt(by_size[k][2], 2)}" for k in SIZE_KEYS)
             + " veces el de A* (mismo orden de tamaños). Menos nodos expandidos implican menos entradas en g_score, padres, cerrados y montículo.")
    L.append("4. **Minimax:** la poda Alfa-Beta redujo los estados visitados sin cambiar nunca la decisión; "
             "la ventaja absoluta crece con la profundidad (O(b^d) sin poda frente a un árbol efectivo mucho menor).")
    L.append("5. **Adaptación dinámica:** ante E y R, la memoria de los agentes registra el evento, los agentes afectados "
             "replanifican con un nuevo objetivo y la ruta se recalcula; no se repiten entradas idénticas de plan.")
    L += ["", "**Limitaciones:** los tiempos dependen de la máquina y del intérprete (ver sección 1); la memoria medida es el pico de "
          "asignaciones de Python durante una búsqueda, no la RSS del proceso; los estados de Minimax son escenarios sintéticos, "
          "no trazas completas de partida.", ""]
    L += ["## 6. Estado global", ""]
    L.append("**Todas las verificaciones pasaron.**" if not failures else
             f"**{len(failures)} verificación(es) fallaron:**\n\n" + "\n".join(f"- {f}" for f in failures[:30]))
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark headless de Arena Omega")
    ap.add_argument("--quick", action="store_true", help="corrida reducida (verificación rápida)")
    ap.add_argument("--pairs", type=int, default=None, help="pares origen-destino por escenario")
    args = ap.parse_args()
    n_pairs = args.pairs or (4 if args.quick else 20)
    repeats = 2 if args.quick else 5
    depths = (2, 3, 4) if args.quick else (2, 3, 4, 5, 6)

    meta = {
        "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Sistema operativo": platform.platform(),
        "Procesador": platform.processor() or platform.machine() or "desconocido",
        "Arquitectura / núcleos lógicos": f"{platform.machine()} / {os.cpu_count()}",
        "Python": f"{platform.python_implementation()} {platform.python_version()}",
        "Semillas": str(SEEDS),
        "Mapas": ", ".join(f"{k} {v}x{v}" for k, v in config.MAP_SIZES.items()),
        "Pares por escenario / repeticiones de tiempo": f"{n_pairs} / {repeats}",
        "Profundidades Minimax": str(list(depths)),
        "Modo": "rápido (--quick)" if args.quick else "completo",
    }
    print("== Arena Omega: benchmark headless ==")
    for k, v in meta.items():
        print(f"  {k}: {v}")

    rows: List[Row] = []
    failures: List[str] = []
    t0 = time.perf_counter()
    print("Experimento 1: Dijkstra vs A*")
    experiment1(n_pairs, repeats, rows, failures)
    print("Experimento 2: Minimax con/sin poda")
    experiment2(depths, rows, failures)
    print("Experimento 3: adaptación dinámica")
    experiment3(rows, failures)
    meta["Duración total del benchmark"] = f"{time.perf_counter() - t0:.1f} s"
    meta["Módulo Pygame cargado"] = "no (headless)" if "pygame" not in sys.modules else "SÍ (revisar)"

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "experimentos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    report = build_report(rows, failures, meta, n_pairs, depths)
    (OUT_DIR / "reporte_experimental.md").write_text(report, encoding="utf-8")
    print(f"\nFilas CSV: {len(rows)}  ->  {OUT_DIR / 'experimentos.csv'}")
    print(f"Reporte  ->  {OUT_DIR / 'reporte_experimental.md'}")
    if failures:
        print(f"FALLOS ({len(failures)}):")
        for f in failures[:20]:
            print("  -", f)
        return 1
    print("Todas las verificaciones pasaron.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
