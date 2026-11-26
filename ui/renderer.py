"""Renderizado 2D cenital con Pygame. Solo dibuja; no modifica el estado del mundo."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import pygame

import config
from core.entities import Robot, RobotRole, Team
from core.pathfinding import ALG_ASTAR, ALG_DIJKSTRA
from core.world import DERROTA, EMPATE, VICTORIA, World

Color = Tuple[int, int, int]

# rol -> (color, forma, letra)
ROBOT_STYLE = {
    RobotRole.CAPITAN: (config.COLOR_CAPTAIN, "circle", "C"),
    RobotRole.EXPLORADOR: (config.COLOR_EXPLORER, "triangle", "E"),
    RobotRole.DEFENSOR: (config.COLOR_DEFENDER, "square", "D"),
    RobotRole.RIVAL: (config.COLOR_RIVAL, "hexagon", "R"),
}
PATH_COLORS = {
    RobotRole.CAPITAN: (120, 180, 255),
    RobotRole.EXPLORADOR: (120, 240, 240),
    RobotRole.DEFENSOR: (130, 235, 160),
    RobotRole.RIVAL: (255, 130, 130),
}


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.SysFont("dejavusans,segoeui,arial,liberationsans", size, bold=bold)


def _regular_polygon(center: Tuple[float, float], radius: float, sides: int, rotation: float) -> List[Tuple[float, float]]:
    return [(center[0] + radius * math.cos(rotation + 2 * math.pi * i / sides),
             center[1] + radius * math.sin(rotation + 2 * math.pi * i / sides)) for i in range(sides)]


class Renderer:
    def __init__(self, screen: pygame.Surface) -> None:
        self.screen = screen
        self.show_all_costs = False
        self.f_title = _font(26, True)
        self.f_head = _font(15, True)
        self.f_body = _font(14)
        self.f_small = _font(11, True)
        self.f_tele = _font(13)
        self.f_ctl = _font(12)
        self.f_score = _font(21, True)
        self.f_big = _font(58, True)

    # ------------------------------------------------------------------ layout
    def _layout(self, world: World) -> Tuple[int, int, int]:
        tile = config.MAP_AREA_PX // world.size
        map_px = tile * world.size
        ox = (config.MAP_AREA_PX - map_px) // 2
        oy = (config.WINDOW_HEIGHT - map_px) // 2
        return tile, ox, oy

    def toggle_costs(self) -> None:
        self.show_all_costs = not self.show_all_costs

    def robot_at(self, world: World, pos: Tuple[int, int]) -> Optional[Robot]:
        """Robot situado bajo el píxel `pos` (para inspeccionar con clic), o None."""
        tile, ox, oy = self._layout(world)
        cell = ((pos[0] - ox) // tile, (pos[1] - oy) // tile)
        for robot in world.robots:
            if robot.position == cell:
                return robot
        return None

    # -------------------------------------------------------------------- draw
    def draw(self, world: World, fps: float) -> None:
        self.screen.fill(config.COLOR_BG)
        tile, ox, oy = self._layout(world)
        self._draw_terrain(world, tile, ox, oy)
        self._draw_zones(world, tile, ox, oy)
        self._draw_stations(world, tile, ox, oy)
        self._draw_paths(world, tile, ox, oy)
        self._draw_robots(world, tile, ox, oy)
        self._draw_side_panel(world, fps)
        if world.finished:
            self._draw_overlay(world)

    def _rect(self, node: Tuple[int, int], tile: int, ox: int, oy: int) -> pygame.Rect:
        return pygame.Rect(ox + node[0] * tile, oy + node[1] * tile, tile, tile)

    def _draw_terrain(self, world: World, tile: int, ox: int, oy: int) -> None:
        g = world.graph
        show_text = tile >= 20
        for node in g.nodes():
            rect = self._rect(node, tile, ox, oy)
            cost = g.cost(node)
            if not math.isfinite(cost):
                pygame.draw.rect(self.screen, config.COLOR_OBSTACLE, rect)
                m = max(3, tile // 5)
                pygame.draw.line(self.screen, config.COLOR_OBSTACLE_MARK, (rect.left + m, rect.top + m), (rect.right - m, rect.bottom - m), 2)
                pygame.draw.line(self.screen, config.COLOR_OBSTACLE_MARK, (rect.right - m, rect.top + m), (rect.left + m, rect.bottom - m), 2)
            else:
                color = config.COLOR_DIFFICULT if cost > config.COST_NORMAL else config.COLOR_NORMAL
                pygame.draw.rect(self.screen, color, rect)
                if show_text and (cost > config.COST_NORMAL or self.show_all_costs):
                    label = self.f_small.render(str(int(cost)), True, config.COLOR_COST_TEXT)
                    self.screen.blit(label, (rect.left + 3, rect.top + 2))
            pygame.draw.rect(self.screen, config.COLOR_GRID, rect, 1)

    def _draw_zones(self, world: World, tile: int, ox: int, oy: int) -> None:
        overlay = pygame.Surface((tile, tile), pygame.SRCALPHA)
        for zone in world.zones:
            base = config.COLOR_ZONE_CENTRAL if zone.is_central else config.COLOR_ZONE_SECONDARY
            overlay.fill((*base, 60))
            for node in zone.cells():
                if world.graph.in_bounds(node):
                    self.screen.blit(overlay, self._rect(node, tile, ox, oy).topleft)
            r = zone.radius
            outline = pygame.Rect(ox + (zone.center[0] - r) * tile, oy + (zone.center[1] - r) * tile,
                                  (2 * r + 1) * tile, (2 * r + 1) * tile)
            pygame.draw.rect(self.screen, base, outline, 3 if zone.is_central else 2)

    def _draw_stations(self, world: World, tile: int, ox: int, oy: int) -> None:
        for s in world.stations:
            rect = self._rect(s.position, tile, ox, oy)
            pts = _regular_polygon(rect.center, tile * 0.38, 4, math.pi / 2)
            if s.active:
                pygame.draw.polygon(self.screen, config.COLOR_STATION_ON, pts)
                pygame.draw.polygon(self.screen, (255, 255, 255), pts, 2)
            else:
                pygame.draw.polygon(self.screen, config.COLOR_STATION_OFF, pts, 2)
                pygame.draw.line(self.screen, config.COLOR_STATION_OFF, pts[0], pts[2], 2)
                pygame.draw.line(self.screen, config.COLOR_STATION_OFF, pts[1], pts[3], 2)

    def _draw_paths(self, world: World, tile: int, ox: int, oy: int) -> None:
        """Rutas calculadas: líneas conectadas, un color suave por rol; más gruesa la inspeccionada."""
        for robot in world.robots:
            if len(robot.path) < 2:
                continue
            color = PATH_COLORS[robot.role]
            width = 5 if robot is world.inspected else 3
            pts = [self._rect(n, tile, ox, oy).center for n in robot.path]
            pygame.draw.lines(self.screen, color, False, pts, width)
            pygame.draw.circle(self.screen, color, pts[-1], max(4, tile // 5))
        goal = world.inspected.goal
        if goal is not None:                              # marca del objetivo inspeccionado
            rect = self._rect(goal, tile, ox, oy)
            pygame.draw.circle(self.screen, PATH_COLORS[world.inspected.role], rect.center, int(tile * 0.46), 2)

    def _draw_robot_shape(self, surface: pygame.Surface, center: Tuple[int, int], size: float,
                          role: RobotRole, outline: Color, letter: bool = True) -> None:
        color, shape, text = ROBOT_STYLE[role]
        if shape == "circle":
            pygame.draw.circle(surface, color, center, int(size))
            pygame.draw.circle(surface, outline, center, int(size), 2)
        elif shape == "triangle":
            pts = _regular_polygon(center, size * 1.1, 3, -math.pi / 2)
            pygame.draw.polygon(surface, color, pts)
            pygame.draw.polygon(surface, outline, pts, 2)
        elif shape == "square":
            rect = pygame.Rect(0, 0, size * 1.7, size * 1.7)
            rect.center = center
            pygame.draw.rect(surface, color, rect)
            pygame.draw.rect(surface, outline, rect, 2)
        else:
            pts = _regular_polygon(center, size * 1.05, 6, 0)
            pygame.draw.polygon(surface, color, pts)
            pygame.draw.polygon(surface, outline, pts, 2)
        if letter:
            label = self.f_small.render(text, True, (10, 10, 14))
            surface.blit(label, label.get_rect(center=center))

    def _draw_robots(self, world: World, tile: int, ox: int, oy: int) -> None:
        for robot in world.robots:
            rect = self._rect(robot.position, tile, ox, oy)
            outline = config.COLOR_AI_OUTLINE if robot.ai_controlled else config.COLOR_MANUAL_OUTLINE
            if robot.role == RobotRole.RIVAL:
                outline = (255, 200, 200)
            if robot is world.inspected:                  # anillo de inspección
                pygame.draw.circle(self.screen, config.COLOR_ACCENT, rect.center, int(tile * 0.5), 2)
            self._draw_robot_shape(self.screen, rect.center, tile * 0.34, robot.role, outline, tile >= 20)

    # ------------------------------------------------------------- panel lateral
    def _fit(self, s: str, font: pygame.font.Font, max_w: int) -> str:
        if font.size(s)[0] <= max_w:
            return s
        while s and font.size(s + "…")[0] > max_w:
            s = s[:-1]
        return s + "…"

    def _wrap(self, s: str, font: pygame.font.Font, width: int, max_lines: int) -> List[str]:
        words, lines, cur = s.split(" "), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if font.size(trial)[0] <= width or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = self._fit(lines[-1] + "…", font, width)
        return [self._fit(l, font, width) for l in lines]

    def _draw_side_panel(self, world: World, fps: float) -> None:
        x0 = config.MAP_AREA_PX
        w = config.SIDE_PANEL_WIDTH
        pygame.draw.rect(self.screen, config.COLOR_PANEL_BG, (x0, 0, w, config.WINDOW_HEIGHT))
        pygame.draw.line(self.screen, config.COLOR_PANEL_LINE, (x0, 0), (x0, config.WINDOW_HEIGHT), 2)
        px, right = x0 + 18, x0 + w - 18
        y = 10

        def text(s: str, font: pygame.font.Font, color: Color, ypos: int, xpos: int = px) -> int:
            self.screen.blit(font.render(s, True, color), (xpos, ypos))
            return ypos + font.get_linesize() + 1

        def header(s: str, ypos: int) -> int:
            ypos = text(s, self.f_head, config.COLOR_ACCENT, ypos + 4)
            pygame.draw.line(self.screen, config.COLOR_PANEL_LINE, (px, ypos), (right, ypos), 1)
            return ypos + 3

        y = text("ARENA OMEGA", self.f_title, config.COLOR_TEXT, y)

        # ---- marcador, meta y tiempo ----
        y = header("MARCADOR", y)
        a, v = world.scores[Team.ALIADO], world.scores[Team.RIVAL]
        self.screen.blit(self.f_score.render(f"ALIADOS {a}", True, config.COLOR_CAPTAIN), (px, y))
        rs = self.f_score.render(f"{v} RIVALES", True, config.COLOR_RIVAL)
        self.screen.blit(rs, (right - rs.get_width(), y))
        y += self.f_score.get_linesize() + 2
        for score, color in ((a, config.COLOR_CAPTAIN), (v, config.COLOR_RIVAL)):
            pygame.draw.rect(self.screen, (40, 44, 58), (px, y, right - px, 6))
            frac = min(1.0, score / config.SCORE_GOAL)
            pygame.draw.rect(self.screen, color, (px, y, int((right - px) * frac), 6))
            y += 9
        secs = int(math.ceil(world.time_left_s))
        last = world.is_last_round and not world.finished
        y = text(f"Meta: {config.SCORE_GOAL} pts   ·   Tiempo: {secs // 60:02d}:{secs % 60:02d}",
                 self.f_body, config.COLOR_TEXT, y + 1)
        if last:
            y = text(f"¡ÚLTIMA RONDA! Zona Central x{config.LAST_ROUND_CENTRAL_MULTIPLIER}", self.f_body,
                     config.COLOR_ACCENT, y)

        # ---- estado ----
        y = header("ESTADO", y)
        y = text(f"Mapa {config.MAP_LABELS[world.size_key]} {world.size}x{world.size} · Semilla {world.seed} · {fps:4.0f} FPS",
                 self.f_ctl, config.COLOR_TEXT, y)
        mode = "IA" if world.captain.ai_controlled else "Manual"
        y = text(f"Capitán: {mode} · Navegación: {world.algorithm} · Rival: {world.rival_strategy.value}",
                 self.f_ctl, config.COLOR_TEXT, y)
        y = text(f"Estaciones {len(world.active_stations())}/{len(world.stations)} · "
                 + self._fit(world.last_event, self.f_ctl, w - 150), self.f_ctl, config.COLOR_TEXT_DIM, y)

        # ---- leyenda (3 columnas) ----
        y += 3
        items = [("robot", RobotRole.CAPITAN, "Capitán"), ("robot", RobotRole.EXPLORADOR, "Explorador"),
                 ("robot", RobotRole.DEFENSOR, "Defensor"), ("robot", RobotRole.RIVAL, "Rival"),
                 ("station", None, "Estación"), ("zone", None, "Zona")]
        for i, (kind, role, label) in enumerate(items):
            cx, cy = px + (i % 3) * 105, y + (i // 3) * 19
            if kind == "robot":
                self._draw_robot_shape(self.screen, (cx + 9, cy + 9), 7, role, config.COLOR_MANUAL_OUTLINE, False)
            elif kind == "station":
                pygame.draw.polygon(self.screen, config.COLOR_STATION_ON, _regular_polygon((cx + 9, cy + 9), 8, 4, math.pi / 2))
            else:
                pygame.draw.rect(self.screen, config.COLOR_ZONE_CENTRAL, (cx + 2, cy + 2, 14, 14), 2)
            self.screen.blit(self.f_ctl.render(label, True, config.COLOR_TEXT), (cx + 22, cy + 1))
        y += 2 * 19 + 1

        # ---- controles ----
        y = header("CONTROLES", y)
        for line in ("WASD/Flechas: mover · SPACE: Capitán IA/manual",
                     "E: desactivar estación · R: táctica rival",
                     "TAB: A*/Dijkstra · M: inspeccionar agente",
                     "F5: reiniciar · N: semilla · 1/2/3: mapa",
                     "Clic en robot: inspeccionar · C: costos · ESC"):
            y = text(line, self.f_ctl, config.COLOR_TEXT_DIM, y)

        y = header("TELEMETRÍA", y)
        self._draw_telemetry(world, px, y, w)

    def _draw_telemetry(self, world: World, px: int, y: int, w: int) -> None:
        box = pygame.Rect(px, y + 2, w - 36, config.WINDOW_HEIGHT - y - 10)
        pygame.draw.rect(self.screen, (18, 20, 27), box)
        pygame.draw.rect(self.screen, config.COLOR_PANEL_LINE, box, 1)
        robot = world.inspected
        ctrl = world.controllers[robot]
        mem, pc, dec = ctrl.memory, ctrl.last_percept, ctrl.last_decision
        ls, ref = robot.last_search, robot.reference_search
        ix, iy, lh = box.left + 8, box.top + 4, 15
        max_w = box.width - 16
        f = self.f_tele

        def kv(label: str, value: str, color: Color = config.COLOR_TEXT, lines: int = 1) -> None:
            nonlocal iy
            lab = f.render(label + " ", True, config.COLOR_TEXT_DIM)
            self.screen.blit(lab, (ix, iy))
            parts = self._wrap(value, f, max_w - lab.get_width(), lines)
            for k, part in enumerate(parts):
                self.screen.blit(f.render(part, True, color), (ix + lab.get_width(), iy))
                iy += lh

        def sep() -> None:
            nonlocal iy
            pygame.draw.line(self.screen, config.COLOR_PANEL_LINE, (ix, iy + 2), (box.right - 8, iy + 2), 1)
            iy += 6

        kv("Agente:", f"{robot.name} ({robot.team.value})", PATH_COLORS[robot.role])
        kv("Estado:", robot.status)
        goal = f" {robot.goal}" if robot.goal is not None else ""
        kv("Objetivo:", f"{robot.goal_label}{goal}", lines=2)
        sep()
        kv("Percepción:", pc.summary() if pc else "(agente manual: sin ciclo de IA)", lines=2)
        kv("Plan:", mem.last_plan_change, lines=3)
        if dec is not None and dec.used_minimax and dec.stats is not None:
            st = dec.stats
            kv("Minimax:", f"{dec.action} (valor {dec.value:.1f})", config.COLOR_ACCENT)
            kv("", f"prof. {st.depth_reached}/{st.max_depth} · {st.nodes_evaluated} estados · "
                   f"{st.pruned_branches} podas · {st.elapsed_ms:.2f} ms", config.COLOR_TEXT_DIM, lines=2)
        elif dec is not None:
            kv("Táctica:", f"{dec.action} (por estrategia, sin Minimax)", config.COLOR_ACCENT, lines=2)
        else:
            kv("Táctica:", "—", config.COLOR_TEXT_DIM)
        sep()
        if ls is None:
            kv("Navegación:", "sin búsquedas registradas", config.COLOR_TEXT_DIM)
            return
        kv("Algoritmo:", f"{ls.algorithm} · Heurística: {ls.heuristic}")
        kv("Costo:", f"{ls.cost:.1f}" if ls.found else "sin ruta")
        kv("Nodos expandidos:", f"{ls.nodes_expanded} · Tiempo: {ls.elapsed_ms:.3f} ms")
        if ref is not None:
            kv(f"vs {ref.algorithm}:", f"{ref.nodes_expanded} nodos · {ref.elapsed_ms:.3f} ms · costo {ref.cost:.1f}",
               config.COLOR_TEXT_DIM)
            a = next((x for x in (ls, ref) if x.algorithm == ALG_ASTAR), None)
            d = next((x for x in (ls, ref) if x.algorithm == ALG_DIJKSTRA), None)
            if a and d and a.found and d.found and d.nodes_expanded:
                saved = 100.0 * (1.0 - a.nodes_expanded / d.nodes_expanded)
                same = abs(a.cost - d.cost) < 1e-9
                kv("Resultado:", f"A* -{saved:.0f}% nodos · costo {'igual' if same else 'DISTINTO'}",
                   config.COLOR_AI_OUTLINE if same else config.COLOR_RIVAL)

    # ------------------------------------------------------------------ overlay
    def _draw_overlay(self, world: World) -> None:
        shade = pygame.Surface((config.WINDOW_WIDTH, config.WINDOW_HEIGHT), pygame.SRCALPHA)
        shade.fill((6, 8, 14, 190))
        self.screen.blit(shade, (0, 0))
        color = {VICTORIA: config.COLOR_VICTORY, DERROTA: config.COLOR_DEFEAT}.get(world.outcome, config.COLOR_DRAW)
        card = pygame.Rect(0, 0, 540, 380)
        card.center = (config.MAP_AREA_PX // 2, config.WINDOW_HEIGHT // 2)
        pygame.draw.rect(self.screen, (22, 25, 34), card, border_radius=14)
        pygame.draw.rect(self.screen, color, card, 3, border_radius=14)

        def center(s: str, font: pygame.font.Font, col: Color, y: int) -> int:
            surf = font.render(s, True, col)
            self.screen.blit(surf, surf.get_rect(center=(card.centerx, y)))
            return y + font.get_linesize() + 4

        y = center(world.outcome or "", self.f_big, color, card.top + 52)
        y = center(world.outcome_reason, self.f_body, config.COLOR_TEXT, y + 4)
        a, v = world.scores[Team.ALIADO], world.scores[Team.RIVAL]
        y = center(f"Marcador final:  Aliados {a}  -  {v}  Rivales", self.f_head, config.COLOR_TEXT, y + 10)
        mins, secs = divmod(int(world.elapsed_ms / 1000), 60)
        y = center(f"Tiempo jugado: {mins:02d}:{secs:02d}   ·   Semilla {world.seed}", self.f_body, config.COLOR_TEXT_DIM, y)
        y += 8
        for team, col, name in ((Team.ALIADO, config.COLOR_CAPTAIN, "Aliados"), (Team.RIVAL, config.COLOR_RIVAL, "Rivales")):
            b = world.breakdown[team]
            y = center(f"{name}: zona central {b['central']} · secundaria {b['secundaria']} · energía {b['energia']}",
                       self.f_body, col, y)
        y = center(f"Rival: estrategia {world.rival_strategy.value} · Navegación: {world.algorithm}",
                   self.f_body, config.COLOR_TEXT_DIM, y + 4)
        center("F5: reiniciar partida   ·   ESC: salir", self.f_head, config.COLOR_ACCENT, card.bottom - 30)
