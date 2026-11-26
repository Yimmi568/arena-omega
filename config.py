"""Configuración global de Arena Omega (Python puro: sin dependencia de Pygame)."""
import math

# --- Ventana y bucle principal ---------------------------------------------
FPS = 60
MAP_AREA_PX = 720            # área cuadrada reservada para el mapa
SIDE_PANEL_WIDTH = 350       # panel lateral derecho de telemetría
WINDOW_WIDTH = MAP_AREA_PX + SIDE_PANEL_WIDTH
WINDOW_HEIGHT = MAP_AREA_PX
WINDOW_TITLE = "Arena Omega - Fase 3"

# --- Tamaños de mapa y semillas --------------------------------------------
MAP_SIZES = {"pequeno": 15, "mediano": 25, "grande": 35}
MAP_LABELS = {"pequeno": "Pequeño", "mediano": "Mediano", "grande": "Grande"}
DEFAULT_MAP_SIZE = "mediano"
DEFAULT_SEED = 42
SEED_MAX = 99999

# --- Costos del grafo (no negativos) ---------------------------------------
COST_NORMAL = 1.0
COST_DIFFICULT = 3.0
COST_OBSTACLE = math.inf

# --- Generación procedural del terreno -------------------------------------
OBSTACLE_DENSITY = 0.13
DIFFICULT_DENSITY = 0.18
GENERATION_MAX_ATTEMPTS = 60

# --- Jugabilidad base --------------------------------------------------------
BASE_MOVE_DELAY_MS = 200     # retardo por casilla; se multiplica por el costo del terreno
ENERGY_STATION_VALUE = 25
CENTRAL_ZONE_VALUE = 100     # valor estratégico (no son puntos por segundo)
SECONDARY_ZONE_VALUE = 40

# --- Reglas de partida (Fase 3) ---------------------------------------------
MATCH_TIME_SECONDS = 120          # duración de la partida
SCORE_GOAL = 500                  # meta de puntos para ganar antes de tiempo
SCORE_TICK_SECONDS = 1.0          # cada cuántos segundos se otorgan puntos
POINTS_STATION = 2                # por tick, robot sobre una estación activa
POINTS_SECONDARY_ZONE = 2         # por tick, equipo que controla la zona secundaria
POINTS_CENTRAL_ZONE = 4           # por tick: el doble que lo demás
LAST_ROUND_SECONDS = 30           # "Última Ronda": últimos N segundos
LAST_ROUND_CENTRAL_MULTIPLIER = 2 # bonificación de la zona central en la Última Ronda

# --- Inteligencia artificial (Fase 3) ---------------------------------------
PERCEPTION_RADIUS = 10            # radio de percepción local (distancia Manhattan)
SIGHTING_TTL_MS = 2500            # vigencia de un avistamiento compartido por radio
DECISION_INTERVAL_MS = 4000       # revisión periódica estando en posición
MIN_REPLAN_GAP_MS = 1000          # separación mínima entre replanificaciones no forzadas
BLACKLIST_MS = 5000               # tiempo que se descarta una táctica sin ruta
MINIMAX_DEPTH = 4                 # plies: aliado, rival, aliado, rival
MINIMAX_PRUNING = True            # poda Alfa-Beta
MODEL_PLY_SECONDS = 8.0           # segundos que abarca cada ply del modelo simplificado
MODEL_SPEED_CELLS_PER_S = 1.5     # velocidad efectiva aproximada (incluye terreno difícil)
MODEL_HORIZON_SECONDS = 20.0      # horizonte de la función de evaluación
INTERCEPT_RANGE = 2               # distancia para considerar exitosa una intercepción
INTERCEPT_PUSH = 4                # celdas que se desplaza al rival interceptado
ROLE_SKILL_BONUS = 2.0            # Explorador: estaciones x2; Defensor: zonas x2
CENTRAL_MAX_ALLIES = 2            # coordinación: máx. aliados asignados a capturar la zona central

# --- Colores -----------------------------------------------------------------
COLOR_BG = (18, 20, 26)
COLOR_GRID = (52, 56, 68)
COLOR_NORMAL = (34, 38, 48)
COLOR_DIFFICULT = (118, 92, 54)
COLOR_OBSTACLE = (74, 76, 88)
COLOR_OBSTACLE_MARK = (110, 112, 126)
COLOR_COST_TEXT = (235, 220, 190)

COLOR_ZONE_CENTRAL = (255, 196, 40)
COLOR_ZONE_SECONDARY = (170, 110, 255)
COLOR_STATION_ON = (255, 235, 70)
COLOR_STATION_OFF = (110, 110, 120)

COLOR_CAPTAIN = (60, 140, 255)
COLOR_EXPLORER = (60, 220, 220)
COLOR_DEFENDER = (80, 210, 110)
COLOR_RIVAL = (240, 80, 80)
COLOR_AI_OUTLINE = (90, 255, 140)
COLOR_MANUAL_OUTLINE = (255, 255, 255)

COLOR_PANEL_BG = (24, 27, 35)
COLOR_PANEL_LINE = (60, 66, 84)
COLOR_TEXT = (225, 228, 238)
COLOR_TEXT_DIM = (140, 146, 164)
COLOR_ACCENT = (255, 196, 40)
COLOR_VICTORY = (90, 255, 140)
COLOR_DEFEAT = (255, 90, 90)
COLOR_DRAW = (255, 196, 40)
