# Arena Omega

Videojuego 2D de vista cenital basado en **agentes autónomos** (Python + Pygame), desarrollado como proyecto universitario.
Dos equipos de robots disputan una arena con terreno de costos distintos: ganan puntos controlando **zonas** y recolectando
en **estaciones de energía**. Los robots navegan con **Dijkstra / A\*** sobre un grafo ponderado y toman decisiones tácticas
adversarias con **Minimax recursivo con poda Alfa-Beta**.

* **Aliados:** Capitán (controlable con teclado o delegable a la IA), Explorador y Defensor.
* **Rivales:** dos robots con estrategia intercambiable (Agresiva, Defensiva, Oportunista).
* **Reglas:** 120 s de partida, meta de 500 puntos, zona central con doble puntaje y bonificación "Última Ronda" (x2) en los últimos 30 s.

## Estructura del repositorio

```
arena_omega/
├── main.py              # bucle principal (Pygame): eventos, FPS, semillas, reinicio con F5
├── benchmark.py         # experimentación automatizada headless (solo librería estándar)
├── config.py            # constantes, colores, tamaños de mapa, reglas de partida y parámetros de IA
├── requirements.txt     # pygame
├── README.md
├── core/                # lógica pura: NO importa Pygame
│   ├── graph.py         # grafo ponderado G = (V, E, w) con lista de adyacencia
│   ├── pathfinding.py   # Dijkstra y A* (heapq), SearchResult
│   ├── ai_agent.py      # ciclo del agente, AgentMemory, TeamBoard, SimplifiedGameState, minimax
│   ├── entities.py      # Robots (Capitán, Explorador, Defensor, Rival), EnergyStation, ControlZone
│   └── world.py         # composición del mundo, puntuación, temporizador, Victoria/Derrota
├── ui/
│   └── renderer.py      # render cenital, rutas, panel lateral de 350 px, overlay final
└── resultados/          # generado por benchmark.py
    ├── experimentos.csv
    └── reporte_experimental.md
```

## Instalación y ejecución

Requiere **Python 3.9 o superior**.

```bash
cd arena_omega
python -m venv venv
# Windows:      venv\Scripts\activate
# Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt

python main.py                           # juego (mapa mediano, semilla 42)
python main.py --size grande --seed 7    # opciones: --size pequeno|mediano|grande, --seed N
python benchmark.py                      # experimentos completos (~20-60 s según el equipo)
python benchmark.py --quick              # corrida rápida de verificación
```

`benchmark.py` **no requiere Pygame ni abre ventanas** y usa únicamente la librería estándar
(`csv`, `tracemalloc`, `time`, `platform`, `statistics`, `pathlib`). Genera `resultados/experimentos.csv`
(datos crudos) y `resultados/reporte_experimental.md` (resumen tabulado con conclusiones). Termina con código de salida 1 si alguna verificación falla.

### Controles

| Tecla | Acción |
|---|---|
| WASD / Flechas | Mover al Capitán (modo manual) |
| SPACE | Capitán manual / IA |
| **E** | Desactivar una estación de energía (si ya no quedan, las reactiva) |
| **R** | Cambiar la estrategia del equipo rival |
| TAB | Alternar algoritmo de navegación A\* / Dijkstra |
| M o clic en un robot | Inspeccionar agente en la telemetría |
| F5 | Reiniciar la partida (misma semilla y mapa) |
| 1 / 2 / 3 | Mapa pequeño / mediano / grande |
| N | Nueva semilla aleatoria |
| C | Mostrar todos los costos de terreno |
| ESC | Salir |

## Arquitectura de agentes

Cada robot autónomo ejecuta en **cada fotograma** el ciclo implementado en `AgentController.tick` (`core/ai_agent.py`):

```
Percepción → Memoria → Planificación → Decisión → Ejecución → Evaluación
 perceive    update_memory    plan        decide     execute     evaluate
```

| Etapa | Qué hace |
|---|---|
| **Percepción** | Percepción *local*: enemigos dentro de `PERCEPTION_RADIUS` (distancia Manhattan), posición de aliados (por radio), estado de las estaciones y ocupación de zonas. El estado de estaciones y la táctica rival llegan como señales públicas de la arena, por lo que `E` y `R` se perciben en el siguiente fotograma. |
| **Memoria** | `AgentMemory`: historial de eventos (estación apagada, cambio de táctica rival, zona disputada, Última Ronda), último objetivo y táctica, resultados y `plan_changes: list[str]` (cambios de plan, visibles en el panel). |
| **Planificación** | Decide *si* hay que replanificar (evento relevante, objetivo cumplido, sin ruta, bloqueo, revisión periódica) y construye el `SimplifiedGameState` del problema adversario. Respeta una separación mínima entre replanificaciones no forzadas. |
| **Decisión** | Aliados: `minimax` con poda Alfa-Beta sobre el estado simplificado. Rivales: táctica según su estrategia. |
| **Ejecución** | Fija el objetivo y calcula la ruta con A\* o Dijkstra (`World.plan_route`), ejecutando también el otro algoritmo sobre el mismo problema para la comparativa en vivo. |
| **Evaluación** | Comprueba el resultado (ruta hallada, llegada, contacto) y descarta temporalmente tácticas sin ruta (lista negra con caducidad). |

**Comunicación multiagente (`TeamBoard`).** Cada equipo tiene una pizarra de radio: cuando un robot ve a un enemigo, publica el avistamiento
(posición y marca de tiempo) y los compañeros lo leen mientras no supere `SIGHTING_TTL_MS`. La **coordinación** evita conflictos:
dos aliados nunca reclaman la misma estación ni la misma celda de una zona, y como máximo `CENTRAL_MAX_ALLIES` aliados se asignan a capturar la zona central.

**Táctica Minimax.** Acciones: `CAPTURAR_CENTRAL`, `CAPTURAR_SECUNDARIA`, `RECOLECTAR_ENERGIA`, `DEFENDER_ZONA`, `INTERCEPTAR_RIVAL`.
El Explorador rinde más en estaciones y el Defensor en zonas (`ROLE_SKILL_BONUS`), lo que produce comportamientos distintos sin código especial por rol.

## Modelo del grafo

El mapa es un grafo dirigido y ponderado **G = (V, E, w)**:

* **V** = { (x, y) : 0 ≤ x < W, 0 ≤ y < H } (cada casilla es un vértice; |V| = W·H).
* **E** = { (u, v) : |u<sub>x</sub> − v<sub>x</sub>| + |u<sub>y</sub> − v<sub>y</sub>| = 1 } (vecindad ortogonal de 4 direcciones; |E| ≤ 4|V|).
* **w**(u, v) = c(v), el costo de *entrar* a la casilla v, con c : V → {1, 3, ∞}:
  suelo normal = 1, terreno difícil = 3, obstáculo = ∞ (`math.inf`).

Todos los pesos son **no negativos** (condición necesaria para la corrección de Dijkstra). Las aristas de peso ∞ no son transitables:
`Graph.neighbors()` solo devuelve aristas de peso finito, mientras `Graph.adjacent()` devuelve todas. La implementación es una lista de adyacencia
(`dict[nodo] -> list[(vecino, peso)]`) más una matriz de costos; es Python puro (sin NetworkX).

## Heurística Manhattan: admisibilidad y consistencia

Sea la meta *g* y h(n) = |n<sub>x</sub> − g<sub>x</sub>| + |n<sub>y</sub> − g<sub>y</sub>|. Hipótesis: movimiento ortogonal y **w(u, v) ≥ 1** para toda arista transitable
(el costo mínimo de paso es 1).

**Admisibilidad: h(n) ≤ h\*(n)**, con h\*(n) el costo del camino óptimo de n a g.
Un paso ortogonal cambia |Δx| + |Δy| en exactamente 1, de modo que cualquier camino de n a g tiene al menos h(n) aristas.
Como cada arista cuesta al menos 1, el costo de ese camino es ≥ h(n). En particular h\*(n) ≥ h(n): h nunca sobreestima.

**Consistencia: h(u) ≤ w(u, v) + h(v) para toda arista (u, v), y h(g) = 0.**
Un paso ortogonal de u a v cambia la distancia Manhattan en ±1, por lo que h(u) ≤ h(v) + 1. Como w(u, v) ≥ 1:
h(u) ≤ h(v) + 1 ≤ h(v) + w(u, v). ∎

**Consecuencias.** (i) f = g + h es **no decreciente** a lo largo de cualquier camino:
f(v) = g(u) + w(u, v) + h(v) ≥ g(u) + h(u) = f(u). (ii) Cada nodo se expande **una sola vez** con su g óptimo (por eso basta un conjunto cerrado).
(iii) La consistencia implica admisibilidad, y A\* devuelve un camino de **costo mínimo**, idéntico al de Dijkstra.
Dijkstra es el caso h ≡ 0, trivialmente admisible y consistente. Esta propiedad se verifica empíricamente en `benchmark.py` (Experimento 1).

## Análisis de complejidad

Sean V = |V| y E = |E| (en la cuadrícula E ≤ 4V).

### Dijkstra y A\* con montículo binario (`heapq`)

* **Tiempo: O((V + E) log V).** Cada nodo se expande una vez y cada arista se relaja una vez. Cada relajación exitosa hace un `heappush` (como mucho E empujes).
  Las entradas obsoletas se descartan al extraerlas (eliminación perezosa). Cada operación del montículo cuesta O(log E) = O(log V), porque E ≤ 4V ⇒ log E ≤ 2 log V.
* **Espacio: O(V)**: `g_score`, `parent`, conjunto cerrado y montículo (≤ E = O(V) entradas).
* **A\*:** misma cota en el peor caso, con h(n) en O(1). Con una heurística consistente expande solo nodos con f(n) ≤ C\*, normalmente un subconjunto pequeño de los que expande Dijkstra (g(n) ≤ C\*).

### Minimax recursivo con poda Alfa-Beta (`minimax` en `core/ai_agent.py`)

* **Caso base explícito:** `depth >= max_depth`, estado terminal (alguien alcanzó la meta o se agotó el tiempo) o ausencia de acciones legales. Devuelve `state.evaluate()` y la acción que produjo el estado.
* **Terminación:** cada llamada recursiva incrementa `depth` en 1 y el caso base se cumple al llegar a `max_depth`; la recursión tiene como máximo `max_depth + 1` niveles, así que **nunca es infinita**.
* **Tiempo: O(b^d)**, con b ≤ 5 acciones por nodo y d = `max_depth`. Con poda Alfa-Beta y buen orden de movimientos, O(b^(d/2)) en el mejor caso; en el peor caso la poda no ayuda y sigue siendo O(b^d).
* **Espacio de pila: O(d)**: cada nivel guarda un estado hijo (de tamaño constante) y sus cotas α y β.

## Experimentación (numeral 7 de la guía)

`benchmark.py` registra el entorno (`platform`, procesador, versión de Python), las semillas `[10, 20, 30, 40, 50]` y ejecuta:

1. **Dijkstra vs A\*** en 3 tamaños × 5 semillas = 15 escenarios, con 20 pares origen-destino cada uno (300 búsquedas por algoritmo). Mide costo (verificando que sea idéntico), nodos expandidos, tiempo (`time.perf_counter()`) y pico de memoria (`tracemalloc`).
2. **Minimax con y sin poda** sobre 60 estados tácticos de prueba y profundidades 2 a 6: estados visitados, profundidad alcanzada, tiempo y verificación de que ambas variantes eligen la misma acción y el mismo valor.
3. **Adaptación dinámica (aceptación):** simulación headless donde se apaga la estación objetivo de un agente (`toggle_next_station`) y se cambia la estrategia rival (`cycle_rival_strategy`), con aserciones sobre `AgentMemory.plan_changes`, eventos percibidos, objetivos y rutas, y ausencia de repetición mecánica de planes.

Resultados de referencia de una corrida (los valores exactos de tiempo dependen del equipo; ver `resultados/reporte_experimental.md`):

| Medida | Resultado |
|---|---|
| Costo de Dijkstra = costo de A\* | 300/300 búsquedas |
| Reducción de nodos de A\* vs Dijkstra | 80 % (15x15), 83 % (25x25), 85 % (35x35) |
| Minimax profundidad 4: estados sin poda → con poda | ≈ 643 → ≈ 156 (−76 %) |
| Minimax profundidad 6: estados sin poda → con poda | ≈ 15 193 → ≈ 1 255 (−92 %) |
| Misma acción óptima con y sin poda | 300/300 comparaciones |
| Aserciones de adaptación dinámica (E y R) | todas OK en las 5 semillas |

## Decisiones de diseño y limitaciones

* Minimax opera sobre un **modelo simplificado** (posiciones aproximadas, un oponente representativo, plies de 8 s); no es una simulación exacta del juego. Por eso se usa para decisiones tácticas y A\*/Dijkstra para la ruta concreta.
* Los rivales deciden por estrategia (sin Minimax): su comportamiento es el "adversario configurable" que el usuario cambia con `R`.
* Un aliado puede **confirmar** la misma táctica tras un evento (se registra la replanificación, pero no se duplica el cambio de plan).
* La generación del terreno es reproducible con `random.seed(SEED)` y garantiza que zonas, estaciones y puntos de aparición sean mutuamente alcanzables.
* La memoria que mide el benchmark es el pico de asignaciones de Python (`tracemalloc`) durante una búsqueda, no la memoria total del proceso.
