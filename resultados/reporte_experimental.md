# Reporte experimental - Arena Omega

## 1. Entorno y parámetros

| Parámetro | Valor |
|---|---|
| Fecha | 2026-11-22 21:36:57 |
| Sistema operativo | Linux-6.14.0-37-generic-x86_64-with-glibc2.39 |
| Procesador | x86_64 |
| Arquitectura / núcleos lógicos | x86_64 / 12 |
| Python | CPython 3.12.3 |
| Semillas | [10, 20, 30, 40, 50] |
| Mapas | pequeno 15x15, mediano 25x25, grande 35x35 |
| Pares por escenario / repeticiones de tiempo | 20 / 5 |
| Profundidades Minimax | [2, 3, 4, 5, 6] |
| Modo | completo |
| Duración total del benchmark | 15.2 s |
| Módulo Pygame cargado | no (headless) |

## 2. Experimento 1 - Dijkstra vs A* (Manhattan)

3 tamaños x 5 semillas = 15 escenarios; hasta 20 pares origen-destino por escenario (distancia Manhattan >= max(4, N/2)). Tiempo = mediana de varias repeticiones con `time.perf_counter()`; memoria = pico de `tracemalloc` en una búsqueda.

| Mapa | Pares | Costo idéntico | Nodos Dijkstra (media ± σ) | Nodos A* (media ± σ) | Reducción de nodos | t Dijkstra (ms) | t A* (ms) | Aceleración | Mem. pico Dijkstra (KB) | Mem. pico A* (KB) |
|---|---|---|---|---|---|---|---|---|---|---|
| pequeno (15x15) | 100 | 100/100 | 115.7 ± 45.1 | 22.8 ± 18.0 | 80.3 % (±2.7 entre semillas) | 0.119 | 0.033 | x3.62 | 24.9 | 9.9 |
| mediano (25x25) | 100 | 100/100 | 337.6 ± 123.2 | 58.4 ± 51.7 | 82.7 % (±4.1 entre semillas) | 0.363 | 0.083 | x4.37 | 68.3 | 19.9 |
| grande (35x35) | 100 | 100/100 | 681.9 ± 215.3 | 101.0 ± 79.9 | 85.2 % (±2.2 entre semillas) | 0.764 | 0.149 | x5.14 | 119.0 | 33.3 |

Detalle por escenario (nodos expandidos promedio):

| Mapa | Semilla | Dijkstra | A* | Reducción |
|---|---|---|---|---|
| pequeno | 10 | 129.3 | 26.7 | 79.4 % |
| pequeno | 20 | 117.7 | 27.8 | 76.4 % |
| pequeno | 30 | 119.8 | 20.2 | 83.1 % |
| pequeno | 40 | 102.6 | 20.1 | 80.5 % |
| pequeno | 50 | 109.3 | 19.2 | 82.4 % |
| mediano | 10 | 352.9 | 43.6 | 87.6 % |
| mediano | 20 | 336.7 | 75.9 | 77.5 % |
| mediano | 30 | 311.9 | 54.1 | 82.7 % |
| mediano | 40 | 320.9 | 64.7 | 79.8 % |
| mediano | 50 | 365.4 | 53.7 | 85.3 % |
| grande | 10 | 682.8 | 84.2 | 87.7 % |
| grande | 20 | 648.6 | 95.1 | 85.3 % |
| grande | 30 | 730.8 | 130.2 | 82.2 % |
| grande | 40 | 658.6 | 104.2 | 84.2 % |
| grande | 50 | 688.7 | 91.0 | 86.8 % |

**Verificación de optimalidad:** costo idéntico en 300/300 búsquedas (y `Graph.path_cost(path)` coincide con el costo informado). A* expandió igual o menos nodos que Dijkstra en 300/300 pares.

## 3. Experimento 2 - Minimax con y sin poda Alfa-Beta

Estados tácticos de prueba: 4 variantes (`inicio`, `medio`, `ultima_ronda`, `meta_cercana`, esta última alcanza estados terminales dentro del árbol) x 15 escenarios = 60 estados por profundidad. Ramificación máxima b = 5.

| Prof. d | Prof. alcanzada | Estados sin poda | Crecimiento | Estados con poda | Reducción | t sin poda (ms) | t con poda (ms) | Misma acción y valor |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 | 28.1 | - | 17.5 | 37.8 % | 0.275 | 0.167 | 60/60 |
| 3 | 3 | 138.5 | x4.93 | 52.9 | 61.8 % | 1.300 | 0.494 | 60/60 |
| 4 | 4 | 642.8 | x4.64 | 155.7 | 75.8 % | 6.130 | 1.474 | 60/60 |
| 5 | 5 | 3164.5 | x4.92 | 464.7 | 85.3 % | 29.029 | 4.290 | 60/60 |
| 6 | 6 | 15193.1 | x4.80 | 1255.2 | 91.7 % | 124.908 | 11.450 | 60/60 |

**Verificación:** la poda eligió exactamente la misma acción y el mismo valor minimax en 300/300 comparaciones. El crecimiento de estados sin poda por nivel se aproxima a b (O(b^d)); la poda lo reduce sin alterar la decisión.

## 4. Experimento 3 - Aceptación de adaptación dinámica

Simulación headless (mapa mediano, Capitán en modo IA). Escenario **E**: se apaga la estación que un agente tenía como objetivo (`World.toggle_next_station`). Escenario **R**: los rivales cambian de Agresiva a Defensiva (`World.cycle_rival_strategy`).

| Escenario | Aserción | Semillas OK |
|---|---|---|
| E_estacion | afectados_cambian_objetivo | 5/5 |
| E_estacion | afectados_con_ruta_valida | 5/5 |
| E_estacion | afectados_recalculan_ruta | 5/5 |
| E_estacion | afectados_registran_plan_changes | 5/5 |
| E_estacion | estacion_desactivada | 5/5 |
| E_estacion | evento_percibido_por_todos | 5/5 |
| E_estacion | preparacion_hay_agente_con_objetivo_estacion | 5/5 |
| E_estacion | sin_repeticion_mecanica | 5/5 |
| R_estrategia | aliados_perciben_cambio | 5/5 |
| R_estrategia | aliados_replanifican | 5/5 |
| R_estrategia | estrategia_cambiada | 5/5 |
| R_estrategia | rivales_cambian_objetivo_y_tactica | 5/5 |
| R_estrategia | rivales_registran_plan_changes | 5/5 |
| R_estrategia | sin_repeticion_mecanica | 5/5 |

## 5. Conclusiones

1. **Optimalidad:** Dijkstra y A* obtuvieron el mismo costo en 300/300 búsquedas; la heurística Manhattan (admisible y consistente con costo mínimo de arista 1) no sacrifica optimalidad.
2. **Eficiencia de A*:** expandió en promedio 84.0 % menos nodos que Dijkstra en el conjunto total de pares; por tamaño: pequeno 80.3 %, mediano 82.7 %, grande 85.2 %. La reducción crece con el tamaño del mapa.
3. **Tiempo y memoria:** aceleración media de A* sobre Dijkstra por tamaño: pequeno x3.62, mediano x4.37, grande x5.14; el pico de memoria de Dijkstra es x2.51, x3.44, x3.57 veces el de A* (mismo orden de tamaños). Menos nodos expandidos implican menos entradas en g_score, padres, cerrados y montículo.
4. **Minimax:** la poda Alfa-Beta redujo los estados visitados sin cambiar nunca la decisión; la ventaja absoluta crece con la profundidad (O(b^d) sin poda frente a un árbol efectivo mucho menor).
5. **Adaptación dinámica:** ante E y R, la memoria de los agentes registra el evento, los agentes afectados replanifican con un nuevo objetivo y la ruta se recalcula; no se repiten entradas idénticas de plan.

**Limitaciones:** los tiempos dependen de la máquina y del intérprete (ver sección 1); la memoria medida es el pico de asignaciones de Python durante una búsqueda, no la RSS del proceso; los estados de Minimax son escenarios sintéticos, no trazas completas de partida.

## 6. Estado global

**Todas las verificaciones pasaron.**
