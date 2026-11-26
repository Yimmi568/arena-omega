"""Arena Omega - Fase 3: bucle principal, eventos, FPS, semillas, navegación e IA."""
import argparse
import random
import sys

import pygame

import config
from core.world import World
from ui.renderer import Renderer


def new_world(size_key: str, seed: int) -> World:
    random.seed(seed)                      # generación reproducible
    return World(size_key, seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arena Omega - Fase 3")
    parser.add_argument("--size", choices=list(config.MAP_SIZES), default=config.DEFAULT_MAP_SIZE)
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    return parser.parse_args()


def read_direction(keys) -> tuple:
    dx = dy = 0
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        dy = -1
    elif keys[pygame.K_s] or keys[pygame.K_DOWN]:
        dy = 1
    elif keys[pygame.K_a] or keys[pygame.K_LEFT]:
        dx = -1
    elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        dx = 1
    return dx, dy


def main() -> int:
    args = parse_args()
    pygame.init()
    pygame.display.set_caption(config.WINDOW_TITLE)
    screen = pygame.display.set_mode((config.WINDOW_WIDTH, config.WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    renderer = Renderer(screen)

    size_key, seed = args.size, args.seed
    world = new_world(size_key, seed)
    size_by_key = {pygame.K_1: "pequeno", pygame.K_2: "mediano", pygame.K_3: "grande"}

    running = True
    while running:
        clock.tick(config.FPS)
        now = pygame.time.get_ticks()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                robot = renderer.robot_at(world, event.pos)
                if robot is not None:
                    world.inspect(robot)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_e:
                    world.toggle_next_station()       # replanifica a todos los agentes
                elif event.key == pygame.K_r:
                    world.cycle_rival_strategy()      # replanifica a todos los agentes
                elif event.key == pygame.K_TAB:
                    world.toggle_algorithm()          # A* <-> Dijkstra
                elif event.key == pygame.K_m:
                    world.cycle_inspected()
                elif event.key == pygame.K_SPACE:
                    world.toggle_captain_ai()
                elif event.key == pygame.K_F5:
                    world = new_world(size_key, seed)     # reinicia la partida (misma semilla y mapa)
                elif event.key == pygame.K_c:
                    renderer.toggle_costs()
                elif event.key in size_by_key:
                    size_key = size_by_key[event.key]
                    world = new_world(size_key, seed)
                elif event.key == pygame.K_n:
                    seed = random.SystemRandom().randint(0, config.SEED_MAX)
                    world = new_world(size_key, seed)

        dx, dy = read_direction(pygame.key.get_pressed())
        if dx or dy:
            world.move_captain(dx, dy, now)
        world.update(now)

        renderer.draw(world, clock.get_fps())
        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
