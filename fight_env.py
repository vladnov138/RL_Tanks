import gymnasium as gym
from gymnasium import spaces
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from enum import IntEnum
import os
from itertools import islice

class ACTION(IntEnum):
    """Actions available in the Tank battle grid environment."""
    LEFT = 0
    RIGHT = 1
    TOP = 2
    DOWN = 3
    SHOT = 4

class Direction(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

class Cell(IntEnum):
    UNKNOWN = 0
    EMPTY = 1
    OBSTACLE = 2
    ENEMY = 3

MOVE_DIRECTIONS = {
    ACTION.LEFT: Direction.LEFT,
    ACTION.RIGHT: Direction.RIGHT,
    ACTION.TOP: Direction.UP,
    ACTION.DOWN: Direction.DOWN
}

DIRECTION_OFFSETS = {
    Direction.UP: (-1, 0),
    Direction.RIGHT: (0, 1),
    Direction.DOWN: (1, 0),
    Direction.LEFT: (0, -1)
}

class FightGridEnv(gym.Env):
    """An 8x8 tank battle with local observations and destructible obstacles.

    Observations contain the tank's row, column and direction, followed by the
    board cells in row-major order. Classic mode uses the enemy's coordinates
    in place of the board cells and supports the tabular model methods.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    max_steps = 200
    obstacle_count = 6
    sight_radius = 3
    enemy_shot_range = 2
    enemy_move_probability = 0.5
    
    def __init__(self, render_mode=None, seed=None, *, classic=False, enemy_shoots=True, move_to_reload=True, tactical=True):
        super().__init__()
        
        self.grid_size = 8
        self.render_mode = render_mode
        self.classic = classic
        self.enemy_shoots = enemy_shoots
        self.move_to_reload = move_to_reload and not classic
        self.tactical = tactical and not classic
        self.action_space = spaces.Discrete(len(ACTION))

        if self.classic:
            cells = [self.grid_size, self.grid_size]
        else:
            cells = [len(Cell)] * (self.grid_size ** 2)
        self.observation_space = spaces.MultiDiscrete([self.grid_size, self.grid_size, 4] + cells)
        
        # Load textures for rendering
        self._load_textures()
        
        # Initialize state
        self.reset(seed=seed)

    def _load_textures(self):
        """Load texture images from the textures directory"""
        textures_dir = os.path.join(os.path.dirname(__file__), "textures")
        
        # Load cell texture
        cell_path = os.path.join(textures_dir, "cell.png")
        self.cell_texture = Image.open(cell_path).convert("RGBA")
        self.cell_size = self.cell_texture.size[0]  # Assume square cells
        
        # Load main tank texture
        main_tank_path = os.path.join(textures_dir, "main_tank.png")
        self.main_tank_texture = Image.open(main_tank_path).convert("RGBA")
        # Resize main tank to fit in cell (assuming 80% of cell size)
        tank_size = int(self.cell_size * 0.8)
        self.main_tank_texture = self.main_tank_texture.resize((tank_size, tank_size), Image.Resampling.LANCZOS)

        # Load enemy tank texture
        enemy_tank_path = os.path.join(textures_dir, "enemy_tank.png")
        self.enemy_tank_texture = Image.open(enemy_tank_path).convert("RGBA")
        # Resize tank to fit in cell (assuming 80% of cell size)
        self.enemy_tank_texture = self.enemy_tank_texture.resize((tank_size, tank_size), Image.Resampling.LANCZOS)
        
        # Load destroyed enemy tank texture
        destroyed_enemy_tank_path = os.path.join(textures_dir, "destroyed_enemy_tank.png")
        self.destroyed_enemy_tank_texture = Image.open(destroyed_enemy_tank_path).convert("RGBA")
        self.destroyed_enemy_tank_texture = self.destroyed_enemy_tank_texture.resize((tank_size, tank_size), Image.Resampling.LANCZOS)

        # Load destroyed main tank texture
        destroyed_main_tank_path = os.path.join(textures_dir, "destroyed_main_tank.png")
        self.destroyed_main_tank_texture = Image.open(destroyed_main_tank_path).convert("RGBA")
        self.destroyed_main_tank_texture = self.destroyed_main_tank_texture.resize((tank_size, tank_size), Image.Resampling.LANCZOS)

        # Load destroyed shot texture
        shot_path = os.path.join(textures_dir, "shot.jpg")
        self.shot_texture = Image.open(shot_path).convert("RGBA")
        shot_size = int(self.cell_size * 0.25)
        self.shot_texture = self.shot_texture.resize(
            (shot_size, shot_size),
            Image.Resampling.LANCZOS
        )


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        
        n_obstacles = 0 if self.classic else self.obstacle_count
        positions = self.np_random.choice(
            self.grid_size * self.grid_size,
            size=2 + n_obstacles,
            replace=False
        )
        self.main_tank_x, self.main_tank_y = divmod(int(positions[0]), self.grid_size)
        self.enemy_tank_x, self.enemy_tank_y = divmod(int(positions[1]), self.grid_size)
        self.obstacles = {divmod(int(pos), self.grid_size) for pos in positions[2:]}

        self.main_tank_direction = int(self.np_random.integers(0, 4))
        self.enemy_tank_direction = int(self.np_random.integers(0, 4))

        # Tank status
        self.main_tank_alive = True
        self.shot_ready = True
        self.enemy_tank_alive = True

        if self.classic:
            idx = self._state_to_idx(
                self.main_tank_x, self.main_tank_y, self.main_tank_direction,
                self.enemy_tank_x, self.enemy_tank_y
            )
            self._initial_state_id = f"s{idx}"
        
        observation = self._get_observation()
        info = {}
        
        return observation, info

    def _state_to_idx(self, main_tank_x, main_tank_y, main_direction, enemy_tank_x, enemy_tank_y):
        """Convert state to unique index."""
        cells = self.grid_size ** 2

        main_tank_pos = main_tank_x * self.grid_size + main_tank_y
        enemy_tank_pos = enemy_tank_x * self.grid_size + enemy_tank_y

        return (main_tank_pos * 4 + main_direction) * cells + enemy_tank_pos
    
    def _idx_to_state(self, idx):
        n = self.grid_size
        cells = n ** 2

        enemy_pos = idx % cells
        idx //= cells

        main_direction = idx % 4
        main_pos = idx // 4

        main_x, main_y = divmod(main_pos, n)
        enemy_x, enemy_y = divmod(enemy_pos, n)

        return main_x, main_y, main_direction, enemy_x, enemy_y
    
    def _inside_grid(self, x, y):
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def _compute_move_pos(self, x, y, action):
        dx, dy = DIRECTION_OFFSETS[MOVE_DIRECTIONS[action]]
        if self._inside_grid(x + dx, y + dy):
            return x + dx, y + dy
        return x, y

    def _shot_cells(self, x, y, direction):
        dx, dy = DIRECTION_OFFSETS[direction]
        x, y = x + dx, y + dy
        while self._inside_grid(x, y):
            yield x, y
            x, y = x + dx, y + dy

    def _require_classic(self):
        if not self.classic:
            raise NotImplementedError("The tabular model requires classic=True")

    def get_all_states(self):
        self._require_classic()
        n_states = (self.grid_size ** 2) ** 2 * 4

        return tuple(f"s{i}" for i in range(n_states)) + ("terminal",)
        
    def get_possible_actions(self, state):
        """Return tuple of possible action names for the state."""
        return ("a0", "a1", "a2", "a3", "a4")  # LEFT, RIGHT, TOP, DOWN, SHOT

    def get_next_states(self, state, action):
        """Return dict mapping next_state -> transition probability."""
        self._require_classic()

        if state == "terminal":
            return {"terminal": 1.0}

        idx = int(state.removeprefix("s"))
        main_x, main_y, main_direction, enemy_x, enemy_y = self._idx_to_state(idx)
        action_int = int(action.removeprefix("a"))

        if action_int in MOVE_DIRECTIONS:
            new_x, new_y = self._compute_move_pos(main_x, main_y, action_int)
            if (new_x, new_y) == (enemy_x, enemy_y):
                new_x, new_y = main_x, main_y

            next_idx = self._state_to_idx(
                new_x, new_y, MOVE_DIRECTIONS[action_int], enemy_x, enemy_y
            )
            return {f"s{next_idx}": 1.0}

        if action_int == ACTION.SHOT:
            if (enemy_x, enemy_y) in self._shot_cells(main_x, main_y, main_direction):
                return {"terminal": 1.0}
            return {state: 1.0}

        raise ValueError(f"Unknown action: {action}")

    def get_reward(self, state, action, next_state):
        if state == "terminal":
            return 0.0

        if next_state == "terminal":
            return 10.0

        action_int = int(action.removeprefix("a"))

        if action_int == ACTION.SHOT:
            return -0.1

        return -0.01
    
    def get_transition_prob(self, state, action, next_state):
        """Return P(next_state | state, action)."""
        next_states = self.get_next_states(state, action)
        return next_states.get(next_state, 0.0)
    
    def is_terminal(self, state):
        """Return True if enemy tank is destroyed."""
        return state == "terminal"
    
    def get_initial_state(self):
        """Return the state id that the env is in right after reset()."""
        self._require_classic()
        return self._initial_state_id
    
    def load_from_state_id(self, state_id):
        """Load environment from the given state ID."""

        self._require_classic()

        if self.is_terminal(state_id):
            raise ValueError("Cannot load terminal state")

        idx = int(state_id.removeprefix("s"))

        (
            main_tank_x,
            main_tank_y,
            main_direction,
            enemy_tank_x,
            enemy_tank_y
        ) = self._idx_to_state(idx)

        # Validate state
        if not (0 <= idx < (self.grid_size ** 2) ** 2 * 4):
            raise ValueError(f"Invalid state ID: {state_id}")

        if (main_tank_x, main_tank_y) == (enemy_tank_x, enemy_tank_y):
            raise ValueError("Tanks cannot occupy the same cell")

        # Restore positions
        self.main_tank_x = main_tank_x
        self.main_tank_y = main_tank_y
        self.main_tank_direction = main_direction

        self.enemy_tank_x = enemy_tank_x
        self.enemy_tank_y = enemy_tank_y

        # Restore game status
        self.main_tank_alive = True
        self.shot_ready = True
        self.enemy_tank_alive = True

        self.steps = 0
    
    def seed(self, seed=None):
        """Set the seed for compatibility with the older Gym API."""
        self.np_random, self._np_random_seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def _is_visible(self, x, y):
        distance = abs(x - self.main_tank_x) + abs(y - self.main_tank_y)
        return self.classic or distance <= self.sight_radius

    def _get_observation(self):
        tank = [self.main_tank_x, self.main_tank_y, self.main_tank_direction]
        if self.classic:
            return np.array(tank + [self.enemy_tank_x, self.enemy_tank_y], dtype=np.int64)

        cells = np.full((self.grid_size, self.grid_size), Cell.UNKNOWN, dtype=np.int64)
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                if self._is_visible(x, y):
                    cells[x, y] = Cell.OBSTACLE if (x, y) in self.obstacles else Cell.EMPTY

        if self.enemy_tank_alive and self._is_visible(self.enemy_tank_x, self.enemy_tank_y):
            cells[self.enemy_tank_x, self.enemy_tank_y] = Cell.ENEMY

        return np.concatenate((tank, cells.ravel()))

    def _move_enemy(self):
        if self.classic or self.np_random.random() >= self.enemy_move_probability:
            return

        position = self.enemy_tank_x, self.enemy_tank_y
        blocked = self.obstacles | {position, (self.main_tank_x, self.main_tank_y)}
        moves = []
        for action, direction in MOVE_DIRECTIONS.items():
            next_pos = self._compute_move_pos(*position, action)
            if next_pos not in blocked:
                moves.append((next_pos, direction))

        if moves:
            position, self.enemy_tank_direction = moves[self.np_random.integers(len(moves))]
            self.enemy_tank_x, self.enemy_tank_y = position

    def _enemy_can_hit(self):
        player = self.main_tank_x, self.main_tank_y
        for direction in Direction:
            cells = self._shot_cells(self.enemy_tank_x, self.enemy_tank_y, direction)
            for cell in islice(cells, self.enemy_shot_range):
                if cell in self.obstacles:
                    break
                if cell == player:
                    self.enemy_tank_direction = direction
                    return True
        return False

    def _player_shot_cells(self):
        cells = self._shot_cells(self.main_tank_x, self.main_tank_y, self.main_tank_direction)
        return islice(cells, self.sight_radius) if self.tactical else cells

    def _visible_actions(self):
        position = self.main_tank_x, self.main_tank_y
        enemy = self.enemy_tank_x, self.enemy_tank_y
        actions = []
        for action, direction in MOVE_DIRECTIONS.items():
            destination = self._compute_move_pos(*position, action)
            can_move = destination != position and destination != enemy and destination not in self.obstacles
            actions.append(can_move or direction != self.main_tank_direction)
        can_hit = any(cell == enemy or cell in self.obstacles for cell in self._player_shot_cells())
        actions.append(can_hit and self.enemy_tank_alive and (self.shot_ready or not self.move_to_reload))
        return actions

    def step(self, action):
        terminated = False
        enemy_pos = self.enemy_tank_x, self.enemy_tank_y

        if action in MOVE_DIRECTIONS:
            new_pos = self._compute_move_pos(self.main_tank_x, self.main_tank_y, action)
            if new_pos != enemy_pos and new_pos not in self.obstacles:
                if new_pos != (self.main_tank_x, self.main_tank_y):
                    self.shot_ready = True
                self.main_tank_x, self.main_tank_y = new_pos

            self.main_tank_direction = MOVE_DIRECTIONS[action]
            reward = -0.01

        elif action == ACTION.SHOT and self.move_to_reload and not self.shot_ready:
            reward = -0.5

        elif action == ACTION.SHOT:
            self.shot_ready = False
            reward = -0.1
            for cell in self._player_shot_cells():
                if cell in self.obstacles:
                    self.obstacles.remove(cell)
                    break
                if cell == enemy_pos:
                    self.enemy_tank_alive = False
                    reward = 10.0
                    terminated = True
                    break

        else:
            raise ValueError(f"Invalid action: {action}")

        if not terminated:
            self._move_enemy()
            if self.enemy_shoots and not self.classic and self._enemy_can_hit():
                self.main_tank_alive = False
                reward = -10.0
                terminated = True

        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated

        observation = self._get_observation()
        info = {}
        if terminated:
            info["outcome"] = "win" if self.main_tank_alive else "loss"
        return observation, reward, terminated, truncated, info

    def render(self, show_coords=False):
        """Render the tank environment."""

        if self.render_mode == "human":
            grid = [
                ['.' if self._is_visible(x, y) else '?' for y in range(self.grid_size)]
                for x in range(self.grid_size)
            ]

            for x, y in self.obstacles:
                if self._is_visible(x, y):
                    grid[x][y] = '#'

            if self._is_visible(self.enemy_tank_x, self.enemy_tank_y):
                grid[self.enemy_tank_x][self.enemy_tank_y] = 'E' if self.enemy_tank_alive else 'X'

            # Place main tank with direction
            if self.main_tank_alive:
                direction_symbols = {
                    Direction.UP: 'U',
                    Direction.RIGHT: 'R',
                    Direction.DOWN: 'D',
                    Direction.LEFT: 'L'
                }

                grid[self.main_tank_x][self.main_tank_y] = (
                    direction_symbols[self.main_tank_direction]
                )
            else:
                grid[self.main_tank_x][self.main_tank_y] = 'X'

            # Print grid
            print("\n" + "=" * 35)

            for row in grid:
                print(" ".join(f"{cell:>3}" for cell in row))

            print(f"Enemy alive: {self.enemy_tank_alive}")
            print(f"Steps: {self.steps}")
            if self.move_to_reload:
                print(f"Shot ready: {self.shot_ready}")

            print("=" * 35 + "\n")

        # Return image array
        if self.render_mode in ["human", "rgb_array"] or self.render_mode is None:
            return self._render_image(show_coords=show_coords)

        return None

    def _render_image(self, show_coords=False):
        """Render the tank environment as an image using textures."""

        # Create a blank image for the grid
        img_width = self.grid_size * self.cell_size
        img_height = self.grid_size * self.cell_size

        img = Image.new(
            "RGBA",
            (img_width, img_height),
            (255, 255, 255, 255)
        )
        draw = ImageDraw.Draw(img)

        # Draw each cell
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                cell_x = y * self.cell_size
                cell_y = x * self.cell_size
                right = cell_x + self.cell_size - 1
                bottom = cell_y + self.cell_size - 1

                if not self._is_visible(x, y):
                    draw.rectangle((cell_x, cell_y, right, bottom), fill="#222831", outline="#343b45")
                    continue

                # Draw regular cell
                img.paste(
                    self.cell_texture,
                    (cell_x, cell_y),
                    self.cell_texture
                )

                if (x, y) in self.obstacles:
                    inset = self.cell_size // 8
                    draw.rectangle(
                        (cell_x + inset, cell_y + inset, right - inset, bottom - inset),
                        fill="#82634d", outline="#382c25", width=max(1, self.cell_size // 24)
                    )

                # Place enemy tank
                if x == self.enemy_tank_x and y == self.enemy_tank_y:

                    if self.enemy_tank_alive:
                        enemy_img = self.enemy_tank_texture
                        if not self.classic:
                            enemy_img = enemy_img.rotate(-90 * self.enemy_tank_direction, expand=True)
                    else:
                        enemy_img = self.destroyed_enemy_tank_texture

                    enemy_offset_x = (self.cell_size - enemy_img.size[0]) // 2
                    enemy_offset_y = (self.cell_size - enemy_img.size[1]) // 2

                    img.paste(
                        enemy_img,
                        (cell_x + enemy_offset_x, cell_y + enemy_offset_y),
                        enemy_img
                    )

                # Place main tank
                if x == self.main_tank_x and y == self.main_tank_y:

                    if self.main_tank_alive:
                        main_img = self.main_tank_texture
                    else:
                        main_img = self.destroyed_main_tank_texture

                    main_img = main_img.rotate(
                        -90 * self.main_tank_direction,
                        resample=Image.Resampling.NEAREST,
                        expand=True
                    )

                    main_offset_x = (self.cell_size - main_img.size[0]) // 2
                    main_offset_y = (self.cell_size - main_img.size[1]) // 2

                    img.paste(
                        main_img,
                        (cell_x + main_offset_x, cell_y + main_offset_y),
                        main_img
                    )

        # Draw cell coordinates
        if show_coords:
            font_size = max(12, self.cell_size // 6)
            font = None

            for path in [
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "C:\\Windows\\Fonts\\arial.ttf",
            ]:
                try:
                    font = ImageFont.truetype(path, size=font_size)
                    break
                except (OSError, IOError):
                    continue

            if font is None:
                font = ImageFont.load_default()

            for x in range(self.grid_size):
                for y in range(self.grid_size):
                    if not self._is_visible(x, y):
                        continue
                    cell_x = y * self.cell_size
                    cell_y = x * self.cell_size

                    center_x = cell_x + self.cell_size // 2
                    center_y = cell_y + self.cell_size // 2

                    coord_text = f"({x},{y})"

                    draw.text(
                        (center_x, center_y),
                        coord_text,
                        fill=(0, 0, 0, 255),
                        font=font,
                        anchor="mm"
                    )

        if self.move_to_reload:
            size = max(1, self.cell_size // 2)
            color = "#43cb77" if self.shot_ready else "#e34a4a"
            draw.rectangle((0, 0, size - 1, size - 1), fill=color)

        if self.tactical:
            size = max(1, self.cell_size // 2)
            for i, available in enumerate(self._visible_actions(), start=1):
                left = i * self.cell_size
                color = "#43cb77" if available else "#e34a4a"
                draw.rectangle((left, 0, left + size - 1, size - 1), fill=color)

        # Convert RGBA to RGB
        rgb_img = Image.new("RGB", img.size, (255, 255, 255))
        rgb_img.paste(img, mask=img.split()[3])

        arr = np.array(rgb_img)

        # Display image in human mode
        if self.render_mode == "human":
            img.show()

        return arr
