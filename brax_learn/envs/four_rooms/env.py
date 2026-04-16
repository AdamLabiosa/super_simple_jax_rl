import jax
from brax.envs.base import Env, State
import jax.numpy as jnp
import numpy as np


class FourRooms(Env):
    @property
    def observation_size(self) -> int:
        return 4

    @property
    def action_size(self) -> int:
        return 4
    
    @property
    def backend(self) -> str:
        return "abstract"
    
    def __init__(self, room_size=5):
        super().__init__()
        self.room_size = room_size
        
        # Generate the layout of the four rooms
        self.layout = self._generate_layout()
        # Precompute traversable cells once so reset is JIT/pmap safe.
        free_cells_np = np.argwhere(np.asarray(self.layout) == 0)
        self.free_cells = jnp.asarray(free_cells_np, dtype=jnp.int32)
        self.num_free_cells = int(free_cells_np.shape[0])
        
    def _generate_layout(self):
        # Create a 2D grid representing the four rooms
        layout = jnp.zeros((self.room_size * 2 + 3, self.room_size * 2 + 3), dtype=jnp.int32)
        layout = layout.at[0, :].set(1)  # Top wall
        layout = layout.at[-1, :].set(1)  # Bottom wall
        layout = layout.at[:, 0].set(1)  # Left wall
        layout = layout.at[:, -1].set(1)  # Right wall

        # Create middle walls to form four rooms
        layout = layout.at[self.room_size + 1, :].set(1)  # Vertical wall
        layout = layout.at[:, self.room_size + 1].set(1)  # Horizontal wall

        # Create doorways in the walls
        dist_from_center = self.room_size // 2
        center_location = self.room_size + 1
        layout = layout.at[self.room_size + 1, center_location - dist_from_center - 1].set(0) # Left door
        layout = layout.at[self.room_size + 1, center_location + dist_from_center + 1].set(0)  # Right door
        layout = layout.at[center_location - dist_from_center - 1, self.room_size + 1].set(0)  # Top door
        layout = layout.at[center_location + dist_from_center + 1, self.room_size + 1].set(0)  # Bottom door
        
        return layout

    def reset(self, rng: jax.random.PRNGKey) -> State:
        rng, sample_key = jax.random.split(rng)
        idx = jax.random.choice(sample_key, 
                                self.num_free_cells, 
                                shape=(2,),
                                replace=False,
        )
        start = self.free_cells[idx[0]] / (jnp.array(self.layout.shape) - 1)  # Normalize to [0, 1]
        goal = self.free_cells[idx[1]] / (jnp.array(self.layout.shape) - 1)  # Normalize to [0, 1]
        
        # obs = [agent_row, agent_col, goal_row, goal_col]
        obs = jnp.concatenate([start, goal]).astype(jnp.float32)
        
        return State(
            pipeline_state=None,
            obs=obs,
            reward=jnp.array(0.0, dtype=jnp.float32),
            done=jnp.array(0.0, dtype=jnp.float32),
            metrics={},
            info={
                "rng": rng,
                "agent_pos": start,
                "goal_pos": goal,
            },
        )
        
    def step(self, state: State, action: jnp.ndarray) -> State:
        directions = jnp.array([[0, 1], [0, -1], [1, 0], [-1, 0]], dtype=jnp.int32)  # right, left, down, up
        discrete_action = jnp.argmax(action)
        move = directions[discrete_action]

        h, w = self.layout.shape
        max_idx_f = jnp.array([h - 1, w - 1], dtype=jnp.float32)
        max_idx_i = max_idx_f.astype(jnp.int32)

        current_state = state.obs
        agent_pos = current_state[:2]
        goal_pos = current_state[2:]

        # Convert normalized positions to integer grid indices.
        agent_idx = jnp.clip(jnp.rint(agent_pos * max_idx_f).astype(jnp.int32), 0, max_idx_i)
        goal_idx = jnp.clip(jnp.rint(goal_pos * max_idx_f).astype(jnp.int32), 0, max_idx_i)

        next_idx = jnp.clip(agent_idx + move, 0, max_idx_i)
        is_wall = self.layout[next_idx[0], next_idx[1]] == 1
        new_idx = jnp.where(is_wall, agent_idx, next_idx)

        new_pos = new_idx.astype(jnp.float32) / max_idx_f
        reached_goal = jnp.all(new_idx == goal_idx)
        reward = jnp.where(reached_goal, jnp.float32(1.0), jnp.float32(0.0))
        done = reward

        return state.replace(
            obs=jnp.concatenate([new_pos, goal_pos]),
            reward=reward,
            done=done,
            info={**state.info, "agent_pos": new_pos},
        )
        
            
    def render(self, state: State, scaling_factor: int = 20):
        # Base colors per cell type: free space is light, walls are dark.
        h, w = self.layout.shape
        free_color = jnp.array([245, 245, 245], dtype=jnp.uint8)
        wall_color = jnp.array([35, 35, 35], dtype=jnp.uint8)

        cell_img = jnp.where(
            self.layout[..., None] == 1,
            wall_color,
            free_color,
        )

        # Draw goal and agent on top of the grid.
        goal_pos = jnp.asarray(state.info["goal_pos"])
        agent_pos = jnp.asarray(state.info["agent_pos"])

        max_idx = jnp.array([h - 1, w - 1], dtype=jnp.float32)
        goal_idx = jnp.clip(jnp.rint(goal_pos * max_idx).astype(jnp.int32), 0, max_idx.astype(jnp.int32))
        agent_idx = jnp.clip(jnp.rint(agent_pos * max_idx).astype(jnp.int32), 0, max_idx.astype(jnp.int32))

        goal_color = jnp.array([220, 20, 60], dtype=jnp.uint8)
        agent_color = jnp.array([30, 144, 255], dtype=jnp.uint8)

        cell_img = cell_img.at[goal_idx[0], goal_idx[1]].set(goal_color)
        cell_img = cell_img.at[agent_idx[0], agent_idx[1]].set(agent_color)

        # Upscale each logical grid cell into a square block of pixels.
        scaling_factor = int(max(1, scaling_factor))
        image = jnp.kron(
            cell_img,
            jnp.ones((scaling_factor, scaling_factor, 1), dtype=jnp.uint8),
        )

        return image
        