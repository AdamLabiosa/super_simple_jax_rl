# Super simple jax environment creation

Jax + Brax can be difficult to wrap your head around or at least it was for me. This repo is me creating the simplest of envs in jax for brax training to learn it. 

Checkout the four rooms env for how to setup a basic env. 

Components are the following:

1. Pipeline state vs obs. (Not used in my env but I will eventually make a new one that does!)

I believe the idea here is that pipeline state actually contains the information about the env while obs is only what is avaliable to the agent. For example, 

```python
@struct.dataclass
class EnvPipelineState:
    rng: jax.Array
    agent_pos: jax.Array
    agent_theta: jax.Array
    other_agent_pos: jax.Array
```

The agent might see its own position and theta but the other agents are unknown unless in the observable locations

If you don't use partially observable (or envs with image obs needs this!) you can just set it to none


2. Obs space, action space, backend need to look something like this:

```python
@property
def observation_size(self) -> int:
    return 4

@property
def action_size(self) -> int:
    return 4

@property
def backend(self) -> str:
    return "abstract"
```

3. Reset takes in jax rng and outputs a state.

4. Step takes in a previous state and outputs a new state. Note the transforms have to be stateless and compilable. This is possibly difficult but I think always possible.

5. Render takes in a state and outputs a frame. There are likely many ways to do this, but I think this is the easiest.

Checkout `notebooks/four_rooms.ipynb` to see how to train and render