# Super simple jax environment creation

Jax + Brax can be difficult to wrap your head around or at least it was for me. This repo is me creating the simplest of envs in jax for brax training to learn it. 

Checkout the four rooms env for how to setup a basic env. 

Components are the following:

1. Obs space, action space, backend need to look something like this:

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

2. Reset takes in jax rng and outputs a state.

3. Step takes in a previous state and outputs a new state. Note the transforms have to be stateless and compilable. This is possibly difficult but I think always possible.

4. Render takes in a state and outputs a frame. There are likely many ways to do this, but I think this is the easiest.

Checkout `notebooks/four_rooms.ipynb` to see how to train and render