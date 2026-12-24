(examples)=

# Examples

## Example on Google Colab
We provide an in-depth example of mobile-env's usage on Google Colab! The notebook shows how to train multi-agent reinforcement learning policies with [RLlib](https://docs.ray.io/en/stable/rllib.html) and centralized control policies with [stable-baselines3](https://stable-baselines3.readthedocs.io/en/master/index.html).


[![Open in colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stefanbschneider/mobile-env/blob/master/examples/demo.ipynb)

## Environment Creation
`mobile-env` follows the [Gymnasium interface](https://gymnasium.farama.org/).
Here is an example of how mobile-env's environments can be created:
```python
import gymnasium
import mobile_env

# small environment; centralized control
env = gymnasium.make('mobile-small-central-v0')

# large environment; centralized control
env = gymnasium.make('mobile-large-central-v0')

# small environment; multi-agent control
env = gymnasium.make('mobile-large-ma-v0')
...

# then run the environment
obs, info = env.reset()
done = False

while not done:
    action = ... # Your agent code here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    env.render()
```

## Visualization

`env.render()` draws the current state, either in a window (`render_mode="human"`) or as an image (`render_mode="rgb_array"`).

To export a whole episode, attach an `EpisodeRecorder`. It works without setting a `render_mode`:

```python
import gymnasium
import mobile_env
from mobile_env.visualization import EpisodeRecorder

env = gymnasium.make("mobile-medium-central-v0")
recorder = EpisodeRecorder(env)

obs, info = env.reset()
done = False
while not done:
    action = env.action_space.sample()  # Your agent code here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

# interactive playback in the browser: a single file that also works offline
recorder.save_html("episode.html")
# animated image, e.g., for a readme or slides; more frames per step = smoother but larger
recorder.save_gif("episode.gif", frames_per_step=2)
```

The HTML page has a time slider, details on hover, and toggles for ranges, connections, labels, and movement trails ([live demo](https://mobile-env.readthedocs.io/en/latest/demo.html)).
The recorder keeps the latest episode.
