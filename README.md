# Abstract Blade

A multiplayer browser game whose other players are learned bots with memory.

**Play it at [abstractblade.com](https://abstractblade.com).**

![The whole world in observer mode](docs/world.png)

You steer a harvester with a blade on a spring. Stars charge slowly, and a harvester that touches a full one collects it. Attackers hunt harvesters with larger blades. The world holds 15 harvesters and 15 attackers. A person can take the place of any harvester, and a bot steers every agent that no person does.

The game is the test bed. The purpose is the bots: how to build agents that remember, and how to train them from nothing against opponents whose interests conflict with their own.

## The bots

Each kind of agent has one small model of about 93,000 parameters. Four things about it are unusual.

**The value function is all you need.** The model gives one number: the value of the agent's current situation. A bot acts by asking how that value would change if it were moving differently. It takes the gradient of the value with respect to its own velocity, and thrusts in whichever of eight directions agrees with that gradient most.

**Memory and attention.** A bot sees only what lies within its view. Every second it stores a summary of what it saw, and every sixteen seconds a summary of those. When it thinks, it recalls from both levels by attention, matching on how long ago a memory was made and how far away, as well as on what the memory holds. That is what lets a bot's actions depend on a star it saw a minute ago, or on where it last saw an attacker.

**Rotational equivariance.** Positions and velocities are treated as vectors in the plane, and every layer is built so that turning the whole world turns the bot's choice by the same angle and leaves its value unchanged. The bot does not have to learn separately what to do when a star is to its north and when it is to its east. The rules that make this so are those of complex multiplication, and they are set out at the top of `python/equivariance.py`.

**Relative positions.** A bot knows offsets, to what it sees and to where its memories were made. Absolute positions do not reach any learned layer.

## Training

Harvesters and attackers train at the same time, each kind with its own model, in 150 worlds at once. Both start from random weights. There is no imitation, no scripted opponent, and no stage in which one kind is held fixed.

- **Reward.** The change in an agent's score. An attacker also pays a small running cost for being far from every harvester.
- **Target.** The reward summed over a horizon, with what lies beyond it estimated by an older copy of the model.
- **Curriculum.** The horizon starts at one second and grows to thirty-two over the first few hundred epochs. A short horizon is easy to learn and enough to get a bot reacting to nearby objects.
- **Loss.** The squared error of the value against its target. There is nothing else to train, since there is no output for actions.

The bots in the game were trained for about 3,500 epochs. An epoch is ten seconds of play in every world.

## What was learned along the way

An earlier model had a second output, a preference over the eight thrusts, trained on how each thrust had turned out. It learned, and then every few hundred epochs the attackers would stop attacking. They backed away from harvesters they could see, and their kills fell to nearly nothing.

The cause was not in the reward. Measured directly, moving toward a harvester was worth more than moving away at every distance. But the effect of one thrust, held for a quarter of a second, was smaller than the noise in the returns, so the preference had almost nothing to learn from and drifted.

The value had learned the right thing all along. Its gradient with respect to velocity pointed toward the nearest harvester more than four times in five. Steering the same withdrawn attackers by that gradient brought their kills straight back. So the preference was removed, and the bots have acted by the gradient of the value since. With the bots trained from scratch that way, the problem went away.

## Running it

The physics and the bots run in Python with PyTorch. A Node server starts the Python game, relays its states to browsers over WebSockets, and sends players' actions back. The client draws with Pixi.js.

```
npm install
npm run dev
```

Then open `http://localhost:3000`. This needs Node, and Python with PyTorch. Set the `PYTHON` environment variable if `python` is not the interpreter you want.

The repository includes the trained checkpoints, so the bots play as they do on the public server. To train your own from scratch, delete the two files in `python/checkpoints` and run:

```
cd python
python train.py
```

This writes `python/checkpoints/harvester.pt` and `attacker.pt`, and one line per epoch to `python/train.log`. It uses a GPU if there is one. The game loads whatever checkpoints it finds when it starts.

Settings that differ from one machine to another go in an untracked `python/local.py`. The names it may set are at the top of `python/game.py`.

## Making it performant on a small server

The public game runs on a single shared processor core. The model thinks five times a second for thirty agents. Three things made it fit.

- **A fixed delay for thinking.** A bot's choice takes effect three steps after it begins to think, in play and in training alike. The thinking runs in a thread of its own while the physics goes on.
- **Compiled physics.** `torch.compile` turns a step of the physics into one piece of C++, about six times faster.
- **A compiled model.** The compiler does not handle complex numbers, so each vector is kept as a pair of reals and the complex arithmetic is written out. The thinking, with its gradient, is then traced into a plain list of operations and compiled. Where there is no C++ compiler, the game runs uncompiled and says so.

The browser draws the world a short time in the past and blends between the states it has received, so that uneven arrival over the internet does not show.

## Layout

| Folder    | Holds                                                                  |
| --------- | ---------------------------------------------------------------------- |
| `python/` | the simulation, the model, training, and the game that the server runs |
| `src/`    | the Node server                                                        |
| `web/`    | the browser client                                                     |
| `shared/` | the numbers and message types that more than one of these use          |

## Author

Daniel Stephenson. Questions and feedback are welcome as
[issues on GitHub](https://github.com/danielgstephenson/abstractblade/issues).

## Licence

MIT. See [LICENSE](LICENSE).
