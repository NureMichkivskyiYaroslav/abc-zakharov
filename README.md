# ABC for the Zakharov function

Lab work 3, "Models and Algorithms of Swarm Intelligence", KhNURE. Variant 9.

Artificial Bee Colony (continuous version) minimizes the Zakharov function

f(x) = sum x_i^2 + (sum 0.5 i x_i)^2 + (sum 0.5 i x_i)^4, d = 25, x_i in [-5, 10],

global minimum f(0) = 0.

Experiment of the variant: stopping criteria, a fixed number of iterations / evaluations, no improvement of the global best during K iterations, and a combined criterion.

## Files

- `abc_opt.py` - Zakharov function and classic ABC (employed, onlooker and scout phases) with four stopping conditions
- `experiments.py` - experiments: `base`, `stop` (20 runs with different seeds each)
- `visualize.py` - animation of the food sources on the 2D Zakharov function, the path of the best source and the convergence plot (window, GIF or PNG)
- `results/` - experiment results (JSON, PNG, GIF)

## Run

```
pip install -r requirements.txt
python experiments.py
python experiments.py stop
python visualize.py
python visualize.py --gif results/abc_zakharov_2d.gif
```
