# What rectified flow optimises: energy, reflow and optimal transport

Part 4, a continuation of Part 2 (`../02_boltzmann`). The trained 1-RF and 2-RF networks of Part 2
are reused unchanged; nothing is trained. For the double-well target the exact 1-RF velocity field
is known, so quantities that are usually only bounds can be computed exactly.

* energy decomposition of the independent pairs, $E_{\rm ind} = L^* + S + C$: the floor of the
  training loss $L^*$ (from the exact posterior), the bending $S$ and the transport cost $C$;
* what reflow changes, and why one reflow is already a fixed point (the 1-RF map is monotone, so
  its straight chords never collide);
* the exact 1-RF field is a gradient at every time (zero curl), but the map it produces is not a
  gradient map (asymmetric Jacobian of the exact and the learned flow map), so it is not the
  optimal-transport map;
* how far the cost of the map is from optimal: Gelbrich lower bound on $W_2^2$ against the cost $C$.

## Layout

```
notebooks/rf_reflow_ot.ipynb    the report, all code in its cells
tools/build_notebook.py         generates the notebook
results/       cached results of every computation
figures/       PNG + PDF figures written by the notebook
```

## Running

From this folder, with the repository's virtualenv (Part 2 must be present next to it):

```bash
../.venv/bin/python tools/build_notebook.py
cd notebooks && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 rf_reflow_ot.ipynb
```

With `results/` present the notebook runs in about a minute; without it the computations take
about 40 minutes on a 12-thread desktop CPU (no GPU).
