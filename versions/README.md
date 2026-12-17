# ALMDE algorithm versions

This folder retains three ALMDE implementations. Version notes are kept here; function comments in the Python files describe their roles.

| File | Description |
|---|---|
| `ALMDE_v1.0.py` | Earlier generation-budget implementation with a fixed population. |
| `ALMDE_v2.0.py` | Evaluation-budget implementation with a fixed population. The population-reduction helper is present but is not called by its optimization loop. |
| `ALMDE_v3.0.py` | Current linear population reduction implementation. The population remains at its initial size for the first 20% of the evaluation budget, then decreases linearly to `N_min`. The final generation respects the remaining evaluation budget. |

For the 40-unit economic load dispatch experiment, ALMDE v3.0 used an initial population of 50, `N_min = 10`, and a budget of 400,000 objective evaluations. Set `N_min` after any problem-specific configuration step that resets population settings.

The scripts depend on the benchmark modules and data used by the original project. The version files preserve the respective historical implementations; they are not interchangeable with each other for reproducing an individual reported experiment.
