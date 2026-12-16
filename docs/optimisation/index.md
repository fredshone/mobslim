# Optimisation

How MobSlim finds equilibrium: the co-evolutionary loop that replans,
simulates and scores, and *weaving*, which runs several simulations per
iteration so more of the population innovates each iteration.

* **[Overview](overview.md)**: the `Controller` loop and the `Weave` loop.
* **[Examples](examples.md)**: both, from Python and from a config.
* **[Performance](performance.md)**: weaving on Open Berlin at 1%, against wall-clock time.
* **[Details](details.md)**: what to know when using weaving.
* **[Adaptive innovation](adaptive.md)**: replanning that sets its own
  innovation share and decides when to stop, on Open Kelheim at 25%, a multimodal
  grid with and without congestion, and Open Berlin at 1%.

```{toctree}
:hidden:

overview
examples
performance
details
adaptive
```
