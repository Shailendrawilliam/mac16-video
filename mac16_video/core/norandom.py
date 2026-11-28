"""Build MLX modules without touching the global RNG."""
import mlx.core as mx


class NoRandomInit:
    """Construct modules without drawing from MLX's global RNG (their random init is overwritten
    by the loaded weights anyway). Keeps the seed -> noise mapping independent of when or how many
    blocks are built, so a seed gives the same video whether experts load lazily or eagerly."""

    def __enter__(self):
        r = mx.random
        self._saved = {n: getattr(r, n) for n in ("uniform", "normal", "truncated_normal")}

        def zeros(*a, shape=None, dtype=mx.float32, **k):
            if shape is None:  # uniform(low, high, shape) / normal(shape) positional forms
                shape = next((x for x in a if isinstance(x, (tuple, list))), ())
            return mx.zeros(tuple(shape), dtype=dtype)
        for n in self._saved:
            setattr(r, n, zeros)
        return self

    def __exit__(self, *exc):
        for n, f in self._saved.items():
            setattr(mx.random, n, f)
        return False
