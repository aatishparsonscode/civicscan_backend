class BackgroundGenerator:
    """
    Minimal shim for prefetch_generator.BackgroundGenerator.

    For inference-only usage where true background prefetching is unnecessary,
    this wrapper simply forwards iteration to the underlying iterable.
    """

    def __init__(self, generator, max_prefetch=1):
        self._gen = generator
        self._max_prefetch = max_prefetch

    def __iter__(self):
        for item in self._gen:
            yield item

    def __len__(self):
        try:
            return len(self._gen)
        except Exception:
            raise TypeError("Object of type BackgroundGenerator has no len()")

