"""A dictionary for values that several calls share."""

from __future__ import annotations

from typing import Any


class ReadOnlyDict(dict):
    """Nobody can change it by assigning to it, so a kept answer stays right.

    ``types.MappingProxyType`` does the same, but it can't be copied, pickled or
    written as JSON.
    """

    def _refuse(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("this dictionary is read-only")

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __reduce__(self) -> tuple:
        return type(self), (dict(self),)
