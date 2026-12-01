"""Two-mode, measured potency and secondary-endpoint acquisition."""

__all__ = ["Episode", "InvalidAction"]


def __getattr__(name):
    if name in __all__:
        from .environment import Episode, InvalidAction
        return {"Episode": Episode, "InvalidAction": InvalidAction}[name]
    raise AttributeError(name)
