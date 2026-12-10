"""WHAT EVERY SYMBOLIC MACRO OF THE MODULE SHARES: tag lists and the placing of attributes a macro computes. A macro that
inherits a rule's attributes (`inherit_attrs`) is handed every one of them, `None` where its caller stated none, so a macro
reads its attributes through these."""

def tagged(*lists):
    """The tags of `lists`, each once, in order; a list a macro was handed unset (`None`) holds none."""
    out = []
    for tags in lists:
        for tag in tags or []:
            if tag not in out:
                out.append(tag)
    return out

def forward(kwargs, **placed):
    """`kwargs` with each of `placed` set: an attribute the macro computes. One its caller stated too is refused."""
    for key, value in placed.items():
        if kwargs.get(key) != None:
            fail("%s is the macro's own: it computes it" % key)
        kwargs[key] = value
    return kwargs

def stated(kwargs):
    """The attributes a caller stated: `kwargs` without the `None` ones a macro that inherits attributes is handed."""
    return {key: value for key, value in kwargs.items() if value != None}
