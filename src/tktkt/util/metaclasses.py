"""
Classes to be extended using metaclass=...
"""

class ProhibitDeclaringConstructor(type):
    def __init__(cls, name, bases, namespace):
        super().__init__(name, bases, namespace)
        if namespace.get("__init__", None) is not None:  # namespace is basically what is written in code, but as a dictionary.
            raise SyntaxError("Class should have no __init__ constructor. It should always be constructed through the @dataclass decorator.")


class ProhibitSubclassing(type):
    def __init__(cls, name, bases, namespace):
        super().__init__(name, bases, namespace)
        for base in bases:
            if isinstance(base, ProhibitSubclassing):
                raise TypeError(f"Illegal subclass '{name}' of parent class '{bases[0].__name__}'.")
