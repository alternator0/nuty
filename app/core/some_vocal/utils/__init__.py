import importlib


def build_object_from_class_name(cls_str: str, parent_cls, strict: bool = False, *args, **kwargs):
    pkg = ".".join(cls_str.split(".")[:-1])
    cls_name = cls_str.split(".")[-1]
    cls_type = getattr(importlib.import_module(pkg), cls_name)
    if strict:
        assert issubclass(cls_type, parent_cls), f"Class {cls_type} is not a subclass of {parent_cls}."
    return cls_type(*args, **kwargs)
