"""Resolve declared initial -> publication fitter transitions from actual code.

Only a direct self-module installation in an active construct callback is
accepted. Unknown/dynamic assignments fail closed. No point/GT/model is read.
"""
import ast
import hashlib
import inspect
from pathlib import Path


def record(module):
    path = Path(inspect.getsourcefile(module)).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def resolve_publication_fitting(registry):
    initial = getattr(registry, "BOX_FITTING", None)
    selected, transitions = initial, []
    for module in getattr(registry, "FINAL_GEOMETRY", []):
        if not inspect.ismodule(module) or not callable(getattr(module, "construct", None)):
            continue
        tree = ast.parse(Path(inspect.getsourcefile(module)).read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "construct"]
        if len(functions) != 1:
            continue
        function = functions[0]
        imports = {alias.asname or alias.name: alias.name for node in ast.walk(function)
                   if isinstance(node, ast.Import) for alias in node.names}
        writes = [node for node in ast.walk(function) if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Attribute) and target.attr == "BOX_FITTING" for target in node.targets)]
        for node in writes:
            if (len(node.targets) != 1 or not isinstance(node.targets[0].value, ast.Name)
                    or imports.get(node.targets[0].value.id) != "pipeline_components"
                    or ast.dump(node.value) != ast.dump(ast.parse("sys.modules[__name__]", mode="eval").body)
                    or imports.get("sys") != "sys"
                    or not callable(getattr(module, "fit", None))
                    or not callable(getattr(module, "component_sha256", None))):
                raise ValueError("Unknown active publication fitter transition; no implicit fallback")
            selected = module
            transitions.append(dict(component=module.__name__, source=record(module),
                                    installation="direct_self_module_in_active_construct"))
    binding = dict(initial=record(initial) if initial else None,
                   publication=record(selected) if selected else None, transitions=transitions,
                   actual_geometry_execution=False, model_forward=False, GT_used=False)
    return selected, binding


def validate_publication_configuration(registry, spec):
    selected, binding = resolve_publication_fitting(registry)
    declared = spec["runtime_sources"].get("active_box_fitting")
    expected = spec["runtime_configuration"]["box_fitting_component_sha256"]
    if (binding["publication"] != declared
            or (selected.component_sha256() if selected else None) != expected):
        raise ValueError("Declared publication fitter does not match the actual configured stage transition")
    return selected, binding
