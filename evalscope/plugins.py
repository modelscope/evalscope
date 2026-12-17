# Copyright (c) Alibaba, Inc. and its affiliates.
"""Opt-in loading of third-party plugins discovered through Python entry points.

A plugin is an installed distribution that declares a module in the
``evalscope.plugins`` entry point group::

    [project.entry-points."evalscope.plugins"]
    company-audit = "company_audit.evalscope_plugin"

Importing that module runs the existing ``@register_*`` decorators (model APIs,
benchmarks, metrics, filters, ...). Nothing is imported unless the plugin is enabled
by name when the process starts: ``evalscope eval --plugin company-audit``, or
``load_plugins(['company-audit'])`` before ``run_task`` in Python.

Registrations cannot be undone, so every run in the process can use the loaded plugins.
A plugin owns the names its import registers and the names registered from its own package,
whenever that happened: code that was imported before ``load_plugins`` is still attributed.
Run records list every plugin loaded in the process (see :func:`loaded_plugin_records`).
A run's cache identity includes only the plugins that provide a component the run selects
(see :func:`plugin_identities_used_by`), so runs that do not use a plugin keep their cache.
"""

import argparse
import importlib.metadata
import inspect
import re
import sys
import threading
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple, Union

from pydantic import BaseModel, Field

from evalscope.utils.logger import get_logger

logger = get_logger()

ENTRY_POINT_GROUP = 'evalscope.plugins'

_MISSING = object()
_lock = threading.RLock()
_loaded: Dict[str, 'PluginInfo'] = {}


class PluginInfo(BaseModel):
    """Identity of an installed plugin and the names it registered once loaded."""

    name: str
    """Entry point name used to enable the plugin."""

    module: str
    """Entry point value, i.e. the module imported to register the plugin's components."""

    distribution: Optional[str] = None
    """Name of the installed distribution that provides the entry point."""

    version: Optional[str] = None
    """Version of that distribution."""

    registrations: Dict[str, List[str]] = Field(default_factory=dict)
    """Names registered by the plugin, keyed by registry kind (e.g. ``model_api``, ``benchmark``).

    A name can be listed by two plugins when one of them imports the other's module.
    """

    def describe(self) -> str:
        """Return a one-line identity for logs and error messages."""
        source = f'{self.distribution} {self.version}' if self.distribution else 'unknown distribution'
        return f"plugin '{self.name}' ({source}, module '{self.module}')"


class PluginError(RuntimeError):
    """Base class for plugin discovery and loading errors."""


class PluginNotFoundError(PluginError):
    """Raised when an enabled plugin name is not provided by any installed distribution."""


class PluginLoadError(PluginError):
    """Raised when an enabled plugin cannot be imported."""


class PluginConflictError(PluginLoadError):
    """Raised when a plugin registers a name that is already registered."""


def add_plugin_argument(parser: argparse.ArgumentParser) -> None:
    """Add the repeatable ``--plugin`` option of the eval command."""
    parser.add_argument(
        '--plugin',
        dest='plugins',
        metavar='NAME',
        action='extend',
        nargs='+',
        default=None,
        help=f'Enable an installed plugin by its entry point name in the "{ENTRY_POINT_GROUP}" group. '
        'Repeat the option or list several names to enable more than one.',
    )


def available_plugins() -> List[PluginInfo]:
    """List installed plugins without importing them."""
    return sorted((_plugin_info(ep) for ep in _entry_points()), key=lambda info: info.name)


def loaded_plugins() -> List[PluginInfo]:
    """List the plugins loaded in this process, in load order."""
    with _lock:
        return [info.model_copy(deep=True) for info in _loaded.values()]


def load_plugins(names: Union[None, str, Sequence[str]]) -> List[PluginInfo]:
    """Import the named plugins once per process and return their identities.

    Loading is explicit: only the named entry points are imported. Call it once when the
    process starts, before any evaluation. A plugin that is already loaded is not imported
    again.

    Raises:
        PluginNotFoundError: a name is not provided by any installed distribution.
        PluginConflictError: a plugin registers a name that is already registered.
        PluginLoadError: a plugin fails to import or its name is ambiguous.
        ValueError: ``names`` is not a string or a list/tuple of non-empty strings.
    """
    if names is None:
        return []
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, (list, tuple)):
        raise ValueError(f'Plugin names must be a string or a list of strings, got {type(names).__name__}.')
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError(f'Plugin names must be non-empty strings, got {list(names)!r}.')
    names = list(dict.fromkeys(name.strip() for name in names))
    if not names:
        return []
    with _lock:
        pending = [name for name in names if name not in _loaded]
        if pending:
            entry_points = _entry_points_by_name()
            for name in pending:
                _loaded[name] = _load_one(name, entry_points)
        return [_loaded[name].model_copy(deep=True) for name in names]


def loaded_plugin_records() -> List[Dict[str, Any]]:
    """Return JSON-ready identities of the plugins loaded in this process, for run records."""
    return [info.model_dump(mode='json') for info in loaded_plugins()]


def plugin_identities_used_by(references: Mapping[str, Iterable[str]]) -> List[Dict[str, Optional[str]]]:
    """Return the loaded plugins that provide any of ``references``, for a run's cache identity.

    ``references`` maps a registry kind (a key of :attr:`PluginInfo.registrations`) to the names a
    run looks up in that registry. A name matches only within its own kind, so an agent tool called
    ``model`` does not match a run that uses no such tool. The result is sorted by plugin name, so
    the order in which plugins were enabled does not matter.
    """
    used = [
        info
        for info in loaded_plugins()
        if any(not set(names).isdisjoint(info.registrations.get(kind, ())) for kind, names in references.items())
    ]
    return [
        {'name': info.name, 'distribution': info.distribution, 'version': info.version}
        for info in sorted(used, key=lambda info: info.name)
    ]


# --- internals -------------------------------------------------------------


def _entry_points() -> List[importlib.metadata.EntryPoint]:
    return list(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))


def _plugin_info(entry_point: importlib.metadata.EntryPoint) -> PluginInfo:
    dist = getattr(entry_point, 'dist', None)
    return PluginInfo(
        name=entry_point.name,
        module=entry_point.value,
        distribution=dist.name if dist is not None else None,
        version=dist.version if dist is not None else None,
    )


def _entry_points_by_name() -> Dict[str, List[importlib.metadata.EntryPoint]]:
    grouped: Dict[str, List[importlib.metadata.EntryPoint]] = {}
    for entry_point in _entry_points():
        grouped.setdefault(entry_point.name, []).append(entry_point)
    return grouped


def _select_entry_point(
    name: str, entry_points: Dict[str, List[importlib.metadata.EntryPoint]]
) -> importlib.metadata.EntryPoint:
    candidates = entry_points.get(name, [])
    if not candidates:
        installed = ', '.join(sorted(entry_points)) or 'none'
        raise PluginNotFoundError(
            f"Plugin '{name}' is not installed. Installed plugins: {installed}. "
            f"Plugins are discovered from the '{ENTRY_POINT_GROUP}' entry point group."
        )
    if len(candidates) > 1:
        sources = '; '.join(_plugin_info(ep).describe() for ep in candidates)
        raise PluginLoadError(f"Plugin name '{name}' is provided by more than one distribution: {sources}.")
    return candidates[0]


def _tracked_registries() -> List[Tuple[str, MutableMapping[str, Any]]]:
    """Every registry a plugin may write to, with the kind label used in records.

    Collected from :mod:`evalscope.api.registry` (its upper-case dict globals) rather than
    listed by hand, so a registry added there is tracked without changing this module.
    """
    from evalscope.api import registry

    tracked: List[Tuple[str, MutableMapping[str, Any]]] = []
    for attr, mapping in vars(registry).items():
        if not attr.isupper() or not isinstance(mapping, dict):
            continue
        label = mapping.kind if isinstance(mapping, registry.Registry) else attr.replace('_REGISTRY', '')
        tracked.append((re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_'), mapping))
    return tracked


def _snapshot(tracked: List[Tuple[str, MutableMapping[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    # dict.copy reads the backing storage directly, so lazy registries are not materialized.
    return {kind: dict.copy(mapping) for kind, mapping in tracked}


def _owner_module(tracked: List[Tuple[str, MutableMapping[str, Any]]], kind: str, key: str, value: Any) -> str:
    """Return the module that registered an entry (the adapter class's module for a benchmark)."""
    target = getattr(value, 'data_adapter', None) or value
    if inspect.isclass(target) or inspect.isroutine(target):
        return getattr(target, '__module__', None) or ''
    # A schema such as an agent tool's ToolInfo has no module of its own: it belongs to the
    # module that registered the handler under the same name.
    for other_kind, mapping in tracked:
        other = dict.get(mapping, key, _MISSING)
        if other_kind != kind and (inspect.isclass(other) or inspect.isroutine(other)):
            return getattr(other, '__module__', None) or ''
    return ''


def _is_builtin_side_effect(
    tracked: List[Tuple[str, MutableMapping[str, Any]]], kind: str, key: str, value: Any, new_modules: Set[str]
) -> bool:
    """Whether an entry was registered by an EvalScope module that the plugin import loaded.

    A plugin that imports a built-in module (a benchmark adapter it subclasses, for example)
    makes that module register its own names. Python caches the module, so it never registers
    them again: those entries must stay registered and do not belong to the plugin.
    """
    module = _owner_module(tracked, kind, key, value)
    return (module == 'evalscope' or module.startswith('evalscope.')) and module in new_modules


def _rollback(
    tracked: List[Tuple[str, MutableMapping[str, Any]]], before: Dict[str, Dict[str, Any]], new_modules: Set[str]
) -> None:
    """Undo a failed plugin's registrations, keeping built-ins its imports registered on the way."""
    # Decide ownership of every new entry before deleting any, since ownership can depend on
    # an entry in another registry.
    owned = _registered_names(tracked, before, new_modules)
    for kind, mapping in tracked:
        for key in owned.get(kind, []):
            dict.__delitem__(mapping, key)
        for key, value in before[kind].items():
            if dict.get(mapping, key, _MISSING) is not value:
                dict.__setitem__(mapping, key, value)


def _overridden_names(
    tracked: List[Tuple[str, MutableMapping[str, Any]]], before: Dict[str, Dict[str, Any]]
) -> List[str]:
    overridden = []
    for kind, mapping in tracked:
        for key, value in before[kind].items():
            if dict.get(mapping, key, _MISSING) is not value:
                overridden.append(f"{kind} '{key}'")
    return overridden


def _registered_names(
    tracked: List[Tuple[str, MutableMapping[str, Any]]], before: Dict[str, Dict[str, Any]], new_modules: Set[str]
) -> Dict[str, List[str]]:
    registrations: Dict[str, List[str]] = {}
    for kind, mapping in tracked:
        added = sorted(
            key
            for key in dict.keys(mapping)
            if key not in before[kind]
            and not _is_builtin_side_effect(tracked, kind, key, dict.get(mapping, key), new_modules)
        )
        if added:
            registrations[kind] = added
    return registrations


def _plugin_package(module_name: str) -> str:
    """Return the package whose modules belong to the plugin whose entry point is ``module_name``.

    That is the entry point module when it is a package, and otherwise the regular package that
    contains it. A namespace package can be shared by unrelated distributions, so it is never
    taken as the plugin's own.
    """
    if hasattr(sys.modules.get(module_name), '__path__'):
        return module_name
    parent = module_name.rpartition('.')[0]
    if parent and getattr(sys.modules.get(parent), '__file__', None):
        return parent
    return module_name


def _names_defined_in(tracked: List[Tuple[str, MutableMapping[str, Any]]], package: str) -> Dict[str, List[str]]:
    """Return the registered names whose owner module is ``package`` or one of its submodules.

    Unlike the registry diff taken around the import, this also finds what was registered before
    ``load_plugins`` ran: the plugin's module was imported by the caller or by another plugin, so
    Python did not run it again and the diff is empty.
    """
    names: Dict[str, List[str]] = {}
    for kind, mapping in tracked:
        for key in dict.keys(mapping):
            module = _owner_module(tracked, kind, key, dict.get(mapping, key))
            if module == package or module.startswith(f'{package}.'):
                names.setdefault(kind, []).append(key)
    return names


def _discard_modules(root: str, before: set) -> None:
    """Drop modules of a failed plugin so that a later attempt re-runs its registrations."""
    for module_name in [m for m in sys.modules if m not in before]:
        if module_name == root or module_name.startswith(f'{root}.'):
            sys.modules.pop(module_name, None)


def _load_one(name: str, entry_points: Dict[str, List[importlib.metadata.EntryPoint]]) -> PluginInfo:
    from evalscope.api.registry import BENCHMARK_REGISTRY, RegistrationConflictError

    entry_point = _select_entry_point(name, entry_points)
    info = _plugin_info(entry_point)
    tracked = _tracked_registries()
    root_module = entry_point.module.split('.')[0]
    # Hold the benchmark registry lock so concurrent lazy loads of built-in adapters do
    # not interleave with this import and get attributed to (or rolled back with) it.
    with BENCHMARK_REGISTRY._lock:
        before = _snapshot(tracked)
        modules_before = set(sys.modules)

        def fail(error: PluginError, cause: BaseException) -> None:
            _rollback(tracked, before, set(sys.modules) - modules_before)
            _discard_modules(root_module, modules_before)
            raise error from cause

        try:
            entry_point.load()
        except RegistrationConflictError as e:
            fail(PluginConflictError(f'Failed to load {info.describe()}: {e}'), e)
        except Exception as e:
            fail(PluginLoadError(f'Failed to load {info.describe()}: {type(e).__name__}: {e}'), e)

        overridden = _overridden_names(tracked, before)
        if overridden:
            _rollback(tracked, before, set(sys.modules) - modules_before)
            _discard_modules(root_module, modules_before)
            raise PluginConflictError(
                f'Failed to load {info.describe()}: it registers names that are already registered: '
                f'{", ".join(overridden)}. Rename them in the plugin.'
            )
        # A missed name lets cached predictions outlive a plugin upgrade, while an extra one only
        # costs a cache rejection: take both sources, and let two plugins list the same name.
        registered = _registered_names(tracked, before, set(sys.modules) - modules_before)
        defined = _names_defined_in(tracked, _plugin_package(entry_point.module))
        info.registrations = {
            kind: sorted({*registered.get(kind, ()), *defined.get(kind, ())})
            for kind, _ in tracked
            if kind in registered or kind in defined
        }

    summary = '; '.join(f'{kind}: {", ".join(keys)}' for kind, keys in info.registrations.items()) or 'nothing'
    logger.info(f'Loaded {info.describe()}, registered {summary}')
    return info
