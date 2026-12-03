"""Declarative DAG Render Graph with SSA-like hazard ordering, culling, and lifetimes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import heapq
from typing import Any, Callable

from ..rhi.resource_pool import BufferDesc, TextureDesc


class ResourceUsage(Enum):
    """Typed resource access roles for dependency edges and barrier planning."""

    SAMPLED = "sampled"
    COLOR_ATTACHMENT = "color_attachment"
    DEPTH_ATTACHMENT = "depth_attachment"
    STORAGE_READ = "storage_read"
    STORAGE_WRITE = "storage_write"
    STORAGE_READ_WRITE = "storage_read_write"
    INDIRECT = "indirect"

    @property
    def is_write(self) -> bool:
        return self in (
            ResourceUsage.COLOR_ATTACHMENT,
            ResourceUsage.DEPTH_ATTACHMENT,
            ResourceUsage.STORAGE_WRITE,
            ResourceUsage.STORAGE_READ_WRITE,
        )

    @property
    def is_read(self) -> bool:
        return self in (
            ResourceUsage.SAMPLED,
            ResourceUsage.STORAGE_READ,
            ResourceUsage.STORAGE_READ_WRITE,
            ResourceUsage.INDIRECT,
        )


@dataclass(frozen=True)
class ResourceHandle:
    """Virtual reference to a Render Graph texture or buffer."""

    resource_id: int
    name: str
    kind: str  # "texture" or "buffer"
    desc: TextureDesc | BufferDesc
    external: bool = False
    external_handle: Any = None
    is_output: bool = False


@dataclass(frozen=True)
class ResourceAccess:
    """Single resource read or write declared by a pass."""

    handle_id: int
    usage: ResourceUsage


@dataclass
class PassNode:
    """Graph pass node holding typed accesses and execution callback."""

    pass_id: int
    name: str
    execute_fn: Callable[[Any], None] | None = None
    side_effect: bool = False
    accesses: list[ResourceAccess] = field(default_factory=list)


@dataclass(frozen=True)
class ResourceLifetime:
    """Inclusive pass-index interval during which a transient resource must stay resident."""

    handle_id: int
    first_pass_idx: int
    last_pass_idx: int


@dataclass(frozen=True)
class CompiledPass:
    """Ordered pass entry inside a compiled RenderGraph."""

    exec_index: int
    node: PassNode
    acquires: tuple[int, ...]
    releases: tuple[int, ...]
    barriers: tuple[tuple[int, ResourceUsage], ...]


@dataclass(frozen=True)
class CompiledGraph:
    """Compiled RenderGraph execution schedule, culled pass names, and lifetimes."""

    resources: dict[int, ResourceHandle]
    passes: tuple[CompiledPass, ...]
    culled_passes: tuple[str, ...]
    lifetimes: dict[int, ResourceLifetime]


class PassBuilder:
    """Fluent & context-managed helper for declaring pass reads and writes."""

    def __init__(self, graph: "RenderGraph", node: PassNode) -> None:
        self._graph = graph
        self._node = node

    def __enter__(self) -> "PassBuilder":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        return None

    def access(self, handle: ResourceHandle, usage: ResourceUsage) -> "PassBuilder":
        self._node.accesses.append(ResourceAccess(handle.resource_id, usage))
        return self

    def read_texture(self, handle: ResourceHandle, usage: ResourceUsage = ResourceUsage.SAMPLED) -> "PassBuilder":
        return self.access(handle, usage)

    def write_color(self, handle: ResourceHandle) -> "PassBuilder":
        return self.access(handle, ResourceUsage.COLOR_ATTACHMENT)

    def write_depth(self, handle: ResourceHandle) -> "PassBuilder":
        return self.access(handle, ResourceUsage.DEPTH_ATTACHMENT)

    def read_buffer(self, handle: ResourceHandle, usage: ResourceUsage = ResourceUsage.STORAGE_READ) -> "PassBuilder":
        return self.access(handle, usage)

    def write_buffer(self, handle: ResourceHandle, read_write: bool = False) -> "PassBuilder":
        usage = ResourceUsage.STORAGE_READ_WRITE if read_write else ResourceUsage.STORAGE_WRITE
        return self.access(handle, usage)

    def write_image(self, handle: ResourceHandle, read_write: bool = False) -> "PassBuilder":
        usage = ResourceUsage.STORAGE_READ_WRITE if read_write else ResourceUsage.STORAGE_WRITE
        return self.access(handle, usage)


class RenderGraph:
    """Declarative frame graph constructing hazard edges, pass culling, and memory aliasing."""

    def __init__(self) -> None:
        self._resources: dict[int, ResourceHandle] = {}
        self._passes: list[PassNode] = []
        self._next_resource_id = 1
        self._outputs: set[int] = set()

    def create_texture(self, name: str, desc: TextureDesc) -> ResourceHandle:
        rid = self._next_resource_id
        self._next_resource_id += 1
        handle = ResourceHandle(rid, name, "texture", desc, external=False)
        self._resources[rid] = handle
        return handle

    def create_buffer(self, name: str, desc: BufferDesc) -> ResourceHandle:
        rid = self._next_resource_id
        self._next_resource_id += 1
        handle = ResourceHandle(rid, name, "buffer", desc, external=False)
        self._resources[rid] = handle
        return handle

    def import_texture(
        self,
        name: str,
        desc: TextureDesc,
        external_handle: Any,
        *,
        is_output: bool = True,
    ) -> ResourceHandle:
        rid = self._next_resource_id
        self._next_resource_id += 1
        handle = ResourceHandle(
            rid,
            name,
            "texture",
            desc,
            external=True,
            external_handle=external_handle,
            is_output=is_output,
        )
        self._resources[rid] = handle
        if is_output:
            self._outputs.add(rid)
        return handle

    def import_buffer(
        self,
        name: str,
        desc: BufferDesc,
        external_handle: Any,
        *,
        is_output: bool = False,
    ) -> ResourceHandle:
        rid = self._next_resource_id
        self._next_resource_id += 1
        handle = ResourceHandle(
            rid,
            name,
            "buffer",
            desc,
            external=True,
            external_handle=external_handle,
            is_output=is_output,
        )
        self._resources[rid] = handle
        if is_output:
            self._outputs.add(rid)
        return handle

    def mark_output(self, handle: ResourceHandle) -> None:
        """Pin a resource as an observable graph output to keep its producers alive."""
        self._outputs.add(handle.resource_id)

    def add_pass(
        self,
        name: str,
        execute_fn: Callable[[Any], None] | None = None,
        *,
        side_effect: bool = False,
    ) -> PassBuilder:
        node = PassNode(
            pass_id=len(self._passes),
            name=name,
            execute_fn=execute_fn,
            side_effect=side_effect,
        )
        self._passes.append(node)
        return PassBuilder(self, node)

    def compile(self) -> CompiledGraph:
        """Topologically sort passes, cull dead passes, and compute aliasing lifetimes."""
        n = len(self._passes)
        adj: list[set[int]] = [set() for _ in range(n)]
        indeg = [0] * n

        def _add_edge(src: int, dst: int) -> None:
            if src != dst and dst not in adj[src]:
                adj[src].add(dst)
                indeg[dst] += 1

        # Construct RAW, WAW, and WAR edges per resource timeline.
        # For transient resources, readers declared before the first writer
        # bind to that first writer (producer-first); external resources may
        # already hold initial data before their first writer.
        writers_by_res: dict[int, list[int]] = {}
        reads_by_res: dict[int, list[int]] = {}
        for pid, node in enumerate(self._passes):
            for access in node.accesses:
                rid = access.handle_id
                if access.usage.is_write:
                    writers_by_res.setdefault(rid, []).append(pid)
                elif access.usage.is_read:
                    reads_by_res.setdefault(rid, []).append(pid)

        for rid, writers in writers_by_res.items():
            # WAW chain in declaration order
            for i in range(len(writers) - 1):
                _add_edge(writers[i], writers[i + 1])

        for rid, readers in reads_by_res.items():
            writers = writers_by_res.get(rid, [])
            if not writers:
                continue
            res = self._resources[rid]
            for rpid in readers:
                # Find latest writer declared strictly before rpid
                prev_idx = -1
                for wi, wpid in enumerate(writers):
                    if wpid < rpid:
                        prev_idx = wi
                    else:
                        break
                if prev_idx >= 0:
                    _add_edge(writers[prev_idx], rpid)
                    if prev_idx + 1 < len(writers):
                        _add_edge(rpid, writers[prev_idx + 1])
                else:
                    # Reader declared before writers[0]
                    if res.external:
                        _add_edge(rpid, writers[0])
                    else:
                        _add_edge(writers[0], rpid)
                        if len(writers) > 1:
                            _add_edge(rpid, writers[1])

        # Seed liveness from side-effect passes and passes touching exported outputs.
        live = [False] * n
        stack: list[int] = []
        for pid, node in enumerate(self._passes):
            writes_output = any(
                acc.usage.is_write and acc.handle_id in self._outputs
                for acc in node.accesses
            )
            if node.side_effect or writes_output:
                live[pid] = True
                stack.append(pid)

        rev_adj: list[set[int]] = [set() for _ in range(n)]
        for src in range(n):
            for dst in adj[src]:
                rev_adj[dst].add(src)

        while stack:
            cur = stack.pop()
            for pred in rev_adj[cur]:
                if not live[pred]:
                    live[pred] = True
                    stack.append(pred)

        # Deterministic Kahn topological sort (lowest pass_id ready first).
        ready = [pid for pid in range(n) if indeg[pid] == 0]
        heapq.heapify(ready)
        topo: list[int] = []
        while ready:
            pid = heapq.heappop(ready)
            topo.append(pid)
            for nxt in adj[pid]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    heapq.heappush(ready, nxt)

        if len(topo) != n:
            raise RuntimeError("Cycle detected in RenderGraph dependencies")

        surviving = [self._passes[pid] for pid in topo if live[pid]]
        culled = tuple(self._passes[pid].name for pid in topo if not live[pid])

        # Compute inclusive lifetime spans across surviving execution indices.
        span_first: dict[int, int] = {}
        span_last: dict[int, int] = {}
        for exec_idx, node in enumerate(surviving):
            for acc in node.accesses:
                res = self._resources[acc.handle_id]
                if res.external:
                    continue
                if res.resource_id not in span_first:
                    span_first[res.resource_id] = exec_idx
                span_last[res.resource_id] = exec_idx

        lifetimes = {
            rid: ResourceLifetime(rid, span_first[rid], span_last[rid])
            for rid in span_first
        }

        acquires_at: dict[int, list[int]] = {}
        releases_at: dict[int, list[int]] = {}
        for rid, lt in lifetimes.items():
            acquires_at.setdefault(lt.first_pass_idx, []).append(rid)
            releases_at.setdefault(lt.last_pass_idx, []).append(rid)

        last_usage: dict[int, ResourceUsage] = {}
        compiled_passes: list[CompiledPass] = []
        for exec_idx, node in enumerate(surviving):
            barriers: list[tuple[int, ResourceUsage]] = []
            seen_barriers: set[int] = set()
            for acc in node.accesses:
                prev = last_usage.get(acc.handle_id)
                if prev != acc.usage and acc.handle_id not in seen_barriers:
                    barriers.append((acc.handle_id, acc.usage))
                    seen_barriers.add(acc.handle_id)
                last_usage[acc.handle_id] = acc.usage
            compiled_passes.append(
                CompiledPass(
                    exec_index=exec_idx,
                    node=node,
                    acquires=tuple(sorted(acquires_at.get(exec_idx, ()))),
                    releases=tuple(sorted(releases_at.get(exec_idx, ()))),
                    barriers=tuple(barriers),
                )
            )

        return CompiledGraph(
            resources=dict(self._resources),
            passes=tuple(compiled_passes),
            culled_passes=culled,
            lifetimes=lifetimes,
        )
