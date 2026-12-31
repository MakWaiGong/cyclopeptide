"""[RW-BRIDGE] 把显式子图交叉计划接到 run_joint_search 的 make_attempt。

只接收同一坐标系、同一目录的两个已解码父代。调用方指定切口、接法、
子代顺序和全槽起点。保留区沿用基底坐标，供体区与空槽使用调用方给的起点。
不猜测反应、不补缺失原子，不把供体位置当作固定约束。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json

import torch

from ..chemistry.atom_lineage import inherited_base_atom_indices
from ..chemistry.expansion import AtomGraph, Bond
from ..chemistry.subgraph import Edge, Endpoint, Seam, Unit, UnitGraph, inherit_subgraph
from ..data.joint_catalog import BACKBONE_SOURCE, HT_SOURCE, SS_SOURCE, JointCatalog
from ..flow.joint_dynamics import _context
from .joint_search import (JointEndpointCandidate, JointGlobalAttempt,
                           JointRepairAttempt, _validate_candidate)


@dataclass(frozen=True)
class CrossoverPlan:
    """order 按子代 N→C 顺序列出 (来源角色, 父代构件 ID)，不能用 u0、u1 排序。"""
    remove: frozenset[str]
    take: frozenset[str]
    seams: tuple[Seam, ...]
    order: tuple[tuple[str, str], ...]
    initial_x: torch.Tensor
    context: dict
    seed: int
    max_step: float
    max_model_calls: int


def _units(graph: AtomGraph) -> UnitGraph:
    # [RW-BRIDGE 1] 从已解码的原子图取出构件和跨构件的连接。
    units, edges = {}, []
    for atom in graph.atoms:
        if atom.unit not in units:
            ports = ('N', 'C', 'SG') if atom.unit_template == 'CYS' else ('N', 'C')
            units[atom.unit] = Unit(atom.unit, atom.unit_template, atom.unit_stereochemistry, ports)
    for bond in graph.bonds:
        if bond.origin_kind == 'connection':
            a, b = graph.atoms[bond.first], graph.atoms[bond.second]
            edges.append(Edge(Endpoint(a.unit, a.name), Endpoint(b.unit, b.name), bond.source))
    return UnitGraph(tuple(units.values()), tuple(edges))


def _child_atoms(parents, result):
    # [RW-BRIDGE 2] 只搬运已有的原子和内部键。跨构件的键以交叉结果为准。
    names = {(o.parent_role, o.parent_unit): o.child for o in result.lineage.units}
    atoms, bonds, ports = [], [], {}
    for role, parent in parents.items():
        indices = {}
        for atom in parent.graph.atoms:
            unit = names.get((role, atom.unit))
            if unit is None:
                continue
            indices[atom.index] = ports[unit, atom.name] = len(atoms)
            atoms.append(replace(atom, index=len(atoms), unit=unit))
        for bond in parent.graph.bonds:
            if bond.origin_kind == 'template' and bond.first in indices:
                bonds.append(replace(bond, first=indices[bond.first], second=indices[bond.second]))
    for edge in result.graph.edges:
        a, b = edge.first, edge.second
        if edge.rule not in (BACKBONE_SOURCE, HT_SOURCE, SS_SOURCE):
            raise ValueError('unsupported joint connection rule')
        bonds.append(Bond(ports[a.unit, a.port], ports[b.unit, b.port], 1., edge.rule, 'connection'))
    return AtomGraph(tuple(atoms), tuple(bonds))


def crossover_repair(catalog: JointCatalog, base: JointEndpointCandidate,
                     donor: JointEndpointCandidate, plan: CrossoverPlan) -> JointRepairAttempt:
    """将一次明确指定的交叉转换成固定身份的修复输入。"""
    for parent in (base, donor):
        _validate_candidate(catalog, parent)
    if (base.coordinate_frame != donor.coordinate_frame or
            base.coordinate_unit != 'angstrom' or donor.coordinate_unit != 'angstrom'):
        raise ValueError('parents must share an angstrom coordinate frame')

    # [RW-BRIDGE 3] 交叉得到的新 ID 只代表身份，不能当作序列下标。
    result = inherit_subgraph(_units(base.graph), _units(donor.graph),
                              plan.remove, plan.take, plan.seams)
    origins = {(o.parent_role, o.parent_unit): o.child for o in result.lineage.units}
    if len(plan.order) != len(origins) or set(plan.order) != origins.keys():
        raise ValueError('order must contain each child origin exactly once')
    order = tuple(origins[key] for key in plan.order)
    child = _child_atoms({'base': base, 'donor': donor}, result)

    # [RW-BRIDGE 4] 用现有目录核验原子、主链顺序和闭环，再转换到模型的标准编号。
    tokens = catalog.graph_to_tokens(child, unit_order=order)
    decoded = catalog.decode_endpoint(tokens)
    positions = {unit: i for i, unit in enumerate(order)}
    by_key = {(slot // len(catalog.layout.atom_keys), atom.name): slot
              for atom, slot in zip(decoded.graph.atoms, decoded.slot_indices)}
    slots = tuple(by_key[positions[a.unit], a.name] for a in child.atoms)
    def connections(graph, mapping):
        return {(frozenset((mapping[b.first], mapping[b.second])), b.source)
                for b in graph.bonds if b.origin_kind == 'connection'}
    if connections(child, slots) != connections(decoded.graph, decoded.slot_indices):
        raise ValueError('connection rules disagree with decoded child')

    # [RW-BRIDGE 5] 父代原子行 → 子代原子行 → 子代全槽坐标，保留位置可以移动。
    start = plan.initial_x
    if (not isinstance(start, torch.Tensor) or not start.is_floating_point()
            or tuple(start.shape) != (catalog.layout.num_atom_slots, 3)
            or not torch.isfinite(start).all().item()):
        raise ValueError('initial_x must contain finite floating coordinates for all slots')
    x = start.detach().clone()
    mask = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    retained = inherited_base_atom_indices(base.graph, child, result.lineage)
    if retained:
        rows, source = zip(*sorted(retained.items()))
        dest = [slots[row] for row in rows]
        x[dest] = x.new_tensor([base.coords[i] for i in source])
        mask[dest] = True
    if 'retained_mask' in plan.context or 'retained_positions' in plan.context:
        raise ValueError('retained conditions must come from the current crossover')
    context = _context(dict(plan.context, retained_mask=mask, retained_positions=x.clone()),
                       x, mode='repair')

    # [RW-BRIDGE 6] 留下原始来源和槽位映射，方便回查。采样和评分交回原搜索流程。
    metadata = json.dumps(dict(schema='joint-crossover-v1', lineage=asdict(result.lineage),
                               unit_order=order, child_slots=slots,
                               retained_pairs=sorted(retained.items())), sort_keys=True).encode()
    return JointRepairAttempt(torch.tensor(tokens, dtype=torch.long, device=x.device),
                              decoded.graph, x, context, plan.seed, plan.max_step,
                              plan.max_model_calls, metadata)


def crossover_attempts(catalog, choose):
    """在 run_joint_search 中传入 make_attempt=crossover_attempts(catalog, choose)。

    choose(generation, parents, number) 返回全局生成请求，或针对两个父代的交叉计划。
    parents[0] 是基底，parents[1] 是供体。调用方负责选择切口及初始坐标。
    """
    def make_attempt(generation, parents, number):
        plan = choose(generation, parents, number)
        if type(plan) is JointGlobalAttempt:
            return plan
        if type(plan) is not CrossoverPlan or len(parents) != 2:
            raise ValueError('crossover requires a CrossoverPlan and exactly two parents')
        return crossover_repair(catalog, parents[0], parents[1], plan)
    return make_attempt
