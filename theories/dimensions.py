"""
Dimensional port typing for the Macro-DAG interlock layer.

Dimension enum: closed set of 8 primitives covering all scalar port dimensions
used by the current theory suite (T1-T3 and their Level 2 composites).

DIMENSION_COMPATIBILITY: permitted (from_dim, to_dim) bindings for inject edges.
Pairs absent from this set raise DimensionMismatchError in validate_inline_edge_list().
Identity bindings (same dimension) require no causal primitive.
Cross-dimensional bindings may omit causal_primitive at Stage 1
(validate_inline_edge_list() / MacroDAG.run()) and require a non-empty
causal_primitive at Stage 2 prose rendering (prose/macro_dag_render.py).

MULTIPLICITY appears in no entry as a left element: no mathematically or
narratively grounded downstream role exists for solution multiplicity as a
driving parameter of another unit.

See docs/architecture.md and docs/guides/macro_dag_guide.md.
"""
from enum import Enum


class Dimension(Enum):
    TEMPORAL_BUDGET  = "temporal_budget"    # Deadlines, time bounds - T2.2
    SPATIAL_CAPACITY = "spatial_capacity"   # Slot counts, containers - T1.2
    STEP_COUNT       = "step_count"         # L_min, path length - T1.2, T2.2
    CARDINALITY      = "cardinality"        # Cover size, antichain size - T1.1, T2.2b
    MULTIPLICITY     = "multiplicity"       # N_paths, solution multiplicity - T1.2
    ENTITY_SET       = "entity_set"         # Named objects, tasks, characters - T2.1
    ORDERED_SEQUENCE = "ordered_sequence"   # Topological order, traversal - T2.1
    STATE_ASSIGNMENT = "state_assignment"   # Truth assignments, bank positions - T3.1


DIMENSION_COMPATIBILITY: frozenset[tuple[Dimension, Dimension]] = frozenset({
    # Identity - same-dimension injection; no causal primitive required
    (Dimension.STEP_COUNT,        Dimension.STEP_COUNT),
    (Dimension.TEMPORAL_BUDGET,   Dimension.TEMPORAL_BUDGET),
    (Dimension.SPATIAL_CAPACITY,  Dimension.SPATIAL_CAPACITY),
    (Dimension.CARDINALITY,       Dimension.CARDINALITY),
    (Dimension.ENTITY_SET,        Dimension.ENTITY_SET),
    (Dimension.ORDERED_SEQUENCE,  Dimension.ORDERED_SEQUENCE),
    (Dimension.STATE_ASSIGNMENT,  Dimension.STATE_ASSIGNMENT),
    # Cross-dimensional - permitted; non-empty causal_primitive required at Stage 2 prose rendering
    (Dimension.STEP_COUNT,        Dimension.TEMPORAL_BUDGET),   # path length -> time budget
    (Dimension.CARDINALITY,       Dimension.SPATIAL_CAPACITY),  # cover size -> slot count
    (Dimension.ORDERED_SEQUENCE,  Dimension.ENTITY_SET),        # completion order -> task set
})


class DimensionMismatchError(ValueError):
    """Raised by validate_inline_edge_list() when an inject edge binds incompatible dimensions."""
