"""
Solver for step_precedence puzzles.

A step_precedence puzzle is a DAG G = (V, E). A valid solution is any
topological ordering of G. The puzzle is SAT iff G is acyclic; UNSAT iff
G contains a directed cycle.

No Z3, no BFS - the entire solver is pure NetworkX:
  nx.topological_sort     -> one valid ordering (SAT)
  nx.all_topological_sorts -> count of valid orderings N_ord (SAT)
  nx.dag_longest_path_length -> critical path length CP(G) (SAT)
  nx.find_cycle           -> directed cycle certificate (UNSAT)

StepPrecedenceTheory is the public TheoryBase subclass used by the pipeline.
"""

import copy
import json
from typing import Any

import networkx as nx

from cspgen._paths import prompts_dir
from theories.base import SolveResult, SpecContractError, TheoryBase
from theories.step_precedence.constants import N_ORD_CAP, N_ORD_CAP_STR
from theories.step_precedence.prefilter import build_dependency_graph, prefilter
from theories.step_precedence.replay_validator import replay_validator
from theories.step_precedence.valid_state import valid_state, validate_semantics

_SPEC_REQUIRED = frozenset({"entities", "dependencies"})
_VOCAB_DIR = prompts_dir() / "step_precedence" / "vocab"


def _validate_solver_spec(spec: dict[str, Any], context: str) -> None:
    """Boundary schema, semantics, and relational validation for step_precedence (R7/P6.6)."""
    if not isinstance(spec, dict):
        raise ValueError(f"{context}: spec must be a dict, got {type(spec).__name__}")
    missing = _SPEC_REQUIRED - spec.keys()
    if missing:
        raise KeyError(f"{context}: spec missing required keys {sorted(missing, key=str)}")
    validate_semantics(spec)

    entities = spec["entities"]
    dependencies = spec["dependencies"]
    if not isinstance(entities, list):
        raise ValueError(f"{context}: 'entities' must be a list, got {type(entities).__name__}")
    if not isinstance(dependencies, list):
        raise ValueError(
            f"{context}: 'dependencies' must be a list, got {type(dependencies).__name__}"
        )
    if not entities:
        raise ValueError(f"{context}: 'entities' must be non-empty")

    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"{context}: entities contain unhashable element: {err}") from err
    if len(entity_set) != len(entities):
        duplicates = {x for x in entities if entities.count(x) > 1}
        raise ValueError(
            f"{context}: entities must be unique; duplicates: {sorted(duplicates, key=str)}"
        )

    for dep in dependencies:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(
                f"{context}: each dependency must be a 2-element list [before, after]; got {dep!r}"
            )
        a, b = dep
        try:
            a_in = a in entity_set
            b_in = b in entity_set
        except TypeError as err:
            raise ValueError(
                f"{context}: dependency endpoints must be hashable: {dep!r}"
            ) from err
        if not (a_in and b_in):
            missing_entities = [x for x in (a, b) if x not in entity_set]
            raise ValueError(
                f"{context}: dependency [{a!r}, {b!r}] references {missing_entities!r} "
                "which is not in entities"
            )


def load_vocab(domain: str) -> list[str]:
    path = _VOCAB_DIR / f"{domain}.json"
    if not path.exists():
        available = sorted(p.stem for p in _VOCAB_DIR.glob("*.json"))
        raise FileNotFoundError(
            f"Vocab '{domain}' not found in {_VOCAB_DIR}. "
            f"Available: {', '.join(available)}"
        )
    return json.loads(path.read_text())["entities"]


def build_vocab_name_map(spec: dict, vocab_names: list[str]) -> dict[str, str]:
    """Build an entity-to-vocab mapping for a step_precedence spec.

    Uses topological sort order for acyclic graphs so earlier vocab entries
    map to earlier nodes in the DAG. Falls back to spec entity declaration
    order when the graph contains a cycle (e.g. an UNSAT twin).
    """
    n = len(spec["entities"])
    if len(vocab_names) < n:
        raise ValueError(
            f"Vocab has {len(vocab_names)} names but spec needs {n}. "
            f"Use --n <= {len(vocab_names)} or add entries to the vocab file."
        )
    G = nx.DiGraph()
    G.add_nodes_from(spec["entities"])
    for a, b in spec["dependencies"]:
        G.add_edge(a, b)
    try:
        order = list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        order = list(spec["entities"])
    return {order[i]: vocab_names[i] for i in range(n)}


def apply_vocab(
    spec: dict,
    vocab_names: list[str],
    *,
    name_map: dict[str, str] | None = None,
) -> dict:
    """Substitute step_N entity names with domain-specific names.

    Names are assigned in topological sort order for DAGs (causally coherent
    naming), or declaration order when the graph is cyclic. Pass name_map to
    reuse a paired SAT twin's mapping for its cyclic UNSAT twin.
    """
    if name_map is None:
        name_map = build_vocab_name_map(spec, vocab_names)
    else:
        missing = [e for e in spec["entities"] if e not in name_map]
        if missing:
            raise ValueError(
                f"name_map is missing mappings for entities: {sorted(missing, key=str)}"
            )
    result = copy.deepcopy(spec)
    result["entities"] = [name_map[e] for e in spec["entities"]]
    result["dependencies"] = [[name_map[a], name_map[b]] for a, b in spec["dependencies"]]
    if isinstance(result.get("Order"), list):
        result["Order"] = [name_map[e] for e in result["Order"]]
    unsat = result.get("unsat_certificate", {})
    if isinstance(unsat, dict) and "cycle" in unsat:
        result["unsat_certificate"] = {
            **unsat,
            "cycle": [[name_map[a], name_map[b]] for a, b in unsat["cycle"]],
        }
    unsat_twin = result.get("unsat_twin")
    if isinstance(unsat_twin, dict):
        result["unsat_twin"] = {
            **unsat_twin,
            "entities": [name_map[e] for e in unsat_twin["entities"]],
            "dependencies": [
                [name_map[a], name_map[b]] for a, b in unsat_twin["dependencies"]
            ],
        }
    return result

def _count_orderings(G: nx.DiGraph) -> int | str:
    count = 0
    for _ in nx.all_topological_sorts(G):
        count += 1
        if count > N_ORD_CAP:
            return N_ORD_CAP_STR
    return count


class StepPrecedenceTheory(TheoryBase):

    def prefilter(self, spec: dict) -> bool:
        return prefilter(spec)

    def valid_state(self, spec: dict, state: dict) -> bool:
        return valid_state(spec, state)

    def validate_boundary_conditions(self, spec: dict) -> None:
        try:
            _validate_solver_spec(spec, "validate_boundary_conditions")
        except SpecContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecContractError(
                f"spec structure invalid at boundary check: {exc}"
            ) from exc

    def solve(self, spec: dict) -> SolveResult:
        _validate_solver_spec(spec, "solve")
        G = build_dependency_graph(spec)

        if nx.is_directed_acyclic_graph(G):
            ordering = list(nx.topological_sort(G))
            N_ord = _count_orderings(G)
            ell = nx.dag_longest_path_length(G)
            formal_record = {
                "is_dag": True,
                "N_ord": N_ord,
                "Order": ordering,
                "longest_path_hops": ell,
                "sat_certificate": "SAT",
                "unsat_certificate": None,
            }
            return SolveResult(
                sat=True,
                model={"Order": ordering},
                formal_record=formal_record,
            )

        # UNSAT path: graph contains a cycle
        cycle = nx.find_cycle(G)
        cycle_edges = [[u, v] for u, v in cycle]
        formal_record = {
            "is_dag": False,
            "N_ord": None,
            "Order": None,
            "longest_path_hops": None,
            "sat_certificate": None,
            "unsat_certificate": {
                "type": "cycle",
                "cycle": cycle_edges,
                "proof": (
                    f"directed cycle of length {len(cycle_edges)} - "
                    "no linear ordering can satisfy all edges simultaneously"
                ),
            },
        }
        return SolveResult(sat=False, model=None, formal_record=formal_record)

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        self._require_unit_deficit(deficit)
        _validate_solver_spec(spec, "make_twin")
        G = build_dependency_graph(spec)
        if not nx.is_directed_acyclic_graph(G):
            raise ValueError("make_twin: spec is already cyclic")
        if G.number_of_edges() == 0:
            raise ValueError(
                "make_twin: dependency graph has no edges - "
                "no back-edge can be added to close a cycle"
            )
        for u in nx.topological_sort(G):
            for v in sorted(nx.descendants(G, u), key=str):
                if not G.has_edge(v, u):
                    twin = copy.deepcopy(spec)
                    twin["dependencies"].append([v, u])
                    return twin
        raise ValueError("make_twin: no back-edge candidate found")

    def make_unconstrained(self, spec: dict) -> dict:
        # step_precedence has no capacity scalar; the SAT condition is structural
        # (acyclicity). There is nothing to unconstrain - return spec unchanged.
        return copy.deepcopy(spec)

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return replay_validator(spec, model)

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
        try:
            for spec in (spec_orig, spec_extr):
                _validate_solver_spec(spec, "equivalence_check")
        except (KeyError, TypeError, ValueError):
            return False

        if set(spec_orig["entities"]) != set(spec_extr["entities"]):
            return False

        try:
            G_orig_raw = build_dependency_graph(spec_orig)
            G_extr_raw = build_dependency_graph(spec_extr)
            if not nx.is_directed_acyclic_graph(G_orig_raw) or not nx.is_directed_acyclic_graph(
                G_extr_raw
            ):
                return False
            G_orig = nx.transitive_reduction(G_orig_raw)
            G_extr = nx.transitive_reduction(G_extr_raw)
        except (KeyError, TypeError, ValueError):
            return False

        return set(G_orig.edges()) == set(G_extr.edges())

    # ------------------------------------------------------------------
    # Prose pipeline interface
    # ------------------------------------------------------------------

    def format_template_vars(self, spec: dict, theme_data: dict) -> dict:
        """Return template variable dict for spec_to_prose.wrap()."""
        deps = spec["dependencies"]
        dep_str = "\n".join(f"- {a} must complete before {b}" for a, b in deps) if deps else "(none)"
        return {
            "entities":     ", ".join(str(e) for e in spec["entities"]),
            "dependencies": dep_str,
            "entity_count": len(spec["entities"]),
            "dep_count":    len(deps),
        }

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        from pydantic import BaseModel

        class _StepPrecedenceExtractedSpec(BaseModel):
            theory: str
            entities: list[str]
            dependencies: list[list[str]]

        return _StepPrecedenceExtractedSpec

    def required_fields(self) -> frozenset:
        return frozenset({"entities", "dependencies"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Order", "Ordering_count", "Longest_path_hops"})

    def solve_required_fields(self) -> frozenset:
        return frozenset({'entities', 'dependencies'})

    def has_scalar_bound(self) -> bool:
        return False

    def preprocess_spec(self, spec: dict, cli_args: dict) -> dict:
        """Apply vocab substitution if --vocab DOMAIN was passed."""
        domain = cli_args.get("vocab")
        if not domain:
            return spec
        return apply_vocab(spec, load_vocab(domain))

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        """Return an actionable error code when equivalence_check() returned False."""
        if not isinstance(spec_extr, dict) or not {"entities", "dependencies"}.issubset(
            spec_extr.keys()
        ):
            return "missing_fields"

        try:
            orig_set = set(spec_orig["entities"])
            extr_set = set(spec_extr["entities"])
        except (KeyError, TypeError) as exc:
            return f"invalid_entities: {exc}"

        if orig_set != extr_set:
            added   = extr_set - orig_set
            removed = orig_set - extr_set
            parts = []
            if removed:
                parts.append(f"missing: {sorted(removed, key=str)}")
            if added:
                parts.append(f"extra: {sorted(added, key=str)}")
            return "entity_set_mismatch: " + "; ".join(parts)

        try:
            _validate_solver_spec(spec_orig, "diagnose")
            _validate_solver_spec(spec_extr, "diagnose")
            G_orig_raw = build_dependency_graph(spec_orig)
            G_extr_raw = build_dependency_graph(spec_extr)
            if not nx.is_directed_acyclic_graph(G_orig_raw) or not nx.is_directed_acyclic_graph(
                G_extr_raw
            ):
                return "invalid_dependencies: dependency graph contains a cycle"
            G_orig = nx.transitive_reduction(G_orig_raw)
            G_extr = nx.transitive_reduction(G_extr_raw)
        except (KeyError, TypeError, ValueError) as exc:
            return f"invalid_dependencies: {exc}"

        if set(G_orig.edges()) != set(G_extr.edges()):
            return "edge_set_mismatch: dependency structure does not match after transitive reduction"

        return "equivalence_check_passed_but_diagnose_called"
