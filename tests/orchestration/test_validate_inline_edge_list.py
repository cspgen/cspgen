"""
Tests for validate_inline_edge_list() (_parse_slug() covered implicitly).

Coverage:
  - Clean path: valid edges return instance registry
  - Scale constraint: scale=0, scale<0, non-int scale
  - Check 1 (slug syntax): malformed slug
  - Check 2 (type consistency): conflicting bare type for same u_id
  - Check 3 (port casing): out-port lowercase, in-port uppercase; no-port slug skipped
  - Check 4 (mnemonic-axis): wrong mnemonic for axis; no mnemonic tag skips check
  - Check 5 (registry membership): unregistered theory type
  - Check 6 (dimension compatibility): incompatible dim pair; None dim skips check
  - Return value: instance registry maps u_id -> bare_type
"""
import pytest

from theories.interlock import (
    ConflictingTypeError,
    DimensionMismatchError,  # inherits ValueError directly, not MacroDAGValidationError
    MacroDAGValidationError,
    MnemonicAxisMismatchError,
    PortDirectionError,
    ScaleConstraintError,
    UnregisteredPortError,
    UnregisteredTheoryError,
    validate_inline_edge_list,
)
from theories.macro_dag import MacroDAG

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _edge(from_slug: str, to_slug: str, **kwargs) -> dict:
    return {"from": from_slug, "to": to_slug, **kwargs}


# ---------------------------------------------------------------------------
# Clean path
# ---------------------------------------------------------------------------

def test_valid_single_edge_returns_registry():
    edges = [_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline")]
    registry = validate_inline_edge_list(edges)
    assert registry == {"1": "T1.2", "2": "T2.2a"}


def test_valid_two_edges_same_instances():
    # u1 and u2 appear in both edges; types must stay consistent.
    # Second edge uses dependencies (dim=None) so the dimension check is skipped.
    edges = [
        _edge("u1:T1.2.Min_solution_steps",   "u2:T2.2a.deadline"),
        _edge("u1:T1.2.Shortest_path_count", "u2:T2.2a.dependencies"),
    ]
    registry = validate_inline_edge_list(edges)
    assert registry["1"] == "T1.2"
    assert registry["2"] == "T2.2a"


def test_duplicate_destination_rejected_before_either_source_can_overwrite_it():
    edges = [
        _edge("u1:T3.1.True_count", "u3:T1.2b.budget"),
        _edge("u2:T3.1.True_count", "u3:T1.2b.budget"),
    ]
    units = {"u1:T3.1": {}, "u2:T3.1": {}, "u3:T1.2b": {}}
    with pytest.raises(MacroDAGValidationError, match=r"u3:T1\.2b\.budget"):
        validate_inline_edge_list(edges)
    with pytest.raises(MacroDAGValidationError, match=r"u3:T1\.2b\.budget"):
        MacroDAG.from_edge_list(edges[::-1], units)


def test_valid_no_port_slug():
    # Slugs without port component are legal; casing check is skipped
    edges = [_edge("u1:T1.2", "u2:T2.2a")]
    registry = validate_inline_edge_list(edges)
    assert registry == {"1": "T1.2", "2": "T2.2a"}


def test_mnemonic_does_not_create_a_second_input_port():
    edges = [
        _edge("u1:T3.1.True_count", "u3:T1.2b.budget"),
        _edge("u2:T3.1.True_count", "u3:T1_excl.2b.budget"),
    ]
    with pytest.raises(MacroDAGValidationError, match="Duplicate input port"):
        validate_inline_edge_list(edges)


def test_valid_mnemonic_tag():
    # T1_excl (axis 1 Exclusion) and T2_prec (axis 2 Precedence) are valid mnemonics.
    # Min_solution_steps (STEP_COUNT) -> deadline (TEMPORAL_BUDGET) is a compatible dimension pair.
    edges = [_edge("u1:T1_excl.2.Min_solution_steps", "u2:T2_prec.2a.deadline")]
    registry = validate_inline_edge_list(edges)
    assert registry["1"] == "T1.2"
    assert registry["2"] == "T2.2a"


def test_valid_variant_suffix():
    edges = [_edge("u1:T2.2b.Antichain_size", "u2:T1.2.capacity")]
    registry = validate_inline_edge_list(edges)
    assert registry["1"] == "T2.2b"
    assert registry["2"] == "T1.2"


def test_valid_explicit_scale():
    edges = [_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline", scale=2)]
    registry = validate_inline_edge_list(edges)
    assert registry == {"1": "T1.2", "2": "T2.2a"}


def test_empty_edge_list_returns_empty_registry():
    assert validate_inline_edge_list([]) == {}


# ---------------------------------------------------------------------------
# Scale constraint
# ---------------------------------------------------------------------------

def test_scale_zero_raises():
    with pytest.raises(ScaleConstraintError, match="scale=0"):
        validate_inline_edge_list([_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline", scale=0)])


def test_scale_negative_accepted():
    # scale < 0 is valid for upper-bound convention (e.g. BUDGET_CONSUMPTION)
    result = validate_inline_edge_list([_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline", scale=-1)])
    assert result is not None


def test_scale_non_int_raises():
    with pytest.raises(ScaleConstraintError, match="non-zero int"):
        validate_inline_edge_list([_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline", scale=1.5)])


def test_scale_bool_raises():
    # bool is a subclass of int; True would pass isinstance(scale, int) without the bool guard
    with pytest.raises(ScaleConstraintError, match="got True"):
        validate_inline_edge_list([_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline", scale=True)])


# ---------------------------------------------------------------------------
# Check 1: slug syntax
# ---------------------------------------------------------------------------

def test_malformed_from_slug_raises():
    with pytest.raises(MacroDAGValidationError, match="Malformed slug"):
        validate_inline_edge_list([_edge("bad_slug", "u2:T2.2a.deadline")])


def test_malformed_to_slug_raises():
    with pytest.raises(MacroDAGValidationError, match="Malformed slug"):
        validate_inline_edge_list([_edge("u1:T1.2.Min_solution_steps", "not-a-slug")])


def test_at_sigil_rejected():
    with pytest.raises(MacroDAGValidationError, match="Malformed slug"):
        validate_inline_edge_list([_edge("u1:T1.2.Min_solution_steps", "u2:T2.2@deadline")])


# ---------------------------------------------------------------------------
# Check 2: type consistency
# ---------------------------------------------------------------------------

def test_conflicting_type_raises():
    edges = [
        _edge("u1:T1.2.Min_solution_steps",      "u2:T2.2a.deadline"),
        _edge("u1:T2.1.Order",       "u3:T2.2a.entities"),  # u1 now claims T2.1
    ]
    with pytest.raises(ConflictingTypeError, match="u1"):
        validate_inline_edge_list(edges)


def test_mnemonic_stripped_before_consistency_check():
    # T1_excl.2 and T1.2 must normalize to the same bare_type T1.2.
    # Second edge uses dependencies (dim=None) so the dimension check is skipped.
    edges = [
        _edge("u1:T1_excl.2.Min_solution_steps", "u2:T2.2a.deadline"),
        _edge("u1:T1.2.Shortest_path_count",    "u3:T2.2a.dependencies"),
    ]
    registry = validate_inline_edge_list(edges)
    assert registry["1"] == "T1.2"


# ---------------------------------------------------------------------------
# Check 3: port casing
# ---------------------------------------------------------------------------

def test_out_port_lowercase_raises():
    with pytest.raises(PortDirectionError, match="Out-port"):
        validate_inline_edge_list([_edge("u1:T1.2.l_min", "u2:T2.2a.deadline")])


def test_in_port_uppercase_raises():
    with pytest.raises(PortDirectionError, match="In-port"):
        validate_inline_edge_list([_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.Deadline")])


def test_no_port_slug_skips_casing_check():
    # u1:T1.2 has no port; casing check must not fire
    edges = [_edge("u1:T1.2", "u2:T2.2a")]
    validate_inline_edge_list(edges)  # must not raise


# ---------------------------------------------------------------------------
# Check 4: mnemonic-axis consistency
# ---------------------------------------------------------------------------

def test_wrong_mnemonic_for_axis_raises():
    # T1 Exclusion axis, but _prec is the T2 Precedence mnemonic
    with pytest.raises(MnemonicAxisMismatchError, match="excl"):
        validate_inline_edge_list([_edge("u1:T1_prec.2.Min_solution_steps", "u2:T2.2a.deadline")])


def test_correct_mnemonic_passes():
    edges = [_edge("u1:T1_excl.2.Min_solution_steps", "u2:T2_prec.2a.deadline")]
    validate_inline_edge_list(edges)  # must not raise


def test_no_mnemonic_tag_skips_mnemonic_check():
    # Simplest: an axis in the map with no mnemonic at all passes silently
    edges = [_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline")]  # no mnemonic - always passes
    validate_inline_edge_list(edges)


# ---------------------------------------------------------------------------
# Check 5: registry membership
# ---------------------------------------------------------------------------

def test_unregistered_theory_raises():
    with pytest.raises(UnregisteredTheoryError, match="T9.9"):
        validate_inline_edge_list([_edge("u1:T9.9.Some_port", "u2:T2.2a.deadline")])


def test_registered_variant_passes():
    # T2.2b is in the registry
    edges = [_edge("u1:T2.2b.Antichain_size", "u2:T1.2.capacity")]
    validate_inline_edge_list(edges)  # must not raise


# ---------------------------------------------------------------------------
# Check 6: dimension compatibility
# ---------------------------------------------------------------------------

def test_incompatible_dimensions_raises():
    # T1.2.Shortest_path_count has dim=MULTIPLICITY; T2.2a.deadline has dim=TEMPORAL_BUDGET
    # (MULTIPLICITY, TEMPORAL_BUDGET) is NOT in DIMENSION_COMPATIBILITY
    with pytest.raises(DimensionMismatchError, match="multiplicity"):
        validate_inline_edge_list([_edge("u1:T1.2.Shortest_path_count", "u2:T2.2a.deadline")])


def test_compatible_dimensions_pass():
    # T1.2.Min_solution_steps -> STEP_COUNT; T2.2a.deadline -> TEMPORAL_BUDGET
    # (STEP_COUNT, TEMPORAL_BUDGET) IS in DIMENSION_COMPATIBILITY
    edges = [_edge("u1:T1.2.Min_solution_steps", "u2:T2.2a.deadline")]
    validate_inline_edge_list(edges)  # must not raise


def test_none_dim_skips_dimension_check():
    # T1.2.ports_out["Shortest_path_count"] has dim=MULTIPLICITY, but T2.2a ports_in["dependencies"]
    # has dim=None - the check must be skipped, not raise
    edges = [_edge("u1:T1.2.Shortest_path_count", "u2:T2.2a.dependencies")]
    # Shortest_path_count dim=MULTIPLICITY, dependencies dim=None -> skip check
    validate_inline_edge_list(edges)  # must not raise


def test_no_port_slug_skips_dimension_check():
    edges = [_edge("u1:T1.2", "u2:T2.2a")]
    validate_inline_edge_list(edges)  # must not raise


# ---------------------------------------------------------------------------
# T3.2 (temporal_clause_logic) slug, mnemonic, port, and dim=None checks
# ---------------------------------------------------------------------------


def test_t32_registered_ports_and_dim_none_skip():
    # T3.2 out-port Model and in-ports propositions, clauses, horizon all have dim=None,
    # so dimension compatibility checks are skipped even from MULTIPLICITY out-ports.
    edges = [
        _edge("u1:T3.2.Model", "u2:T3.2.propositions"),
        _edge("u1:T3.2.Model", "u3:T3.2.clauses"),
        _edge("u1:T3.2.Model", "u4:T3.2.horizon"),
        _edge("u5:T1.2.Shortest_path_count", "u2:T3.2.horizon"),
    ]
    registry = validate_inline_edge_list(edges)
    assert registry == {
        "1": "T3.2",
        "2": "T3.2",
        "3": "T3.2",
        "4": "T3.2",
        "5": "T1.2",
    }


def test_t32_mnemonic_normalization():
    edges = [
        _edge("u1:T3_impl.2.Model", "u2:T3.2.horizon"),
        _edge("u1:T3.2.Model", "u3:T3_impl.2.clauses"),
    ]
    registry = validate_inline_edge_list(edges)
    assert registry == {"1": "T3.2", "2": "T3.2", "3": "T3.2"}


def test_t32_true_count_to_t11_k_passes():
    # T3.2.True_count (CARDINALITY) -> T1.1.k (SPATIAL_CAPACITY) is a compatible pair
    registry = validate_inline_edge_list([_edge("u1:T3.2.True_count", "u2:T1.1.k")])
    assert registry == {"1": "T3.2", "2": "T1.1"}


def test_t32_unregistered_port_raises():
    with pytest.raises(UnregisteredPortError, match="Unknown_port"):
        validate_inline_edge_list([_edge("u1:T3.2.Unknown_port", "u2:T1.1.k")])
