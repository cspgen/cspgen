from dataclasses import dataclass, replace

VALID_LAYOUTS: frozenset[str] = frozenset({"flat", "grouped", "manifest"})


class UnsupportedParameterCombinationError(ValueError):
    pass


@dataclass(frozen=True)
class ProseParameters:
    distribution_level: int = 0
    lexical_mask: str = "explicit"
    thematic_naming: bool = False
    embedding: str = "isolated"
    layout: str = "flat"

    def __post_init__(self) -> None:
        if not isinstance(self.layout, str) or self.layout not in VALID_LAYOUTS:
            raise UnsupportedParameterCombinationError(
                f"Unsupported prose layout: {self.layout!r}. "
                f"Supported layouts: {sorted(VALID_LAYOUTS)}."
            )

    def with_layout(self, layout: str) -> "ProseParameters":
        """Return a copy of this preset with the given layout."""
        return replace(self, layout=layout)


L0_PRESET        = ProseParameters(distribution_level=0, lexical_mask="explicit", thematic_naming=False, embedding="isolated")
L0_THEMED_PRESET = ProseParameters(distribution_level=0, lexical_mask="explicit", thematic_naming=True,  embedding="isolated")
L1_PRESET        = ProseParameters(distribution_level=1, lexical_mask="explicit", thematic_naming=True,  embedding="naturalised")
L2_PRESET        = ProseParameters(distribution_level=2, lexical_mask="masked",   thematic_naming=True,  embedding="naturalised")
L3_PRESET        = ProseParameters(distribution_level=3, lexical_mask="masked",   thematic_naming=True,  embedding="naturalised")
