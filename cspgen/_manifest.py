"""
Pipeline manifest. Each entry uses JSON Schema for input/output contracts + pipeline metadata.
python3 -m cspgen --schema prints this as JSON.
"""

from typing import Any

STAGES: list[dict[str, Any]] = [
    {
        "name": "explore",
        "description": (
            "[pair_exclusion only] Sweep seeds at a given (tau, n) to learn L_min distribution and suggest "
            "a graded synthesis config. Run before synthesize when targeting a new "
            "(tau, n) pair for the first time."
        ),
        "reads": None,
        "writes": "configs/pair_exclusion/<auto-name>.json  (only with --write)",
        "input_schema": {
            "type": "object",
            "properties": {
                "tau":     {"type": "integer", "description": "Target tau(G)"},
                "n":       {"type": "integer", "description": "Prey count (escort added internally). pair_exclusion only."},
                "seeds":   {"type": "integer", "description": "Seeds to sweep (default: 20)"},
                "budget":  {"type": "integer", "description": "Synthesize budget per seed (default: 200)"},
                "lmin":    {"type": "string",  "description": "Optional L_min window e.g. '9,15'. Omit for unconstrained."},
                "workers": {"type": "integer", "description": "Parallel worker processes (default: 1)"},
                "write":   {"type": "boolean", "description": "Write suggested config to configs/pair_exclusion/"},
                "tier":    {"type": "string",  "enum": ["S", "A", "SA"], "description": "npaths bound tier (default: SA)"},
                "json":    {"type": "boolean", "default": False, "description": "Emit structured JSON result or error envelope to stdout."},
            },
            "required": ["tau", "n"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok":               {"type": "boolean"},
                "tau":              {"type": "integer"},
                "n":                {"type": "integer"},
                "tier":             {"type": "string", "enum": ["S", "A", "SA"]},
                "seeds":            {"type": "integer"},
                "stats":            {"type": "object"},
                "suggested_config": {"type": "object"},
                "config_path":      {"type": "string"},
                "written":          {"type": "boolean"},
                "error_code":       {"type": ["string", "null"]},
                "retryable":        {"type": ["boolean", "null"]},
                "message":          {"type": ["string", "null"]},
                "hint":             {"type": ["string", "null"]},
            },
        },
        "notes": [
            "pair_exclusion only. step_precedence has no explore target.",
            "N semantics: n = prey count (non-escort); total objects = n+1.",
        ],
        "examples": [
            "python3 -m cspgen explore --tau 3 --n 9 --seeds 40 --workers 4",
            "python3 -m cspgen explore --tau 3 --n 9 --seeds 40 --write",
        ],
    },
    {
        "name": "synthesize",
        "description": (
            "Generate one certified puzzle spec via backward synthesis. "
            "Produces a JSON file in generated/{theory}/. "
            "Pass --theory to specify the theory corpus (required)."
        ),
        "reads": "configs/{theory}/<name>.json  (optional, via --config; pair_exclusion only)",
        "writes": "generated/{theory}/...  (path pattern varies by theory; use --output <path> for deterministic agent chaining)",
        "input_schema": {
            "type": "object",
            "properties": {
                "theory":       {"type": "string",  "enum": ["pair_exclusion", "step_precedence", "critical_path_scheduling", "parallel_workflow_cover", "binary_clause_logic", "bipartite_vertex_cover", "weighted_exclusion", "temporal_clause_logic"], "description": "Required. Theory corpus to target."},
                "tau":          {"type": "integer", "description": "[pair_exclusion only] Target tau(G)"},
                "n":            {"type": "integer", "description": "pair_exclusion: prey count (escort added internally). step_precedence: entity count (total). critical_path_scheduling: task count. temporal_clause_logic: proposition count (>= 2)."},
                "config":       {"type": "string",  "description": "[pair_exclusion only] Path to config JSON; inline flags override config values"},
                "lmin":         {"type": "string",  "description": "[pair_exclusion only] Exact int or lo,hi range e.g. '9,15'"},
                "npaths":       {"type": "string",  "description": "[pair_exclusion only] Exact int or lo,hi range e.g. '1,6'"},
                "budget":       {"type": "integer", "description": "Max attempts (default: 1000; 500 for temporal_clause_logic)"},
                "tighten":      {"type": "boolean", "description": "[pair_exclusion only] Greedily add edges after finding valid candidate. Best at tau=2."},
                "prune":        {"type": "boolean", "description": "[pair_exclusion only] After tighten: remove redundant edges. Use with --tighten."},
                "seed":         {"type": "integer", "description": "Fixed seed for reproducibility"},
                "output":       {"type": "string",  "description": "Explicit output path or twin stem (no collision counter). For pair_exclusion, bipartite_vertex_cover, critical_path_scheduling, parallel_workflow_cover, weighted_exclusion, and temporal_clause_logic: writes SAT to <path> and UNSAT to <stem>_unsat.json. For binary_clause_logic and step_precedence: treats <path> as a twin stem (stripping trailing .json if present) and writes <stem>_sat.json and <stem>_unsat.json. Under --json, output_path and unsat_output_path report the exact paths written."},
                "name":         {"type": "string",  "description": "[pair_exclusion only] Output filename stem (auto-increments on collision)"},
                "workers":      {"type": "integer", "description": "[pair_exclusion only] Parallel workers (seed-racing without --tighten; parallel tighten with it)"},
                "npaths_cap":   {"type": "integer", "description": "[pair_exclusion only]"},
                "max_degree":   {"type": "integer", "description": "[pair_exclusion only]"},
                "edge_range":   {"type": "string",  "description": "[pair_exclusion only] lo,hi edge count range"},
                "dedup":        {"type": "boolean", "description": "[pair_exclusion only]"},
                "n_ord":        {"type": "string",  "description": "[step_precedence only] Target N_ord (number of topological orderings): exact int or inclusive range 'lo,hi' e.g. '3,20'. Use 1 for a chain (exactly one ordering). Use '>10000' for the capped/highly-connected case."},
                "vocab":        {"type": "string",  "description": "[step_precedence only] Domain vocabulary for entity labels"},
                "critical_path_min":       {"type": "integer", "description": "[critical_path_scheduling only] Minimum critical path length"},
                "critical_path_max":       {"type": "integer", "description": "[critical_path_scheduling only] Maximum critical path length"},
                "duration_range": {"type": "string", "description": "[critical_path_scheduling only] Task duration range lo,hi (default: 1,5)"},
                "horizon":      {"type": "integer", "description": "[temporal_clause_logic only] Time horizon T in 1..5 (steps 0..T)"},
                "target_true_count": {"type": "integer", "description": "[binary_clause_logic, temporal_clause_logic] Target count of True assignments in the unique SAT model (0..n for binary_clause_logic; 1..n*(horizon+1)-1 for temporal_clause_logic)."},
                "target_tau":   {"type": "integer", "description": "[bipartite_vertex_cover only] Target minimum vertex cover size tau (default: 2, frontier: at least 10, adjusted for degree-constrained generation)."},
                "target_cut_weight": {"type": "number", "description": "[weighted_exclusion only] Target minimum weighted cover weight."},
                "frontier":     {"type": "boolean", "default": False, "description": "[bipartite_vertex_cover, weighted_exclusion] Require mixed-side covers, Gate 4 and minimum degree >= 3."},
                "min_degree":   {"type": "integer", "minimum": 0, "default": 0, "description": "[bipartite_vertex_cover, weighted_exclusion] Minimum vertex degree."},
                "check_nontriviality": {"type": "boolean", "default": False, "description": "[bipartite_vertex_cover, weighted_exclusion] Enforce the Gate 4 non-triviality window."},
                "max_retries":  {"type": "integer", "description": "[bipartite_vertex_cover, parallel_workflow_cover, weighted_exclusion] Max candidate proposals."},
                "allow_catalog_fallback": {"type": "boolean", "default": False, "description": "[pair_exclusion only] Fall back to planted random sampling when an expected catalog is missing."},
                "from_vector":  {"type": "string",  "description": "[pair_exclusion only] Build canonical graph from 8-vector k3,s12,s23,s13,p1,p2,p3,iso (tau=3 only)."},
                "vector_sample": {"type": "boolean", "default": False, "description": "[pair_exclusion only] Enumerate 8-vectors and iterate shuttle-regime survivors (tau=3 only)."},
                "json":         {"type": "boolean", "default": False, "description": "Emit structured JSON result or error envelope to stdout."},
            },
            "required": ["theory"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok":                {"type": "boolean"},
                "theory":            {"type": "string"},
                "output_path":       {"type": ["string", "null"]},
                "unsat_output_path": {"type": ["string", "null"]},
                "spec":              {"type": "object"},
                "error_code":        {"type": ["string", "null"]},
                "retryable":         {"type": ["boolean", "null"]},
                "message":           {"type": ["string", "null"]},
                "hint":              {"type": ["string", "null"]},
            },
        },
        "notes": [
            "--theory routes to generators/{theory}/backward_synthesizer.py.",
            "N semantics: pair_exclusion n=prey count (total=n+1); step_precedence n=total entity count; critical_path_scheduling n=task count; temporal_clause_logic n=total proposition count.",
            "[pair_exclusion] At tau>=3 use --npaths lo,hi rather than --tighten to target S/A tier.",
            "[pair_exclusion] --tighten without --prune: densest admissible graph. --tighten --prune: minimal equivalent.",
            "[pair_exclusion] stdout: certified spec JSON. stderr: output path line '-> <file>.json'. Path is not on stdout.",
            "For deterministic agent chaining, pass --output <path> (no collision counter). Exact-path theories (pair_exclusion, bipartite_vertex_cover, critical_path_scheduling, parallel_workflow_cover, weighted_exclusion, temporal_clause_logic) write SAT to <path> and UNSAT to <stem>_unsat.json; twin-stem theories (binary_clause_logic, step_precedence) strip a trailing .json suffix if present and write <stem>_sat.json and <stem>_unsat.json. Under --json, output_path and unsat_output_path always match the exact files written.",
            "[step_precedence] --n-ord required: target number of topological orderings - exact int or 'lo,hi' range (e.g. '3,20'). Use 1 for a chain DAG. --output <stem> writes <stem>_sat.json and <stem>_unsat.json.",
            "[critical_path_scheduling] --critical-path-min and --critical-path-max required: bounds on the critical path length.",
            "[binary_clause_logic] n >= 2 (default: sampled); optional --target-true-count in 0..n. Omits disk writes unless --output <stem> is provided, in which case it writes <stem>_sat.json and <stem>_unsat.json.",
            "[temporal_clause_logic] n >= 2, --horizon in 1..5, n*(horizon+1) <= 60, optional --target-true-count in 1..n*(horizon+1)-1, --budget defaults to 500; --output <path> writes SAT to <path> and paired <stem>_unsat.json.",
        ],
        "examples": [
            "python3 -m cspgen synthesize --theory pair_exclusion --tau 2 --n 9 --lmin 11 --tighten --seed 0",
            "python3 -m cspgen synthesize --theory pair_exclusion --tau 3 --n 15 --lmin '11,15' --npaths '1,6' --tighten --prune --workers 4",
            "python3 -m cspgen synthesize --theory pair_exclusion --config configs/pair_exclusion/sa_tier_tau3_n15.json",
            "python3 -m cspgen synthesize --theory pair_exclusion --tau 2 --n 9 --lmin 11 --output /tmp/my_puzzle.json",
            "python3 -m cspgen synthesize --theory step_precedence --n 5 --n-ord 1 --seed 0",
            "python3 -m cspgen synthesize --theory step_precedence --n 8 --n-ord '3,20' --seed 0",
            "python3 -m cspgen synthesize --theory critical_path_scheduling --n 10 --critical-path-min 4 --critical-path-max 7",
            "python3 -m cspgen synthesize --theory temporal_clause_logic --n 3 --horizon 2 --seed 0",
        ],
    },
    {
        "name": "certify-prose",
        "description": (
            "Certify a puzzle spec as natural-language prose via Template-First Cascade "
            "(deterministic template L0-L2 by default; LLM adapt L3+ when targeted -> extract -> equivalence gate). "
            "Model set via PROSE_MODEL env var or --model/--adapt-model/--extract-model flags. "
            "Pass --config PATH to load saved prose parameters from a JSON file."
        ),
        "reads": "generated/{theory}/<spec>.json, specs/{theory}/<spec>.json, or configs/... (via --config)",
        "writes": "generated/prose/<spec_stem>_l<level>.json  (or stdout if --output omitted)",
        "positional_args": ["spec"],
        "input_schema": {
            "type": "object",
            "properties": {
                "spec":              {"type": "string",  "description": "Positional. Path to certified puzzle spec JSON"},
                "config":            {"type": "string",  "description": "Path to saved prose configuration JSON; inline flags override config values"},
                "level":             {"type": "integer", "enum": [0, 1, 2, 3], "description": "Target extraction difficulty level (0-2 deterministic template; 3 LLM adapt)"},
                "target_level":      {"type": "integer", "enum": [0, 1, 2, 3], "description": "Target level override (defaults to --level)"},
                "wrap_mode":         {"type": "string",  "enum": ["cascade", "template", "adapt"], "description": "Prose mode (default: cascade)"},
                "model":             {"type": "string",  "description": "litellm string for both adapt and extract steps"},
                "adapt_model":       {"type": "string",  "description": "litellm string for L3 adapt step (overrides --model / ADAPT_MODEL / PROSE_MODEL)"},
                "extract_model":     {"type": "string",  "description": "litellm string for extract step (overrides --model / EXTRACT_MODEL / PROSE_MODEL)"},
                "adapt_temperature": {"type": "number",  "description": "Adapt step sampling temperature (default: 0.4)"},
                "max_adapt_attempts": {"type": "integer", "default": 2, "description": "Max L3 adapt attempts with structured semantic repair diffs (1..3, default: 2)."},
                "output":            {"type": "string",  "description": "Output path. Omit to print JSON to stdout."},
                "format":            {"type": "string",  "enum": ["cert", "training", "eval"], "description": "cert=full provenance; training=minimal {level,spec,prose} exits-1-on-fail; eval=metrics always-exits-0"},
                "theme":             {"type": "string",  "description": "Narrative theme (default: river). Config at prose/prompts/{theory}/themes/{theme}.json"},
                "vocab":             {"type": "string",  "description": "step_precedence only: substitute step_N names with domain names before rendering (fantasy_brewing, nonsense, xeno_cultivation, xenoforge)"},
                "no_extracted_spec": {"type": "boolean", "description": "Omit extracted_spec from cert output"},
                "accept_degraded":   {"type": "boolean", "description": "Exit 0 even when cascade degrades below target_level (default exits 2)"},
                "no_gate":           {"type": "boolean", "description": "Skip equivalence gate and prose checks. Prints raw prose to stdout only; no certificate written."},
            },
            "required": ["spec"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "schema_version":         {"type": "string"},
                "spec_path":              {"type": "string"},
                "adapt_model":            {"type": ["string", "null"]},
                "extract_model":          {"type": ["string", "null"]},
                "certified":              {"type": "boolean"},
                "winning_mode":           {"type": ["string", "null"]},
                "output_level":           {"type": "integer"},
                "target_level":           {"type": "integer"},
                "target_level_met":       {"type": "boolean"},
                "degraded":               {"type": "boolean"},
                "attempt_count":          {"type": "integer"},
                "phase_count":            {"type": "integer"},
                "total_cascade_attempts": {"type": "integer"},
                "prose_params":           {"type": "object"},
                "prose":                  {"type": ["string", "null"]},
                "cascade_log":            {"type": "array"},
                "generated_at":           {"type": "string"},
                "extracted_spec":         {"type": ["object", "null"]},
                "vocab_domain":           {"type": "string"},
            },
        },
        "notes": [
            "Model precedence: --adapt-model > --model > ADAPT_MODEL env > PROSE_MODEL env (same pattern for extract).",
            "L0-L2 use deterministic $0 template rendering; only L3+ uses LLM adapt.",
            "Use --format eval when batching: always exits 0, records pass/fail per puzzle.",
            "Use --format training for dataset construction: exits 1 on fail, minimal output.",
            "Use --no-gate to skip the equivalence gate and print raw prose to stdout.",
        ],
        "examples": [
            "PROSE_MODEL=anthropic/claude-sonnet-4-6 python3 -m cspgen certify-prose generated/pair_exclusion/tau3_n12_lmin9.json --level 2 --output generated/prose/tau3_n12_lmin9_l2.json",
            "python3 -m cspgen certify-prose spec.json --level 3 --adapt-model anthropic/claude-sonnet-4-6 --extract-model openrouter/google/gemini-2.5-flash --output out.json",
            "python3 -m cspgen certify-prose spec.json --level 2 --format eval --output metrics.json",
            "python3 -m cspgen certify-prose spec.json --level 2 --no-gate",
        ],
    },
    {
        "name": "synthesize-dag",
        "description": (
            "Generate a linked SAT+UNSAT MacroDAG twin pair from a skeleton JSON file. "
            "Reads a skeleton from configs/macro_dag/ that declares the DAG topology and "
            "per-unit synthesis parameters. Writes {name}_sat.json and {name}_unsat.json "
            "to generated/macro_dag/ (benchmark mode) or generated/macro_dag_training/ "
            "(training mode) unless --output-dir is specified."
        ),
        "reads": "configs/macro_dag/<name>.json",
        "writes": "generated/macro_dag/{name}_{sat,unsat}.json or generated/macro_dag_training/{name}_{sat,unsat}.json",
        "positional_args": ["skeleton_path"],
        "input_schema": {
            "type": "object",
            "properties": {
                "skeleton_path": {
                    "type": "string",
                    "description": "Positional. Path to the skeleton JSON file (e.g. configs/macro_dag/linear_min_t12_t22a.json).",
                },
                "name": {
                    "type": "string",
                    "description": "Output filename stem (default: skeleton filename stem). Writes {name}_sat.json and {name}_unsat.json.",
                },
                "seed": {
                    "type": "integer",
                    "description": "RNG seed for reproducibility. Derives independent sub-seeds per synthesizer call.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["benchmark", "training"],
                    "default": "benchmark",
                    "description": "Synthesis mode: 'benchmark' (default, slack=0, deficit=1) or 'training'.",
                },
                "slack": {
                    "type": "integer",
                    "description": "Fixed non-negative SAT sink slack (training mode only).",
                },
                "deficit": {
                    "type": "integer",
                    "description": "Fixed positive UNSAT sink deficit (training mode only).",
                },
                "slack_range": {
                    "type": "string",
                    "description": "Inclusive SAT sink slack range MIN,MAX sampled per sink (training mode only).",
                },
                "deficit_range": {
                    "type": "string",
                    "description": "Inclusive UNSAT sink deficit range MIN,MAX sampled for target (training mode only).",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Output directory override (default: generated/macro_dag or generated/macro_dag_training).",
                },
                "check_nontriviality": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enforce Gate 4 scalar non-triviality cliffs across all scalar-bounded units.",
                },
                "json": {
                    "type": "boolean",
                    "default": False,
                    "description": "Emit structured JSON result or error envelope to stdout.",
                },
            },
            "required": ["skeleton_path"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok":         {"type": "boolean"},
                "sat":        {"type": "string", "description": "Path to the written SAT spec file."},
                "unsat":      {"type": "string", "description": "Path to the written UNSAT spec file."},
                "error_code": {"type": ["string", "null"]},
                "retryable":  {"type": ["boolean", "null"]},
                "message":    {"type": ["string", "null"]},
                "hint":       {"type": ["string", "null"]},
            },
        },
        "notes": [
            "Skeleton format: {edges: [...], units: {unit_id: {synthesizer_params: {...}}}}.",
            "All edges must carry a non-empty causal_primitive or the prose stage will reject the spec.",
            "Supports arbitrary acyclic N-unit DAGs across all 9 topology motifs (linear, deep chains, fan-out, parallel chains, fan-in, diamond, skip, n-shape, hourglass) over scalar and ENTITY_SET induced-subgraph edges across all 8 Core Suite theories.",
            "Source units (including T3.1 binary_clause_logic and T3.2 temporal_clause_logic via target_true_count) have their target output value injected via backward_targets(); explicit fixed_spec/fixed_spec_unsat overrides remain supported with precedence.",
            "Terminal sink units (T2.2a) require target_critical_path_min and target_critical_path_max in synthesizer_params.",
            "T1.2 parity: L_min is always odd; even backward targets are odd-aligned (up for scale > 0, down for scale < 0 on SAT; opposite on UNSAT).",
            "Training mode (--mode training): applies sink_slack at terminal sinks before _solve_for_x, calibrates sink-side UNSAT deficits (with |scale| > 1 stepping, single-UNSAT-core (TC4) sibling margin safety, x_sat anti-shortcut bounds, and T1.2 non-passive intermediate rejection), and emits optional curriculum_metadata.",
            "Output JSON is printed to stdout; output file paths are printed to stderr.",
        ],
        "examples": [
            "python3 -m cspgen synthesize-dag configs/macro_dag/linear_min_t12_t22a.json",
            "python3 -m cspgen synthesize-dag configs/macro_dag/linear_min_t12_t22a.json --seed 42",
            "python3 -m cspgen synthesize-dag configs/macro_dag/budget_t21_t22a.json --mode training --slack 1 --deficit 2 --seed 42 --output-dir /tmp/macro_train --check-nontriviality",
        ],
    },
    {
        "name": "certify-prose-dag",
        "description": (
            "Certify an N-unit MacroDAG SAT spec via Template-First Cascade: deterministic "
            "per-unit rendering + topological causal-bridge composition (L0-L2), optional L3 "
            "adapt elevation, greedy extraction (temperature=0.0), and per-unit equivalence gates."
        ),
        "reads": "generated/macro_dag/{name}_sat.json",
        "writes": "generated/prose_dag/{name}_cert.json  (or path given by --output)",
        "positional_args": ["spec_path"],
        "input_schema": {
            "type": "object",
            "properties": {
                "spec_path": {
                    "type": "string",
                    "description": "Positional. Path to the MacroDAG SAT spec JSON (e.g. generated/macro_dag/linear_min_t12_t22a_sat.json).",
                },
                "level": {
                    "type": "integer",
                    "enum": [0, 1, 2, 3],
                    "default": 0,
                    "description": "Target extraction difficulty level (0-2 = deterministic template; 3 = adapt).",
                },
                "target_level": {
                    "type": "integer",
                    "enum": [0, 1, 2, 3],
                    "description": "Explicit target level override.",
                },
                "wrap_mode": {
                    "type": "string",
                    "enum": ["cascade", "template", "adapt"],
                    "default": "cascade",
                    "description": "Prose generation mode (default: cascade).",
                },
                "bridge_mode": {
                    "type": "string",
                    "enum": ["explicit", "latent"],
                    "default": "explicit",
                    "description": "MacroDAG bridge rendering mode: explicit (states injected bound) or latent (withholds bound).",
                },
                "model": {
                    "type": "string",
                    "description": "litellm model default for extract and adapt steps (overrides PROSE_MODEL).",
                },
                "extract_model": {
                    "type": "string",
                    "description": "litellm model for extraction (overrides --model / EXTRACT_MODEL / PROSE_MODEL).",
                },
                "adapt_model": {
                    "type": "string",
                    "description": "litellm model for L3 adapt (overrides --model / ADAPT_MODEL / PROSE_MODEL).",
                },
                "adapt_temperature": {
                    "type": "number",
                    "default": 0.4,
                    "description": "Sampling temperature for L3 adapt (default: 0.4).",
                },
                "max_adapt_attempts": {
                    "type": "integer",
                    "default": 2,
                    "description": "Max L3 adapt attempts with structured semantic repair diffs (1..3, default: 2).",
                },
                "theme": {
                    "type": "string",
                    "description": "Optional shared theme slug partitioned disjointly across all MacroDAG units.",
                },
                "format": {
                    "type": "string",
                    "enum": ["cert", "training", "eval"],
                    "default": "cert",
                    "description": "Output format: cert, training, or eval.",
                },
                "no_gate": {
                    "type": "boolean",
                    "default": False,
                    "description": "Skip prose checks and equivalence gate; print raw generated prose to stdout.",
                },
                "no_extracted_spec": {
                    "type": "boolean",
                    "default": False,
                    "description": "[cert format only] Omit extracted_unit_specs from the certificate.",
                },
                "accept_degraded": {
                    "type": "boolean",
                    "default": False,
                    "description": "Exit 0 even when cascade degrades below --target-level (default: exit 2).",
                },
                "output": {
                    "type": "string",
                    "description": "Explicit output path for JSON output.",
                },
            },
            "required": ["spec_path"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "schema_version":         {"type": "string"},
                "format":                 {"type": "string", "enum": ["macro_dag"]},
                "spec_path":              {"type": "string"},
                "adapt_model":            {"type": ["string", "null"]},
                "extract_model":          {"type": ["string", "null"]},
                "certified":              {"type": "boolean"},
                "winning_mode":           {"type": ["string", "null"], "enum": ["template", "adapt", None]},
                "output_level":           {"type": "integer"},
                "target_level":           {"type": "integer"},
                "target_level_met":       {"type": "boolean"},
                "degraded":               {"type": "boolean"},
                "bridge_mode":            {"type": "string", "enum": ["explicit", "latent"]},
                "draft_sha256":           {"type": "string"},
                "attempt_count":          {"type": "integer"},
                "phase_count":            {"type": "integer"},
                "total_cascade_attempts": {"type": "integer"},
                "unit_order":             {"type": "array", "items": {"type": "string"}},
                "causal_primitives":      {"type": "array", "items": {"type": "string"}},
                "prose_params":           {"type": "object"},
                "prose":                  {"type": ["string", "null"]},
                "extracted_unit_specs":   {"type": ["object", "null"]},
                "cascade_log":            {"type": "array"},
                "generated_at":           {"type": "string"},
            },
        },
        "notes": [
            "Validates input specs via CertifiedMacroDAGSpec.model_validate() and requires sat=True.",
            "Composes arbitrary N-unit DAGs in topological order via prose/macro_dag_render.py.",
            "Bridge sentences render each edge's causal_primitive; --bridge-mode explicit (default) states injected bounds while --bridge-mode latent withholds injected bounds (and renders supergraph_unit_specs on ENTITY_SET targets).",
            "Gate runs theories.base.load_theory() + prose.equivalence_gate.check() for every unit in the DAG.",
            "Exits 0 on certified pass at target level, 2 on degraded certification (unless --accept-degraded), 1 on failure.",
        ],
        "examples": [
            "PROSE_MODEL=openrouter/google/gemini-2.5-flash python3 -m cspgen certify-prose-dag generated/macro_dag/linear_min_t12_t22a_sat.json --level 2",
            "python3 -m cspgen certify-prose-dag generated/macro_dag/antichain_cover_t22b_t11_t12_synth_sat.json --level 2 --no-gate",
            "python3 -m cspgen certify-prose-dag generated/macro_dag/budget_t12_t22a_sat.json --level 2 --bridge-mode latent --no-gate",
        ],
    },
    {
        "name": "verify",
        "description": (
            "Run 3-solver cross-check (Z3+BFS, NetworkX, Clingo/ASP) on one or more "
            "certified puzzle JSON files. Hard-fails on any solver disagreement. "
            "Theory is read from the spec's 'theory' field and dispatches to the matching verifier."
        ),
        "reads": "generated/{theory}/<spec>.json",
        "writes": "stdout (pass/fail report)",
        "positional_args": ["files"],
        "input_schema": {
            "type": "object",
            "properties": {
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Positional. One or more puzzle JSON paths. Shell glob patterns accepted.",
                },
                "check_nontriviality": {
                    "type": "boolean",
                    "default": False,
                    "description": "Enforce Gate 4 scalar non-triviality cliffs on scalar-bounded units.",
                },
                "allow_unpaired": {
                    "type": "boolean",
                    "default": False,
                    "description": "Allow verifying standalone MacroDAG files without a linked twin file.",
                },
                "json": {
                    "type": "boolean",
                    "default": False,
                    "description": "Emit structured JSON verification report to stdout.",
                },
            },
            "required": ["files"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok":     {"type": "boolean"},
                "total":  {"type": "integer"},
                "passed": {"type": "integer"},
                "failed": {"type": "integer"},
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path":  {"type": "string"},
                            "ok":    {"type": "boolean"},
                            "error": {"type": ["string", "null"]},
                        },
                    },
                },
                "error_code": {"type": ["string", "null"]},
                "retryable":  {"type": ["boolean", "null"]},
                "message":    {"type": ["string", "null"]},
                "hint":       {"type": ["string", "null"]},
            },
        },
        "notes": [
            "Theory is read from the spec JSON 'theory' field and dispatched to the matching verifier.",
            "pair_exclusion: full 3-solver cross-check (Z3+BFS, NetworkX, Clingo/ASP) with Koenig certificate.",
            "step_precedence: Pattern 1 - NetworkX + graphlib cross-check with ordering/cycle certificate validation.",
            "critical_path_scheduling: Pattern 1 - NetworkX DP, Z3, and BF-DFS cross-check with critical_path, ordering, SAT schedule, and UNSAT certificate validation.",
            "MacroDAG specs accept --check-nontriviality (Gate 4a/4b per unit guarded by has_scalar_bound()) and --allow-unpaired (standalone training specs without a linked twin file).",
            "For chained use after synthesize, pass --output <path> to synthesize for a deterministic output path, then verify that path directly.",
            "Do not use a glob (*.json) for chained verification: it verifies the whole directory, causing false failure attribution and unnecessary solver load.",
        ],
        "examples": [
            "python3 -m cspgen verify generated/pair_exclusion/tau3_n12_lmin9.json",
            "python3 -m cspgen verify --check-nontriviality --allow-unpaired /tmp/macro_train/budget_t21_t22a_sat.json",
            "python3 -m cspgen synthesize --theory pair_exclusion --tau 2 --n 9 --lmin 11 --output /tmp/spec.json && python3 -m cspgen verify /tmp/spec.json",
        ],
    },
    {
        "name": "eval-pilot",
        "description": (
            "Evaluate blind receiver accuracy, token cost, and MacroDAG p^k yield "
            "using deterministic Core Suite witness replay validators (zero LLM judge)."
        ),
        "reads": "generated/{theory}/*.json, specs/{theory}/*.json, generated/macro_dag/*.json",
        "writes": "stdout or -o/--output structured JSON + optional --markdown-output table",
        "positional_args": ["inputs"],
        "input_schema": {
            "type": "object",
            "properties": {
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional positional paths or directories of certified prose/spec JSONs.",
                },
                "canonical_suite":  {"type": "boolean", "default": False, "description": "Run balanced non-memorized SAT/UNSAT pairs across all 8 Core Suite theories + MacroDAG."},
                "per_theory_pairs": {"type": "integer", "default": 1,     "description": "SAT/UNSAT pairs per theory when --canonical-suite is set (default: 1)."},
                "allow_shortfall":  {"type": "boolean", "default": False, "description": "Warn instead of erroring when a theory has fewer than --per-theory-pairs pairs."},
                "no_macro_dag":     {"type": "boolean", "default": False, "description": "Exclude generated/macro_dag/*.json when using --canonical-suite."},
                "eval_suite":       {"type": "string",  "enum": ["canonical", "advanced_motifs", "all"], "default": "canonical", "description": "MacroDAG slice when --canonical-suite is set: canonical (12 core motifs), advanced_motifs (10 extended motifs), or all (22)."},
                "bridge_mode":      {"type": "string",  "enum": ["explicit", "latent"], "default": "explicit", "description": "MacroDAG bridge rendering mode."},
                "diagnostic_trace": {"type": "boolean", "default": False, "description": "Opt-in MacroDAG triage flag requesting bridge_values and unit_sat."},
                "require_unsat_cert": {"type": "boolean", "default": False, "description": "Require compact UNSAT proof certificates (plus positive-scale upstream MacroDAG witnesses) on UNSAT trials."},
                "alcuin_deadlock_cert": {"type": "boolean", "default": False, "description": "Opt in to Csorba dual max-flow UNSAT certificates for pair_exclusion Alcuin deadlocks (capacity == tau)."},
                "prompt_style":     {"type": "string", "enum": ["json_only", "reasoning_json"], "default": "json_only", "description": "Prompt framing style: json_only (direct JSON) or reasoning_json (step-by-step CoT then fenced JSON; default: json_only)."},
                "level":            {"type": "integer", "enum": [0, 1, 2, 3], "default": 0, "description": "Prose difficulty level when rendering raw spec inputs."},
                "theme":            {"type": "string",  "description": "Optional domain theme slug applied when rendering raw specs/MacroDAGs."},
                "model":            {"type": "string",  "description": "litellm receiver model string (overrides RECEIVER_MODEL / PROSE_MODEL)."},
                "temperature":      {"type": "number",  "default": 0.0,  "description": "Receiver sampling temperature (default: 0.0)."},
                "max_tokens":       {"type": "integer", "default": 2048, "description": "Maximum receiver completion tokens (default: 2048)."},
                "concurrency":      {"type": "integer", "default": 1,    "description": "Maximum concurrent receiver API calls in live litellm mode (default: 1)."},
                "oracle":           {"type": "boolean", "default": False, "description": "Offline verification mode using Core Suite solvers instead of an LLM."},
                "dump_prompts":     {"type": "string",  "description": "Write blind receiver prompts JSON to this path and exit without calling a model."},
                "responses_file":   {"type": "string",  "description": "Grade pre-collected receiver responses from a JSON dict keyed by item_id."},
                "output":           {"type": "string",  "description": "Write structured JSON pilot report to this path (default: stdout)."},
                "markdown_output":  {"type": "string",  "description": "Optional path to write a Markdown summary table report."},
                "min_pass_rate":    {"type": "number",  "description": "Opt-in CI gate requiring overall pass_rate >= threshold in [0.0, 1.0] (exits 2 on failure or 0 trials)."},
                "fail_on_incomplete_oracle": {"type": "boolean", "default": False, "description": "Opt-in CI gate (requires --oracle) exiting 2 if 0 trials or passed_trials < total_trials."},
                "json":             {"type": "boolean", "default": False, "description": "Emit pure-ASCII JSON report or error envelope to stdout."},
            },
            "required": [],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok":                 {"type": "boolean"},
                "error_code":         {"type": ["string", "null"]},
                "retryable":          {"type": ["boolean", "null"]},
                "message":            {"type": ["string", "null"]},
                "hint":               {"type": ["string", "null"]},
                "schema_version":     {"type": "string"},
                "generated_at":       {"type": "string"},
                "model":              {"type": "string"},
                "oracle":             {"type": "boolean"},
                "bridge_mode":        {"type": "string", "enum": ["explicit", "latent"]},
                "diagnostic_trace":   {"type": "boolean"},
                "require_unsat_cert": {"type": "boolean"},
                "alcuin_deadlock_cert": {"type": "boolean"},
                "theme":              {"type": ["string", "null"]},
                "summary":            {"type": "object"},
                "trials":             {"type": "array", "items": {"type": "object"}},
                "warnings":           {"type": "array", "items": {"type": "object"}},
                "gate_failures":      {"type": "array", "items": {"type": "object"}},
                "dump_prompts":       {"type": "string"},
                "prompt_count":       {"type": "integer"},
            },
        },
        "notes": [
            "Pass --oracle for deterministic offline end-to-end verification across Core Suite solvers.",
            "Pass --dump-prompts / --responses-file for blind sandboxed agent evaluation without exposing repo tools.",
            "Pass --require-unsat-cert to require verifiable UNSAT proof certificates (plus positive-scale upstream MacroDAG witnesses) on UNSAT trials.",
            "Exit codes: 0 on pass (or no CI gates enabled), 1 on invalid args / IO / missing model config, 2 on CI gate failure (--min-pass-rate or --fail-on-incomplete-oracle). Output files (--output, --markdown-output) are still written before exiting 2.",
            "Emits a stderr warning and structured warnings[] entry (ENTITY_SET_EXPLICIT_MODE) when --bridge-mode explicit is used with --eval-suite advanced_motifs/all or any MacroDAG spec containing supergraph_unit_specs.",
        ],
        "examples": [
            "python3 -m cspgen eval-pilot --canonical-suite --per-theory-pairs 5 --level 2 --oracle",
            "python3 -m cspgen eval-pilot --canonical-suite --level 2 --bridge-mode latent --dump-prompts /tmp/prompts.json",
            "python3 -m cspgen eval-pilot --canonical-suite --level 2 --oracle --require-unsat-cert --fail-on-incomplete-oracle",
        ],
    },
    {
        "name": "analyze-eval",
        "description": (
            "Run single-report forensics (twin-pair metrics, failure-reason taxonomy, "
            "first-failing-hop breakdown, latency/token percentiles) and multi-report "
            "statistical comparisons (McNemar test, seeded paired bootstrap CIs, "
            "explicit-vs-latent bridge summary, Pareto optimality) across eval-pilot JSON reports."
        ),
        "reads": "One or more eval-pilot JSON report files.",
        "writes": "Optional JSON forensics report (--output) and Markdown report (--markdown-output); stdout (--json or Markdown).",
        "positional_args": ["reports"],
        "input_schema": {
            "type": "object",
            "properties": {
                "reports": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One or more eval-pilot JSON report paths (first report acts as baseline in multi-report mode).",
                },
                "output": {
                    "type": "string",
                    "description": "Optional path to write pure-ASCII JSON forensics summary.",
                },
                "markdown_output": {
                    "type": "string",
                    "description": "Optional path to write Markdown forensics report.",
                },
                "bootstrap_samples": {
                    "type": "integer",
                    "default": 2000,
                    "description": "Number of paired bootstrap resamples for delta 95% CIs (default: 2000).",
                },
                "seed": {
                    "type": "integer",
                    "default": 0,
                    "description": "PRNG seed for paired bootstrap resampling (default: 0).",
                },
                "max_accuracy_drop": {
                    "type": "number",
                    "description": "Opt-in CI gate (multi-report only): max allowed aligned accuracy drop (baseline - candidate) in [0.0, 1.0].",
                },
                "max_pair_accuracy_drop": {
                    "type": "number",
                    "description": "Opt-in CI gate (multi-report only): max allowed twin-pair accuracy drop (baseline - candidate) in [0.0, 1.0].",
                },
                "max_false_sat_rate": {
                    "type": "number",
                    "description": "Opt-in CI gate: max allowed paired false_sat_rate in [0.0, 1.0].",
                },
                "max_cert_gaming_delta": {
                    "type": "number",
                    "description": "Opt-in CI gate: max allowed paired cert_gaming_delta in [0.0, 1.0].",
                },
                "mcnemar_alpha": {
                    "type": "number",
                    "description": "Opt-in CI gate (multi-report only): McNemar regression significance threshold alpha in (0.0, 1.0].",
                },
                "json": {
                    "type": "boolean",
                    "default": False,
                    "description": "Print pure-ASCII JSON analysis to stdout.",
                },
            },
            "required": ["reports"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "error_code": {"type": ["string", "null"]},
                "retryable": {"type": ["boolean", "null"]},
                "message": {"type": ["string", "null"]},
                "hint": {"type": ["string", "null"]},
                "schema_version": {"type": "string"},
                "report_count": {"type": "integer"},
                "bootstrap_samples": {"type": "integer"},
                "seed": {"type": "integer"},
                "reports": {"type": "array", "items": {"type": "object"}},
                "primary": {"type": "object"},
                "comparisons": {"type": "array", "items": {"type": "object"}},
                "explicit_vs_latent": {"type": ["object", "null"]},
                "pareto_table": {"type": "array", "items": {"type": "object"}},
                "gate_failures": {"type": "array", "items": {"type": "object"}},
                "model": {"type": ["string", "null"]},
                "bridge_mode": {"type": ["string", "null"]},
                "require_unsat_cert": {"type": "boolean"},
                "overall": {"type": "object"},
                "single_theory_overall": {"type": "object"},
                "macro_dag_overall": {"type": "object"},
                "by_level": {"type": "object"},
                "by_theory": {"type": "object"},
                "by_motif": {"type": "object"},
                "macro_dag_yield": {"type": "object"},
                "paired": {"type": "object"},
                "failed_trials": {"type": "integer"},
                "reason_taxonomy": {"type": "object"},
                "raw_reason_counts": {"type": "object"},
                "by_unit_failed_reason": {"type": "object"},
                "first_failing_hop": {"type": "object"},
                "percentiles": {"type": "object"},
                "latency_s": {"type": "object"},
                "total_tokens": {"type": "integer"},
                "total_prompt_tokens": {"type": "integer"},
                "total_completion_tokens": {"type": "integer"},
                "total_reasoning_tokens": {"type": "integer"},
                "total_cost_usd": {"type": "number"},
            },
        },
        "notes": [
            "Gracefully analyzes older archived reports lacking motif, reasoning_tokens, unsat_cert_status, diagnostic_trace, or summary.paired.",
            "In multi-report mode, compares reports[1:] against reports[0] using aligned item_ids, exact two-sided McNemar p-values, continuity-corrected chi-squared p-values, and seeded paired bootstrap 95% CIs.",
            "Exit codes: 0 on pass (or no CI gates enabled), 1 on invalid args / IO / parse errors (including comparison-only gates with 1 report), 2 on CI gate failure (with structured gate_failures and error_code=GATE_REJECTED).",
        ],
        "examples": [
            "python3 -m cspgen analyze-eval eval_out/report_l2_explicit.json --json",
            "python3 -m cspgen analyze-eval eval_out/report_l2_explicit.json eval_out/report_l2_latent.json --max-accuracy-drop 0.05 --mcnemar-alpha 0.05 --output /tmp/eval_compare.json --markdown-output /tmp/eval_compare.md",
        ],
    },
    {
        "name": "batch-prose",
        "description": (
            "Run certify-prose across all matching puzzle spec JSON files in a directory "
            "with optional tier filtering and dry-run preview."
        ),
        "reads": "<input_dir>/<glob>",
        "writes": "generated/prose/*.json  (or --output-dir)",
        "positional_args": ["input_dir"],
        "input_schema": {
            "type": "object",
            "properties": {
                "input_dir":         {"type": "string",  "description": "Positional. Directory containing puzzle spec JSONs."},
                "level":             {"type": "integer", "enum": [0, 1, 2, 3], "description": "Required. Target extraction difficulty level (0-2 template; 3 adapt)."},
                "glob":              {"type": "string",  "default": "*.json", "description": "Glob pattern within input_dir (default: *.json)."},
                "min_grade":         {"type": "string",  "enum": ["S", "A", "B"], "description": "Skip specs below this tier."},
                "output_dir":        {"type": "string",  "description": "Write cert files here (default: generated/prose/)."},
                "model":             {"type": "string",  "description": "litellm model default passed to certify-prose."},
                "adapt_model":       {"type": "string",  "description": "litellm model for L3 adapt passed to certify-prose."},
                "extract_model":     {"type": "string",  "description": "litellm model for extract passed to certify-prose."},
                "adapt_temperature": {"type": "number",  "description": "Sampling temperature for L3 adapt."},
                "theme":             {"type": "string",  "description": "Optional narrative theme slug passed to certify-prose."},
                "wrap_mode":         {"type": "string",  "enum": ["cascade", "template", "adapt"], "description": "Prose generation mode passed through to certify-prose."},
                "dry_run":           {"type": "boolean", "default": False, "description": "Preview certify-prose commands without executing them."},
                "json":              {"type": "boolean", "default": False, "description": "Print JSON results array instead of human-readable summary."},
            },
            "required": ["input_dir", "level"],
        },
        "output_schema": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "spec":          {"type": "string"},
                    "output":        {"type": "string"},
                    "passed":        {"type": "boolean"},
                    "attempt_count": {"type": ["integer", "null"]},
                    "error":         {"type": ["string", "array", "null"]},
                    "dry_run":       {"type": "boolean"},
                },
            },
        },
        "notes": [
            "Requires --level (0-3) and wraps certify-prose per matching spec file.",
            "Use --dry-run to preview matched files before invoking live LLM calls.",
        ],
        "examples": [
            "python3 -m cspgen batch-prose generated/pair_exclusion --level 2 --dry-run",
            "PROSE_MODEL=openrouter/google/gemini-2.5-flash python3 -m cspgen batch-prose generated/pair_exclusion --level 3 --min-grade A --json",
        ],
    },
    {
        "name": "build-training-batch",
        "description": (
            "Build a stratified, deduplicated L0-L2 curriculum training batch across "
            "all 8 Core Suite single theories and all 10 MacroDAG motifs (22 skeletons) "
            "with sharded raw, RLVR, or SFT-chat output."
        ),
        "reads": "configs/macro_dag/*.json, catalogs/*/canonical.json, specs/pair_exclusion/*.json, generated/macro_dag/*.json",
        "writes": "generated/training/shard_*.jsonl (or .json) and generated/training/manifest.json (or --output-dir)",
        "input_schema": {
            "type": "object",
            "properties": {
                "seed": {"type": "integer", "default": 42, "description": "Master RNG seed (default: 42)."},
                "pairs_per_theory": {"type": "integer", "default": 2, "description": "SAT+UNSAT pairs per single theory (default: 2)."},
                "pairs_per_motif": {"type": "integer", "default": 2, "description": "SAT+UNSAT pairs per MacroDAG motif (default: 2)."},
                "theories": {"type": "string", "description": "Optional comma-separated subset of single theories (default: all 8)."},
                "motifs": {
                    "type": "string",
                    "description": (
                        "Optional comma-separated subset of MacroDAG motifs across all 22 skeletons: "
                        "linear_2, chain_deep, fan_out, parallel_chains, fan_in, diamond, skip, "
                        "n_shape, hourglass, negative_scale (default: all 10; legacy aliases "
                        "linear and converging also accepted)."
                    ),
                },
                "slack_range": {"type": "string", "default": "0,2", "description": "Inclusive SAT slack range MIN,MAX (default: 0,2)."},
                "deficit_range": {"type": "string", "default": "1,2", "description": "Inclusive UNSAT deficit range MIN,MAX (default: 1,2)."},
                "levels": {"type": "string", "default": "0,1,2", "description": "Comma-separated prose difficulty levels in {0,1,2} (default: 0,1,2)."},
                "themes": {"type": "string", "default": "lab_protocol,logistics,server_ops", "description": "Comma-separated narrative themes (default: lab_protocol,logistics,server_ops)."},
                "bridge_modes": {"type": "string", "default": "explicit,latent", "description": "Comma-separated MacroDAG bridge modes in {explicit,latent} (default: explicit,latent)."},
                "output_dir": {"type": "string", "default": "generated/training", "description": "Output directory for shards and manifest.json (default: generated/training)."},
                "shard_size": {"type": "integer", "default": 500, "description": "Maximum records per output shard (default: 500)."},
                "format": {"type": "string", "enum": ["jsonl", "json"], "default": "jsonl", "description": "Output shard format (default: jsonl)."},
                "max_attempts_per_pair": {"type": "integer", "default": 80, "description": "Max synthesis+dedup retry attempts per pair slot (default: 80)."},
                "check_nontriviality": {"type": "boolean", "default": True, "description": "Enforce Gate 4 scalar non-triviality cliffs (default: true). size_profile=frontier always enforces them for bipartite_vertex_cover, weighted_exclusion and pair_exclusion."},
                "include_rlvr_fields": {
                    "type": "boolean",
                    "default": False,
                    "description": "Attach name_map/unit_name_maps, prompt, and oracle_response in raw mode (default: false).",
                },
                "export_format": {
                    "type": "string",
                    "enum": ["raw", "rlvr", "sft_chat"],
                    "default": "raw",
                    "description": "Record export schema: raw, rlvr, or sft_chat (default: raw).",
                },
                "twin_split": {
                    "type": "string",
                    "enum": ["paired", "shuffled", "separate_shards"],
                    "default": "paired",
                    "description": "SAT/UNSAT twin arrangement across shards: paired, shuffled, or separate_shards (default: paired).",
                },
                "require_unsat_cert": {
                    "type": "boolean",
                    "default": True,
                    "description": "Require unsat_certificate in RLVR/SFT prompts and oracle responses (default: true).",
                },
                "prompt_style": {
                    "type": "string",
                    "enum": ["json_only", "reasoning_json"],
                    "default": "json_only",
                    "description": "System prompt style for RLVR/SFT exports: json_only or reasoning_json (default: json_only).",
                },
                "size_profile": {
                    "type": "string",
                    "enum": ["default", "eval_matched", "frontier"],
                    "default": "eval_matched",
                    "description": (
                        "Single-theory instance size profile: default, eval_matched, or frontier "
                        "(larger instances of all 8 theories). MacroDAG unit sizes ignore this "
                        "setting, because scaled units would explode prompt length "
                        "(default: eval_matched)."
                    ),
                },
                "max_prompt_chars": {
                    "type": "integer",
                    "default": None,
                    "description": "Optional upper bound on rendered RLVR/SFT user prompt character length (default: none).",
                },
            },
            "required": [],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "output_dir": {"type": "string"},
                "schema_version": {"type": "string"},
                "mode": {"type": "string", "enum": ["training"]},
                "seed": {"type": "integer"},
                "format": {"type": "string", "enum": ["jsonl", "json"]},
                "export_format": {"type": "string", "enum": ["raw", "rlvr", "sft_chat"]},
                "include_rlvr_fields": {"type": "boolean"},
                "twin_split": {"type": "string", "enum": ["paired", "shuffled", "separate_shards"]},
                "require_unsat_cert": {"type": "boolean"},
                "prompt_style": {"type": "string", "enum": ["json_only", "reasoning_json"]},
                "size_profile": {"type": "string", "enum": ["default", "eval_matched", "frontier"]},
                "max_prompt_chars": {"type": ["integer", "null"]},
                "shard_size": {"type": "integer"},
                "total_records": {"type": "integer"},
                "total_pairs": {"type": "integer"},
                "sat_records": {"type": "integer"},
                "unsat_records": {"type": "integer"},
                "held_out_indexed": {"type": "integer"},
                "theories": {"type": "array", "items": {"type": "string"}},
                "motifs": {"type": "array", "items": {"type": "string"}},
                "slack_range": {"type": "array", "items": {"type": "integer"}},
                "deficit_range": {"type": "array", "items": {"type": "integer"}},
                "levels": {"type": "array", "items": {"type": "integer"}},
                "themes": {"type": "array", "items": {"type": "string"}},
                "bridge_modes": {"type": "array", "items": {"type": "string"}},
                "check_nontriviality": {"type": "boolean"},
                "counts_by_slice": {"type": "object"},
                "shards": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string"},
                            "count": {"type": "integer"},
                            "sha256": {"type": "string"},
                            "split": {"type": "string", "enum": ["sat", "unsat"]},
                        },
                    },
                },
            },
        },
        "notes": [
            "Deduplicates every generated SAT+UNSAT pair against held-out catalogs, specs/pair_exclusion/, generated/macro_dag/, and previously emitted training pairs.",
            "Renders L0-L2 prose deterministically without LLM calls and writes byte-reproducible shards + manifest.json.",
            "Supports raw RLVR enrichment (--include-rlvr-fields) as well as direct rlvr and sft_chat trainer exports via verifiers.rlvr_reward.",
        ],
        "examples": [
            "python3 -m cspgen build-training-batch --pairs-per-theory 2 --pairs-per-motif 2 --seed 42 --output-dir /tmp/training_batch",
            "python3 -m cspgen build-training-batch --theories pair_exclusion,weighted_exclusion --pairs-per-theory 4 --pairs-per-motif 0 --format json --output-dir /tmp/training_json",
            "python3 -m cspgen build-training-batch --pairs-per-theory 2 --pairs-per-motif 2 --export-format rlvr --twin-split separate_shards --output-dir /tmp/training_rlvr",
            "python3 -m cspgen build-training-batch --size-profile frontier --pairs-per-theory 4 --pairs-per-motif 0 --output-dir /tmp/training_frontier",
        ],
    },
    {
        "name": "audit-dataset",
        "description": (
            "Audit training batch directories, shards, or loose spec/catalog files for "
            "integrity, held-out leakage, intra-dataset duplicates, telemetry, Gate 4 cliffs, "
            "and optional oracle verification."
        ),
        "reads": "manifest.json + shard_*.{jsonl,json}, loose .json/.jsonl specs/catalogs, catalogs/*/canonical.json, specs/pair_exclusion/*.json, generated/macro_dag/*.json",
        "writes": "Optional JSON audit report (--output) and Markdown audit report (--markdown-output)",
        "positional_args": ["inputs"],
        "input_schema": {
            "type": "object",
            "properties": {
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One or more training batch directories, loose .json/.jsonl files, or spec directories.",
                },
                "output": {
                    "type": "string",
                    "description": "Optional path to write pure-ASCII JSON audit report.",
                },
                "markdown_output": {
                    "type": "string",
                    "description": "Optional path to write Markdown audit report.",
                },
                "verify_oracles": {
                    "type": "boolean",
                    "default": False,
                    "description": "Re-verify every spec, deterministically verify L0-L2 prompts (and L3/sft_chat framing), and score every present oracle_response.",
                },
                "strict": {
                    "type": "boolean",
                    "default": False,
                    "description": "Fail on warnings (unlisted shard files, SAT/UNSAT imbalance, missing oracle responses, prompt_integrity_mismatch).",
                },
                "json": {
                    "type": "boolean",
                    "default": False,
                    "description": "Print pure-ASCII JSON audit report to stdout.",
                },
            },
            "required": ["inputs"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "status": {"type": "string", "enum": ["PASS", "FAIL"]},
                "error_code": {"type": ["string", "null"]},
                "retryable": {"type": ["boolean", "null"]},
                "message": {"type": ["string", "null"]},
                "hint": {"type": ["string", "null"]},
                "strict": {"type": "boolean"},
                "verify_oracles": {"type": "boolean"},
                "inputs": {"type": "array", "items": {"type": "string"}},
                "integrity": {"type": "object"},
                "leakage": {"type": "object"},
                "telemetry": {"type": "object"},
                "oracle_verification": {"type": ["object", "null"]},
                "findings": {"type": "array", "items": {"type": "object"}},
            },
        },
        "notes": [
            "Supports raw, rlvr, and sft_chat training batch directories (including separate_shards) as well as loose spec/catalog files.",
            "Under --verify-oracles, deterministically re-renders L0-L2 prompts from spec/metadata and checks exact turn/role/system/header framing for L3 and sft_chat; prompt_integrity_mismatch is a warning by default and a hard error under --verify-oracles --strict.",
            "Exits 0 iff ok is True (zero error findings, and zero warning findings when --strict is set), else exits 1.",
        ],
        "examples": [
            "python3 -m cspgen audit-dataset generated/training --verify-oracles --strict --json",
            "python3 -m cspgen audit-dataset /tmp/training_batch --output /tmp/audit.json --markdown-output /tmp/audit.md",
            "python3 -m cspgen audit-dataset generated/pair_exclusion/ --json",
        ],
    },
    {
        "name": "calibrate-batch",
        "description": (
            "Recommend next build-training-batch configs from an eval-pilot report, moving each "
            "theory or motif toward the 30%-70% pass-rate band. Uses problem-side knobs only "
            "(size profile for theories, plus slack/deficit for critical_path_scheduling; bridge "
            "mode for motifs) and never changes prose levels."
        ),
        "reads": "One eval-pilot JSON report; optionally one or more build-training-batch manifest.json files (--build-manifest).",
        "writes": "Optional JSON result (--output); stdout (--json or a text summary with runnable commands).",
        "positional_args": ["report"],
        "input_schema": {
            "type": "object",
            "properties": {
                "report": {"type": "string", "description": "Positional. eval-pilot JSON report path (non-oracle run)."},
                "build_manifest": {"type": "array", "items": {"type": "string"}, "description": "Repeatable flag. Read current settings from these build-training-batch manifest.json files, one per batch (flags override them). Each slice uses the manifest that built it."},
                "size_profile": {"type": "string", "enum": ["eval_matched", "default", "frontier"], "description": "Current size profile (default: eval_matched)."},
                "slack_range": {"type": "string", "description": "Current SAT slack range MIN,MAX (default: 0,2)."},
                "deficit_range": {"type": "string", "description": "Current UNSAT deficit range MIN,MAX (default: 1,2)."},
                "levels": {"type": "string", "description": "Prose levels to carry through; never changed by calibration (default: 0,1,2)."},
                "bridge_modes": {"type": "string", "description": "Current MacroDAG bridge modes (default: explicit,latent)."},
                "prompt_style": {"type": "string", "enum": ["json_only", "reasoning_json"], "description": "Prompt style to carry through; never changed by calibration (default: json_only)."},
                "pairs_per_theory": {"type": "integer", "description": "Pairs per single theory in the emitted configs (default: 2)."},
                "pairs_per_motif": {"type": "integer", "description": "Pairs per MacroDAG motif in the emitted configs (default: 2)."},
                "seed": {"type": "integer", "description": "Seed for the emitted configs (default: 42, or the build manifest's seed)."},
                "output_root": {"type": "string", "default": "generated/training_next", "description": "Parent of the emitted per-batch output_dir values."},
                "min_trials": {"type": "integer", "default": 10, "description": "Minimum valid trials before a slice is moved (default: 10)."},
                "output": {"type": "string", "description": "Write the pure-ASCII JSON result to this path."},
                "json": {"type": "boolean", "default": False, "description": "Emit the pure-ASCII JSON result or error envelope to stdout."},
            },
            "required": ["report"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "error_code": {"type": ["string", "null"]},
                "retryable": {"type": ["boolean", "null"]},
                "message": {"type": ["string", "null"]},
                "hint": {"type": ["string", "null"]},
                "schema_version": {"type": "string"},
                "target_band": {"type": "array", "items": {"type": "number"}},
                "min_trials": {"type": "integer"},
                "source": {
                    "type": "object",
                    "properties": {
                        "model": {"type": ["string", "null"]},
                        "bridge_mode": {"type": "string", "enum": ["explicit", "latent"]},
                        "total_trials": {"type": "integer"},
                        "infra_error_trials": {"type": "integer"},
                    },
                },
                "current_settings": {"type": "object", "description": "Settings shared by every slice; those that differ between build manifests are only in slices[].current_settings."},
                "slices": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "slice": {"type": "string"},
                            "kind": {"type": "string", "enum": ["single_theory", "macro_dag"]},
                            "name": {"type": "string"},
                            "batch_id": {"type": ["string", "null"], "description": "Null when build manifests were given but none covers this slice."},
                            "current_settings": {"type": ["object", "null"], "description": "size_profile, slack_range, deficit_range, bridge_modes, and any setting that differs between build manifests, before any move; null when unknown."},
                            "band": {"type": "string", "enum": ["collapsed", "below_band", "in_band", "above_band", "saturated", "insufficient_data"]},
                            "action": {"type": "string", "enum": ["ease", "hold", "harden", "exhausted"]},
                            "confidence": {"type": "string", "enum": ["ok", "low"]},
                            "total_trials": {"type": "integer"},
                            "infra_error_trials": {"type": "integer"},
                            "valid_trials": {"type": "integer"},
                            "passed_trials": {"type": "integer"},
                            "pass_rate": {"type": ["number", "null"]},
                            "pass_rate_ci95": {"type": ["array", "null"], "items": {"type": "number"}},
                            "evaluated_levels": {"type": "array", "items": {"type": "integer"}},
                            "changes": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "knob": {"type": "string", "enum": ["size_profile", "slack_range", "deficit_range", "bridge_modes"]},
                                        "from": {"type": ["string", "array"]},
                                        "to": {"type": ["string", "array"]},
                                    },
                                },
                            },
                            "rungs_requested": {"type": "integer"},
                            "rungs_applied": {"type": "integer"},
                            "ladder_exhausted": {"type": "boolean"},
                            "notes": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
                "batches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "batch_id": {"type": "string"},
                            "slices": {"type": "array", "items": {"type": "string"}},
                            "config": {"type": "object"},
                            "argv": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
                "warnings": {"type": "array", "items": {"type": "string"}},
            },
        },
        "notes": [
            "build-training-batch settings are global per run, so slices needing the same settings share one entry in 'batches'. Each 'config' is a build-training-batch input object and 'argv' is the equivalent command.",
            "Trials that failed with receiver_error, missing_response or invalid_response_entry are excluded from pass rates. Reports without 'trials' and --oracle reports are refused.",
            "Apply one recommendation per re-evaluated checkpoint: eval-pilot --canonical-suite scores a fixed held-out set, so reapplying the same report only climbs the ladder further. Every result carries this warning.",
            "A slice whose failures are mostly truncated or unparseable is held with a note instead of being eased. MacroDAG trials labelled 'other' or 'unknown' are skipped with a warning.",
            "With --build-manifest, a built slice that the report does not cover is carried over unchanged, and an evaluated slice that no manifest covers is held with a null batch_id. A slice may appear in only one manifest.",
            "Prose levels and prompt style are carried through unchanged; collapsed slices may carry an advisory diagnostic note instead.",
            "Exit codes: 0 on success, 1 on an unusable report, invalid settings, or an --output that is empty or names an input file.",
        ],
        "examples": [
            "python3 -m cspgen calibrate-batch /tmp/eval_l2_latent.json --json",
            "python3 -m cspgen calibrate-batch /tmp/eval_l2_latent.json --build-manifest generated/training/manifest.json --seed 43 --output /tmp/next_batch.json",
        ],
    },
    {
        "name": "doctor",
        "description": (
            "Run a fast (< 2s) read-only offline health and inventory check "
            "(Python packages, 8/8 registries, 22 MacroDAG skeletons / 44 twins, "
            "10-pair held-out catalogs, env var booleans, and optional /models endpoint probe)."
        ),
        "reads": "theories/registry.py, theories/interlock_registry.py, configs/macro_dag/*.json, generated/macro_dag/*.json, catalogs/*/canonical.json, specs/pair_exclusion/*.json",
        "writes": "stdout (human summary or --json report)",
        "input_schema": {
            "type": "object",
            "properties": {
                "json": {
                    "type": "boolean",
                    "default": False,
                    "description": "Emit structured JSON health report to stdout.",
                },
                "check_endpoint": {
                    "type": "boolean",
                    "default": False,
                    "description": "Probe configured LLM_API_BASE /models endpoint (3s timeout; requires LLM_API_BASE).",
                },
            },
            "required": [],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "status": {"type": "string", "enum": ["PASS", "FAIL"]},
                "elapsed_s": {"type": "number"},
                "issues": {"type": "array", "items": {"type": "string"}},
                "python": {
                    "type": "object",
                    "properties": {
                        "executable": {"type": "string"},
                        "version": {"type": "string"},
                        "packages": {
                            "type": "object",
                            "properties": {
                                "networkx": {"type": "boolean"},
                                "pydantic": {"type": "boolean"},
                                "z3": {"type": "boolean"},
                                "clingo": {"type": "boolean"},
                                "litellm": {"type": "boolean"},
                                "dotenv": {"type": "boolean"},
                            },
                        },
                        "required_ok": {"type": "boolean"},
                        "missing_required": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "registries": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "theory_registry_count": {"type": "integer"},
                        "interlock_registry_count": {"type": "integer"},
                        "expected_count": {"type": "integer"},
                        "theories_present": {"type": "array", "items": {"type": "string"}},
                        "missing_theories": {"type": "array", "items": {"type": "string"}},
                        "extra_theories": {"type": "array", "items": {"type": "string"}},
                        "slots_present": {"type": "array", "items": {"type": "string"}},
                        "missing_slots": {"type": "array", "items": {"type": "string"}},
                        "extra_slots": {"type": "array", "items": {"type": "string"}},
                        "parity_ok": {"type": "boolean"},
                        "error": {"type": ["string", "null"]},
                    },
                },
                "macro_dag": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "skeleton_count": {"type": "integer"},
                        "expected_skeletons": {"type": "integer"},
                        "benchmark_twin_file_count": {"type": "integer"},
                        "expected_benchmark_twin_files": {"type": "integer"},
                    },
                },
                "held_out_catalogs": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "expected_min_pairs_per_theory": {"type": "integer"},
                        "theories_ok": {"type": "integer"},
                        "total_theories": {"type": "integer"},
                        "by_theory": {"type": "object"},
                    },
                },
                "endpoint_and_env": {
                    "type": "object",
                    "properties": {
                        "llm_api_base": {"type": ["string", "null"]},
                        "env_vars": {
                            "type": "object",
                            "properties": {
                                "LLM_API_KEY": {"type": "boolean"},
                                "OPENROUTER_API_KEY": {"type": "boolean"},
                                "GEMINI_API_KEY": {"type": "boolean"},
                                "OPENAI_API_KEY": {"type": "boolean"},
                                "ANTHROPIC_API_KEY": {"type": "boolean"},
                                "PROSE_MODEL": {"type": "boolean"},
                                "ADAPT_MODEL": {"type": "boolean"},
                                "EXTRACT_MODEL": {"type": "boolean"},
                                "RECEIVER_MODEL": {"type": "boolean"},
                            },
                        },
                        "endpoint_probe": {
                            "type": "object",
                            "properties": {
                                "checked": {"type": "boolean"},
                                "reachable": {"type": ["boolean", "null"]},
                                "status_code": {"type": ["integer", "null"]},
                                "models_count": {"type": ["integer", "null"]},
                                "error": {"type": ["string", "null"]},
                            },
                        },
                    },
                },
                "error_code": {"type": ["string", "null"]},
                "retryable": {"type": ["boolean", "null"]},
                "message": {"type": ["string", "null"]},
                "hint": {"type": ["string", "null"]},
            },
        },
        "notes": [
            "Read-only offline check (< 2s). Never performs network calls unless --check-endpoint is explicitly passed.",
            "Environment variable presence is strictly boolean; API keys and secret values are never printed.",
        ],
        "examples": [
            "python3 -m cspgen doctor --json",
            "python3 -m cspgen doctor --check-endpoint --json",
        ],
    },
    {
        "name": "fetch-catalogs",
        "description": (
            "Fetch and SHA-256-verify externalized pair_exclusion catalogs "
            "(annotated_n9.json, annotated_n10.json) from the pinned cspgen-datasets commit "
            "or a local --source-dir."
        ),
        "reads": "Pinned cspgen/cspgen-datasets HTTPS URLs or --source-dir <path>",
        "writes": "catalogs/pair_exclusion/{annotated_n9,annotated_n10}.json (or --dest / $CSPGEN_EXTERNAL_CATALOGS_DIR)",
        "positional_args": ["names"],
        "input_schema": {
            "type": "object",
            "properties": {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional catalog filenames to fetch (default: all external catalogs).",
                },
                "dest": {
                    "type": "string",
                    "description": "Destination directory (default: $CSPGEN_EXTERNAL_CATALOGS_DIR, repo catalogs/pair_exclusion, or ./catalogs/pair_exclusion).",
                },
                "source_dir": {
                    "type": "string",
                    "description": "Copy catalogs from a local directory instead of downloading over HTTPS.",
                },
                "verify_only": {
                    "type": "boolean",
                    "default": False,
                    "description": "Verify existing local catalogs match pinned SHA-256 checksums without downloading.",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": "Re-download or overwrite even if matching local files already exist.",
                },
                "timeout": {
                    "type": "number",
                    "default": 60.0,
                    "description": "HTTP request timeout in seconds (must be finite and > 0; default: 60).",
                },
                "json": {
                    "type": "boolean",
                    "default": False,
                    "description": "Emit structured JSON result or error envelope to stdout.",
                },
            },
            "required": [],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "dest": {"type": "string"},
                "verify_only": {"type": "boolean"},
                "force": {"type": "boolean"},
                "source_dir": {"type": ["string", "null"]},
                "datasets_repo": {"type": "string"},
                "datasets_commit": {"type": "string"},
                "catalogs": {
                    "type": "object",
                    "description": "Mapping of catalog filename to {status, path, sha256}.",
                    "additionalProperties": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": ["fetched", "cached", "verified"]},
                            "path": {"type": "string"},
                            "sha256": {"type": "string"},
                        },
                    },
                },
                "error_code": {"type": ["string", "null"]},
                "retryable": {"type": ["boolean", "null"]},
                "message": {"type": ["string", "null"]},
                "hint": {"type": ["string", "null"]},
            },
        },
        "notes": [
            "Equivalent to `python3 -m tools.fetch_catalogs` (preserved for backwards compatibility).",
            "Validates SHA-256 checksums against the pinned cspgen/cspgen-datasets commit before atomically replacing destination files.",
            "Pass --source-dir <path> for fully offline installs from a local cspgen-datasets checkout.",
            "--verify-only performs read-only verification of --dest and cannot be combined with --force or --source-dir.",
        ],
        "examples": [
            "python3 -m cspgen fetch-catalogs --json",
            "python3 -m cspgen fetch-catalogs --verify-only --json",
            "python3 -m cspgen fetch-catalogs --source-dir /path/to/cspgen-datasets --dest /tmp/catalogs --json",
        ],
    },
]

PIPELINE_NOTES = [
    "N semantics: pair_exclusion n=prey count (total objects=n+1). step_precedence n=total entity count. critical_path_scheduling n=task count. temporal_clause_logic n=total proposition count.",
    "Model env vars: PROSE_MODEL (shared fallback), ADAPT_MODEL (L3 adapt only), EXTRACT_MODEL (extract only), RECEIVER_MODEL (eval-pilot receiver). Flag overrides env var.",
    "schemas/{theory}/certified_puzzle_spec.json is the canonical output contract for puzzle specs (synthesize, certify-prose, and verify).",
    "Bootstrap: python3 -m cspgen --schema prints this manifest. Use it to discover all stage contracts.",
    "Corpus: generated/<theory>/ is the persistent certified puzzle repository. It accumulates certified specs across runs and is NOT an ephemeral build directory. Valid input to verify and certify-prose.",
    "Configs: configs/<theory>/ contains saved synthesis parameter presets. Format: {theory, meta: {target_tier, seeds}, parameters: {tau, n, lmin, npaths, tighten, prune}, runtime: {budget}}. Generated via explore --write; pass to synthesize --config <path>. Inline flags override config values.",
]
