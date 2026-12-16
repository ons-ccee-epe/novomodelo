//! Scalar parameter cross-validation against the parsed hydro slice.
//!
//! Provides [`validate_scalar_parameters`], which checks a [`Vec<ScalarParameter>`] that has
//! already passed the per-file structural and schema validations from
//! `constraints/generic_parameters.json`. Its rules are the `scalar_parameters.*` entries of
//! [`RULES`](super::rules::RULES); the uniqueness rule is defense in depth against callers
//! that bypass the loader.
//!
//! The function never short-circuits.  Every violation is appended to `ctx`
//! before the function returns, so the caller receives a complete diagnostic
//! list in a single pass.

use std::collections::HashSet;

use novomodelo_core::{
    Bus, ComputedParameter, EntityId, Hydro, Load, ParameterKind, ScalarParameter,
};

use super::{ValidationContext, rules};

// ── Public entry point ────────────────────────────────────────────────────────

/// Cross-validates a parameter list against the parsed hydros, loads, buses and stage
/// count (the `scalar_parameters.*` rules).
///
/// Appends one [`super::ValidationEntry`] to `ctx` per violation found; the
/// function is infallible — all results flow through `ctx`. `n_stages` counts
/// study stages (`stage.id >= 0`).
pub fn validate_scalar_parameters(
    parameters: &[ScalarParameter],
    hydros: &[Hydro],
    loads: &[Load],
    buses: &[Bus],
    n_stages: usize,
    ctx: &mut ValidationContext,
) {
    let hydro_ids: HashSet<EntityId> = hydros.iter().map(|h| h.id).collect();
    let load_ids: HashSet<EntityId> = loads.iter().map(|l| l.id).collect();
    let bus_ids: HashSet<EntityId> = buses.iter().map(|b| b.id).collect();

    check_computed_hydro_references(parameters, &hydro_ids, ctx);
    check_computed_load_references(parameters, &load_ids, &bus_ids, ctx);
    check_per_stage_lengths(parameters, n_stages, ctx);
    check_global_uniqueness(parameters, ctx);
}

// ── Private helpers ───────────────────────────────────────────────────────────

fn check_computed_hydro_references(
    parameters: &[ScalarParameter],
    hydro_ids: &HashSet<EntityId>,
    ctx: &mut ValidationContext,
) {
    for param in parameters {
        if let ParameterKind::Computed { computed_spec: c } = param.kind {
            let Some(hid) = c.hydro_id() else {
                continue;
            };
            if !hydro_ids.contains(&hid) {
                ctx.emit(
                    &rules::SCALAR_PARAMETER_UNDECLARED_HYDRO,
                    "constraints/generic_parameters.json",
                    Some(format!("{}.computed_spec.hydro_id", param.name)),
                    format!(
                        "parameter '{}' references non-existent hydro id {}",
                        param.name, hid.0
                    ),
                );
            }
        }
    }
}

fn check_computed_load_references(
    parameters: &[ScalarParameter],
    load_ids: &HashSet<EntityId>,
    bus_ids: &HashSet<EntityId>,
    ctx: &mut ValidationContext,
) {
    for param in parameters {
        let ParameterKind::Computed { computed_spec } = param.kind else {
            continue;
        };
        match computed_spec {
            ComputedParameter::LoadMeanMw { load_id } if !load_ids.contains(&load_id) => {
                ctx.emit(
                    &rules::SCALAR_PARAMETER_UNDECLARED_LOAD,
                    "constraints/generic_parameters.json",
                    Some(format!("{}.computed_spec.load_id", param.name)),
                    format!(
                        "parameter '{}' references non-existent load id {}",
                        param.name, load_id.0
                    ),
                );
            }
            ComputedParameter::BusLoadMeanMw { bus_id } if !bus_ids.contains(&bus_id) => {
                ctx.emit(
                    &rules::SCALAR_PARAMETER_UNDECLARED_BUS,
                    "constraints/generic_parameters.json",
                    Some(format!("{}.computed_spec.bus_id", param.name)),
                    format!(
                        "parameter '{}' references non-existent bus id {}",
                        param.name, bus_id.0
                    ),
                );
            }
            _ => {}
        }
    }
}

fn check_per_stage_lengths(
    parameters: &[ScalarParameter],
    n_stages: usize,
    ctx: &mut ValidationContext,
) {
    for param in parameters {
        if let ParameterKind::PerStage { ref values } = param.kind {
            let actual = values.len();
            if actual != n_stages {
                ctx.emit(
                    &rules::SCALAR_PARAMETER_STAGE_COUNT,
                    "constraints/generic_parameters.json",
                    Some(param.name.as_str()),
                    format!(
                        "parameter '{}' has {} values but expected {} (n_stages)",
                        param.name, actual, n_stages
                    ),
                );
            }
        }
    }
}

fn check_global_uniqueness(parameters: &[ScalarParameter], ctx: &mut ValidationContext) {
    let mut seen_ids: HashSet<EntityId> = HashSet::with_capacity(parameters.len());
    let mut seen_names: HashSet<&str> = HashSet::with_capacity(parameters.len());

    for param in parameters {
        if !seen_ids.insert(param.id) {
            ctx.emit(
                &rules::SCALAR_PARAMETER_DUPLICATE,
                "constraints/generic_parameters.json",
                Some(format!("id={}", param.id.0)),
                format!(
                    "duplicate parameter id {} (name: '{}')",
                    param.id.0, param.name
                ),
            );
        }

        if !seen_names.insert(param.name.as_str()) {
            ctx.emit(
                &rules::SCALAR_PARAMETER_DUPLICATE,
                "constraints/generic_parameters.json",
                Some(param.name.as_str()),
                format!("duplicate parameter name '{}'", param.name),
            );
        }
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use novomodelo_core::{
        ComputedParameter, EntityId, Hydro, ParameterKind, ScalarParameter, SystemBuilder,
        test_support::{LoadSpec, make_load},
    };

    use super::*;
    use crate::{
        test_support::{make_bus_with_deficit, make_hydro, penalties_all},
        validation::ErrorKind,
    };

    // ── Fixture helpers ───────────────────────────────────────────────────────

    /// Build a minimal [`System`] containing hydros with the given ids.
    ///
    /// A single bus (id=1) is added so `SystemBuilder` does not reject the input.
    fn system_with_hydros(ids: &[i32]) -> novomodelo_core::System {
        let mut bus = make_bus_with_deficit(1, 500.0);
        bus.excess_cost = 0.0;

        let hydros: Vec<Hydro> = ids.iter().map(|&id| minimal_hydro(id)).collect();

        SystemBuilder::new()
            .buses(vec![bus])
            .hydros(hydros)
            .build()
            .unwrap()
    }

    fn minimal_hydro(id: i32) -> Hydro {
        let mut hydro = make_hydro(id, None);
        hydro.max_turbined_m3s = 200.0;
        hydro.max_generation_mw = 200.0;
        hydro.penalties = penalties_all(0.0);
        hydro.declare_mirror_unit_group(EntityId(1));
        hydro
    }

    fn computed_param(id: i32, name: &str, c: ComputedParameter) -> ScalarParameter {
        ScalarParameter {
            id: EntityId(id),
            name: name.to_string(),
            kind: ParameterKind::Computed { computed_spec: c },
        }
    }

    fn constant_param(id: i32, name: &str, value: f64) -> ScalarParameter {
        ScalarParameter {
            id: EntityId(id),
            name: name.to_string(),
            kind: ParameterKind::Constant { value },
        }
    }

    fn per_stage_param(id: i32, name: &str, values: Vec<f64>) -> ScalarParameter {
        ScalarParameter {
            id: EntityId(id),
            name: name.to_string(),
            kind: ParameterKind::PerStage { values },
        }
    }

    fn load_on_bus(id: i32, bus_id: i32) -> Load {
        make_load(LoadSpec {
            id,
            name: format!("Load {id}"),
            bus_id,
        })
    }

    fn validate_against(
        params: &[ScalarParameter],
        loads: &[Load],
        buses: &[Bus],
    ) -> ValidationContext {
        let mut ctx = ValidationContext::new();
        validate_scalar_parameters(params, &[], loads, buses, 3, &mut ctx);
        ctx
    }

    // ── Tests ─────────────────────────────────────────────────────────────────

    #[test]
    fn test_computed_unknown_hydro_id_appends_cross_reference_entry() {
        let system = system_with_hydros(&[1, 2]);
        let params = vec![computed_param(
            1,
            "rho_eq_h99",
            ComputedParameter::EquivalentProductivity {
                hydro_id: EntityId(99),
            },
        )];
        let mut ctx = ValidationContext::new();

        validate_scalar_parameters(
            &params,
            system.hydros(),
            system.loads(),
            system.buses(),
            3,
            &mut ctx,
        );

        assert!(ctx.has_errors(), "should have at least one error");
        let errors = ctx.errors();
        assert_eq!(errors.len(), 1);
        let entry = errors[0];
        assert_eq!(entry.kind, ErrorKind::InvalidReference);
        assert_eq!(
            entry.file.to_str().unwrap(),
            "constraints/generic_parameters.json"
        );
        assert!(
            entry.message.contains("99"),
            "message should name the missing hydro id, got: {}",
            entry.message
        );
    }

    #[test]
    fn test_per_stage_length_mismatch_appends_schema_entry() {
        let system = system_with_hydros(&[1]);
        let params = vec![per_stage_param(1, "alpha", vec![1.0, 2.0])]; // len=2, expected 4
        let mut ctx = ValidationContext::new();

        validate_scalar_parameters(
            &params,
            system.hydros(),
            system.loads(),
            system.buses(),
            4,
            &mut ctx,
        );

        assert!(ctx.has_errors());
        let errors = ctx.errors();
        assert_eq!(errors.len(), 1);
        let entry = errors[0];
        assert_eq!(entry.kind, ErrorKind::SchemaViolation);
        assert_eq!(
            entry.file.to_str().unwrap(),
            "constraints/generic_parameters.json"
        );
        assert!(
            entry.message.contains('2'),
            "message should name actual length 2, got: {}",
            entry.message
        );
        assert!(
            entry.message.contains('4'),
            "message should name expected length 4, got: {}",
            entry.message
        );
    }

    #[test]
    fn test_duplicate_id_appends_entry() {
        let system = system_with_hydros(&[]);
        let params = vec![
            constant_param(42, "alpha", 1.0),
            constant_param(42, "beta", 2.0), // duplicate id
        ];
        let mut ctx = ValidationContext::new();

        validate_scalar_parameters(
            &params,
            system.hydros(),
            system.loads(),
            system.buses(),
            3,
            &mut ctx,
        );

        assert!(ctx.has_errors());
        let errors = ctx.errors();
        assert!(
            errors
                .iter()
                .any(|e| e.message.to_lowercase().contains("duplicate")
                    && e.message.contains("42")),
            "expected a duplicate-id error naming id 42, got: {:?}",
            errors.iter().map(|e| &e.message).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_duplicate_name_case_sensitive_appends_entry() {
        let system = system_with_hydros(&[]);

        // Exact-same name "rho" — should produce one error.
        let params_dup = vec![constant_param(1, "rho", 1.0), constant_param(2, "rho", 2.0)];
        let mut ctx_dup = ValidationContext::new();
        validate_scalar_parameters(
            &params_dup,
            system.hydros(),
            system.loads(),
            system.buses(),
            3,
            &mut ctx_dup,
        );
        assert!(
            ctx_dup.has_errors(),
            "duplicate name 'rho' should produce an error"
        );
        assert!(
            ctx_dup.errors().iter().any(|e| e.message.contains("rho")),
            "error message should name 'rho'"
        );

        // Different case "rho" vs "Rho" — should produce NO error.
        let params_case = vec![constant_param(3, "rho", 1.0), constant_param(4, "Rho", 2.0)];
        let mut ctx_case = ValidationContext::new();
        validate_scalar_parameters(
            &params_case,
            system.hydros(),
            system.loads(),
            system.buses(),
            3,
            &mut ctx_case,
        );
        assert!(
            !ctx_case.has_errors(),
            "'rho' and 'Rho' are different names; should produce no error"
        );
    }

    #[test]
    fn test_fully_valid_inputs_appends_nothing() {
        let system = system_with_hydros(&[1, 2, 3]);
        let params = vec![
            computed_param(
                1,
                "rho_eq_h1",
                ComputedParameter::EquivalentProductivity {
                    hydro_id: EntityId(1),
                },
            ),
            per_stage_param(2, "load_factor", vec![1.0, 1.1, 0.9]),
            constant_param(3, "penalty_coeff", 500.0),
        ];
        let mut ctx = ValidationContext::new();

        validate_scalar_parameters(
            &params,
            system.hydros(),
            system.loads(),
            system.buses(),
            3,
            &mut ctx,
        );

        assert!(
            !ctx.has_errors(),
            "fully valid inputs should append no errors"
        );
    }

    #[test]
    fn test_no_short_circuit_collects_all_violations() {
        let system = system_with_hydros(&[1]);

        // Computed param referencing missing hydro id 99 (Check A miss)
        // AND per-stage param with wrong length (Check B miss)
        let params = vec![
            computed_param(
                1,
                "rho_eq_h99",
                ComputedParameter::EquivalentProductivity {
                    hydro_id: EntityId(99),
                },
            ),
            per_stage_param(2, "alpha", vec![1.0, 2.0]), // len=2, expected 4
        ];
        let mut ctx = ValidationContext::new();

        validate_scalar_parameters(
            &params,
            system.hydros(),
            system.loads(),
            system.buses(),
            4,
            &mut ctx,
        );

        assert!(ctx.has_errors());
        assert!(
            ctx.errors().len() >= 2,
            "both violations must be collected; got {} errors",
            ctx.errors().len()
        );
    }

    #[test]
    fn test_exhaustive_hydro_id_extraction_for_every_variant() {
        // Every ComputedParameter variant points at hydro id=1, which exists.
        let system = system_with_hydros(&[1]);
        let params = vec![
            computed_param(
                1,
                "rho_eq",
                ComputedParameter::EquivalentProductivity {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                2,
                "rho_acum",
                ComputedParameter::AccumulatedProductivity {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                3,
                "v_ref",
                ComputedParameter::ReferenceVolume {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                4,
                "q_ref",
                ComputedParameter::ReferenceTurbine {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                5,
                "v_min",
                ComputedParameter::MinStorage {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                6,
                "v_max",
                ComputedParameter::MaxStorage {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                7,
                "rho_esp",
                ComputedParameter::SpecificProductivity {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                8,
                "rho_eq_int",
                ComputedParameter::IntegratedEquivalentProductivity {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                9,
                "rho_acum_int",
                ComputedParameter::IntegratedAccumulatedProductivity {
                    hydro_id: EntityId(1),
                },
            ),
            computed_param(
                10,
                "e_max",
                ComputedParameter::MaxStoredEnergy {
                    hydro_id: EntityId(1),
                },
            ),
        ];
        let mut ctx = ValidationContext::new();

        validate_scalar_parameters(
            &params,
            system.hydros(),
            system.loads(),
            system.buses(),
            0,
            &mut ctx,
        );

        assert!(
            !ctx.has_errors(),
            "every ComputedParameter variant with a valid hydro id should produce no errors; \
             got: {:?}",
            ctx.errors().iter().map(|e| &e.message).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_load_mean_of_an_undeclared_load_is_refused() {
        let params = vec![
            computed_param(
                1,
                "served",
                ComputedParameter::LoadMeanMw {
                    load_id: EntityId(1),
                },
            ),
            computed_param(
                2,
                "ghost",
                ComputedParameter::LoadMeanMw {
                    load_id: EntityId(99),
                },
            ),
        ];

        let ctx = validate_against(&params, &[load_on_bus(1, 1)], &[]);

        let errors = ctx.errors();
        assert_eq!(errors.len(), 1, "{errors:?}");
        let entry = errors[0];
        assert_eq!(
            rules::SCALAR_PARAMETER_UNDECLARED_LOAD.id,
            "scalar_parameters.D"
        );
        assert_eq!(entry.kind, rules::SCALAR_PARAMETER_UNDECLARED_LOAD.kind);
        assert_eq!(entry.kind, ErrorKind::InvalidReference);
        assert_eq!(
            entry.file.to_str().unwrap(),
            "constraints/generic_parameters.json"
        );
        assert_eq!(entry.entity.as_deref(), Some("ghost.computed_spec.load_id"));
        assert_eq!(
            entry.message,
            "parameter 'ghost' references non-existent load id 99"
        );
    }

    #[test]
    fn a_bus_load_mean_of_an_undeclared_bus_is_refused() {
        let params = vec![
            computed_param(
                1,
                "served",
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(1),
                },
            ),
            computed_param(
                2,
                "ghost",
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(99),
                },
            ),
        ];

        let ctx = validate_against(&params, &[], &[make_bus_with_deficit(1, 500.0)]);

        let errors = ctx.errors();
        assert_eq!(errors.len(), 1, "{errors:?}");
        let entry = errors[0];
        assert_eq!(
            rules::SCALAR_PARAMETER_UNDECLARED_BUS.id,
            "scalar_parameters.E"
        );
        assert_eq!(entry.kind, rules::SCALAR_PARAMETER_UNDECLARED_BUS.kind);
        assert_eq!(entry.kind, ErrorKind::InvalidReference);
        assert_eq!(
            entry.file.to_str().unwrap(),
            "constraints/generic_parameters.json"
        );
        assert_eq!(entry.entity.as_deref(), Some("ghost.computed_spec.bus_id"));
        assert_eq!(
            entry.message,
            "parameter 'ghost' references non-existent bus id 99"
        );
    }

    #[test]
    fn a_bus_load_mean_of_a_declared_bus_without_loads_is_accepted() {
        let params = vec![computed_param(
            1,
            "idle_bus",
            ComputedParameter::BusLoadMeanMw {
                bus_id: EntityId(2),
            },
        )];
        let buses = [
            make_bus_with_deficit(1, 500.0),
            make_bus_with_deficit(2, 500.0),
        ];

        let ctx = validate_against(&params, &[load_on_bus(1, 1)], &buses);

        assert!(
            !ctx.has_errors(),
            "a declared bus with no load is valid; got: {:?}",
            ctx.errors().iter().map(|e| &e.message).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_system_load_mean_needs_no_reference() {
        let params = vec![computed_param(
            1,
            "total",
            ComputedParameter::SystemLoadMeanMw,
        )];

        let ctx = validate_against(&params, &[], &[]);

        assert!(
            !ctx.has_errors(),
            "a system load mean references nothing; got: {:?}",
            ctx.errors().iter().map(|e| &e.message).collect::<Vec<_>>()
        );
    }

    #[test]
    fn load_and_bus_references_are_checked_in_the_same_pass_without_stopping() {
        let params = vec![
            computed_param(
                1,
                "ghost_load",
                ComputedParameter::LoadMeanMw {
                    load_id: EntityId(98),
                },
            ),
            computed_param(
                2,
                "ghost_bus",
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(99),
                },
            ),
        ];

        let ctx = validate_against(&params, &[], &[]);

        let messages: Vec<&str> = ctx.errors().iter().map(|e| e.message.as_str()).collect();
        assert_eq!(
            messages,
            [
                "parameter 'ghost_load' references non-existent load id 98",
                "parameter 'ghost_bus' references non-existent bus id 99",
            ]
        );
    }
}
