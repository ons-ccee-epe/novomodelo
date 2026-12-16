//! Assemble the resolved generic-constraint echo from the built stage templates.
//!
//! Projects a [`GenericConstraintEcho`] from the data the LP builder actually consumed: the
//! per-stage row entries (bounds, block, slack), the resolved generic coefficients (term values,
//! per-solve sides, conditions, plant capacities read), and the system's generic constraints
//! (LHS terms). One row per active `(stage, block)` LP row, one term per resolved LHS term of
//! the row, and one data read per plant capacity its constraint reads. Each set is in canonical
//! `(constraint, stage, block)` order, a row's terms by term index, and declaration-order
//! invariant.

use std::fmt::Write;

use novomodelo_core::{EntityId, GenericConstraint, System, VariableRef};
use novomodelo_io::{
    GenericConstraintDataReadEcho, GenericConstraintEcho, GenericConstraintEchoKey,
    GenericConstraintRowEcho, GenericConstraintTermEcho,
};

use crate::lp::builder::GenericConstraintRowEntry;
use crate::policy::resolved_generic_coefficients::{BoundSide, ResolvedGenericCoefficients};
use crate::{SddpError, StudySetup};

/// Build the resolved generic-constraint echo for `setup`/`system`, each row set in canonical
/// `(constraint, stage, block)` order, a row's terms by term index.
///
/// # Errors
///
/// [`SddpError::UnresolvedGenericCapacity`] when a plant capacity a constraint reads has no
/// setup value.
pub fn build_generic_constraint_echo(
    setup: &StudySetup,
    system: &System,
) -> Result<GenericConstraintEcho, SddpError> {
    build_echo_from_parts(
        &setup
            .inputs
            .stage_data
            .stage_templates
            .generic_constraint_row_entries,
        &setup.inputs.study_stage_ids,
        &setup.inputs.stage_data.resolved_generic_coefficients,
        system.generic_constraints(),
    )
}

/// Assemble the echo from the raw parts — decoupled from `StudySetup` so the assembly is
/// unit-testable without a full setup. `entries_per_stage` is indexed `[stage][row]`;
/// `stage_ids[s]` is the study stage id; `constraints` is joined by a row's `constraint_idx`.
// Rationale (cast lints): block and term indices are stage-local counts far below
// i32::MAX; the echo's i32 columns are Parquet Int32.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn build_echo_from_parts(
    entries_per_stage: &[Vec<GenericConstraintRowEntry>],
    stage_ids: &[i32],
    coefficients: &ResolvedGenericCoefficients,
    constraints: &[GenericConstraint],
) -> Result<GenericConstraintEcho, SddpError> {
    let mut echo = GenericConstraintEcho::default();

    for (stage_idx, entries) in entries_per_stage.iter().enumerate() {
        for entry in entries {
            let constraint_idx = entry.constraint_idx;
            let constraint = &constraints[constraint_idx];
            let key = GenericConstraintEchoKey {
                stage_id: stage_ids[stage_idx],
                block_id: (!entry.is_stage_level).then_some(entry.block_idx as i32),
                constraint_id: constraint.id.0,
            };
            let lower_per_solve = entry.bound_lower.is_some()
                && coefficients.side_is_per_solve(constraint_idx, BoundSide::Lower);
            let upper_per_solve = entry.bound_upper.is_some()
                && coefficients.side_is_per_solve(constraint_idx, BoundSide::Upper);
            echo.rows.push(GenericConstraintRowEcho {
                key,
                constraint_name: constraint.name.clone(),
                bound_lower: entry.bound_lower.filter(|_| !lower_per_solve),
                bound_upper: entry.bound_upper.filter(|_| !upper_per_solve),
                // From the layout's endpoints, where a per-solve side is the infinity of its side.
                derived_shape: derived_shape(entry.bound_lower, entry.bound_upper).to_string(),
                slack: entry.slack,
                lower_per_solve,
                upper_per_solve,
                has_active_when: coefficients.is_gated(constraint_idx),
            });

            for (term_idx, term) in constraint.expression.terms.iter().enumerate() {
                let parts = variable_parts(&term.variable);
                echo.terms.push(GenericConstraintTermEcho {
                    key,
                    term_index: term_idx as i32,
                    variable_kind: parts.kind.to_string(),
                    variable: parts.label(),
                    variable_entity_id: parts.entity_id.0,
                    variable_block_id: parts.block.one().map(|block| block as i32),
                    variable_bus_id: parts.bus.one().map(|bus| bus.0),
                    coefficient: coefficients.term_value(
                        constraint_idx,
                        term_idx,
                        stage_idx,
                        entry.block_idx,
                    ),
                });
            }
            for &(atom, id) in coefficients.capacity_reads(constraint_idx) {
                let value = coefficients
                    .setup_value(id, stage_idx, entry.block_idx)
                    .ok_or(SddpError::UnresolvedGenericCapacity {
                        constraint_id: constraint.id.0,
                        hydro_id: atom.hydro_id.0,
                        stage: stage_idx,
                        block: entry.block_idx,
                    })?;
                echo.data_reads.push(GenericConstraintDataReadEcho {
                    key,
                    data_kind: "hydro_availability".to_string(),
                    data_entity_id: atom.hydro_id.0,
                    data_block_id: atom.block_id.map(|block| block as i32),
                    value,
                });
            }
        }
    }

    // Canonical order is a function of the resolved model, so it does not depend on the
    // stage-major walk order — the declaration-order-invariance guarantee. The sorts are
    // stable, so a row's terms keep their term order and its data reads their plant-then-block
    // order.
    let order = |key: &GenericConstraintEchoKey| (key.constraint_id, key.stage_id, key.block_id);
    echo.rows.sort_by_key(|row| order(&row.key));
    echo.terms.sort_by_key(|term| order(&term.key));
    echo.data_reads.sort_by_key(|read| order(&read.key));
    Ok(echo)
}

/// Shape label from the bound null-pattern (never an authored sense).
fn derived_shape(bound_lower: Option<f64>, bound_upper: Option<f64>) -> &'static str {
    match (bound_lower, bound_upper) {
        (Some(l), Some(u)) => {
            // Exact (bit-identical) equality, never a tolerance — a narrow band
            // must stay "band".
            if l.to_bits() == u.to_bits() {
                "equality"
            } else {
                "band"
            }
        }
        (Some(_), None) => "floor",
        (None, Some(_)) => "cap",
        (None, None) => {
            debug_assert!(
                false,
                "generic-constraint row has neither bound endpoint; referential validation guarantees at least one"
            );
            "open"
        }
    }
}

/// A block or bus selector of a variable reference.
#[derive(Clone, Copy)]
enum Selector<T> {
    /// The kind takes no such selector.
    Absent,
    /// `all`: every block, or every bus cell of the plant summed.
    All,
    One(T),
}

impl<T> From<Option<T>> for Selector<T> {
    fn from(selector: Option<T>) -> Self {
        selector.map_or(Self::All, Self::One)
    }
}

impl<T> Selector<T> {
    fn one(self) -> Option<T> {
        match self {
            Self::One(value) => Some(value),
            Self::Absent | Self::All => None,
        }
    }
}

/// A variable reference's `"kind"` discriminant, its entity, and its block and bus selectors.
struct VariableParts {
    kind: &'static str,
    entity_id: EntityId,
    block: Selector<usize>,
    bus: Selector<EntityId>,
}

impl VariableParts {
    /// The `"kind(args)"` display string: `id`, then each selector the kind takes.
    fn label(&self) -> String {
        let mut label = format!("{}(id={}", self.kind, self.entity_id.0);
        match self.bus {
            Selector::Absent => {}
            Selector::All => label.push_str(", bus=all"),
            Selector::One(bus) => {
                let _ = write!(label, ", bus={}", bus.0);
            }
        }
        match self.block {
            Selector::Absent => {}
            Selector::All => label.push_str(", block=all"),
            Selector::One(block) => {
                let _ = write!(label, ", block={block}");
            }
        }
        label.push(')');
        label
    }
}

/// The exhaustive `match` makes a new [`VariableRef`] variant a compile error.
// Rationale: one exhaustive match over the variable catalog; splitting would scatter the
// catalog and drop the compile-time exhaustiveness check.
#[allow(clippy::too_many_lines)]
fn variable_parts(v: &VariableRef) -> VariableParts {
    let (kind, entity_id, block, bus) = match *v {
        VariableRef::HydroStorage { hydro_id } => (
            "hydro_storage",
            hydro_id,
            Selector::Absent,
            Selector::Absent,
        ),
        VariableRef::HydroTurbined {
            hydro_id,
            block_id,
            bus_id,
        } => ("hydro_turbined", hydro_id, block_id.into(), bus_id.into()),
        VariableRef::HydroSpillage { hydro_id, block_id } => (
            "hydro_spillage",
            hydro_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::HydroDiversion { hydro_id, block_id } => (
            "hydro_diversion",
            hydro_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::HydroOutflow { hydro_id, block_id } => {
            ("hydro_outflow", hydro_id, block_id.into(), Selector::Absent)
        }
        VariableRef::HydroGeneration {
            hydro_id,
            block_id,
            bus_id,
        } => ("hydro_generation", hydro_id, block_id.into(), bus_id.into()),
        VariableRef::HydroEvaporation { hydro_id, block_id } => (
            "hydro_evaporation",
            hydro_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::HydroWithdrawal { hydro_id } => (
            "hydro_withdrawal",
            hydro_id,
            Selector::Absent,
            Selector::Absent,
        ),
        VariableRef::ThermalGeneration {
            thermal_id,
            block_id,
        } => (
            "thermal_generation",
            thermal_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::LineDirect { line_id, block_id } => {
            ("line_direct", line_id, block_id.into(), Selector::Absent)
        }
        VariableRef::LineReverse { line_id, block_id } => {
            ("line_reverse", line_id, block_id.into(), Selector::Absent)
        }
        VariableRef::LineExchange { line_id, block_id } => {
            ("line_exchange", line_id, block_id.into(), Selector::Absent)
        }
        VariableRef::BusDeficit { bus_id, block_id } => {
            ("bus_deficit", bus_id, block_id.into(), Selector::Absent)
        }
        VariableRef::BusExcess { bus_id, block_id } => {
            ("bus_excess", bus_id, block_id.into(), Selector::Absent)
        }
        VariableRef::PumpingFlow {
            station_id,
            block_id,
        } => (
            "pumping_flow",
            station_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::PumpingPower {
            station_id,
            block_id,
        } => (
            "pumping_power",
            station_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::ContractImport {
            contract_id,
            block_id,
        } => (
            "contract_import",
            contract_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::ContractExport {
            contract_id,
            block_id,
        } => (
            "contract_export",
            contract_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::NonControllableGeneration {
            source_id,
            block_id,
        } => (
            "non_controllable_generation",
            source_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::NonControllableCurtailment {
            source_id,
            block_id,
        } => (
            "non_controllable_curtailment",
            source_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::AnticipatedDecision { thermal_id } => (
            "anticipated_decision",
            thermal_id,
            Selector::Absent,
            Selector::Absent,
        ),
        VariableRef::HydroInflow { hydro_id, block_id } => {
            ("hydro_inflow", hydro_id, block_id.into(), Selector::Absent)
        }
        VariableRef::HydroStorageInitial { hydro_id, block_id } => (
            "hydro_storage_initial",
            hydro_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::HydroStorageFinal { hydro_id, block_id } => (
            "hydro_storage_final",
            hydro_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::HydroUsefulVolumeInitial { hydro_id, block_id } => (
            "hydro_useful_volume_initial",
            hydro_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::HydroUsefulVolumeFinal { hydro_id, block_id } => (
            "hydro_useful_volume_final",
            hydro_id,
            block_id.into(),
            Selector::Absent,
        ),
        VariableRef::HydroOutflowVolume { hydro_id } => (
            "hydro_outflow_volume",
            hydro_id,
            Selector::Absent,
            Selector::Absent,
        ),
        VariableRef::HydroDiversionVolume { hydro_id } => (
            "hydro_diversion_volume",
            hydro_id,
            Selector::Absent,
            Selector::Absent,
        ),
        VariableRef::PumpingVolume { station_id } => (
            "pumping_volume",
            station_id,
            Selector::Absent,
            Selector::Absent,
        ),
    };
    VariableParts {
        kind,
        entity_id,
        block,
        bus,
    }
}

/// Return `(kind_tag, rendered_label)` for a variable reference — the `"kind"`
/// discriminant and the `"kind(args)"` display string.
pub(crate) fn render_variable(v: &VariableRef) -> (&'static str, String) {
    let parts = variable_parts(v);
    (parts.kind, parts.label())
}

#[cfg(test)]
mod tests {
    use super::*;
    use novomodelo_core::test_support::{HydroSpec, make_hydro};
    use novomodelo_core::{
        ConstraintExpression, HydroUnitGroupBoundsCountsSpec, LinearTerm, PenaltyBasis,
        ResolvedHydroUnitGroupBounds, ScalarExpr, SlackConfig, StageId,
    };
    use novomodelo_io::constraints::scenario::{
        AvailabilityAtom, CompareOp, DataAtom, ResolvedCondition,
    };
    use novomodelo_io::constraints::{ConstraintScenario, ScenarioLayer};

    use crate::ResolvedParameters;
    use crate::policy::resolved_generic_coefficients::{LoadBuses, ScenarioSources};

    const PER_UNIT_5000: Option<SlackConfig> = Some(SlackConfig {
        penalty: 5000.0,
        penalty_basis: PenaltyBasis::PerUnit,
    });

    fn entry(
        constraint_idx: usize,
        entity_id: i32,
        block_idx: usize,
        is_stage_level: bool,
        bound_lower: Option<f64>,
        bound_upper: Option<f64>,
        slack: Option<SlackConfig>,
    ) -> GenericConstraintRowEntry {
        GenericConstraintRowEntry {
            constraint_idx,
            entity_id,
            block_idx,
            is_stage_level,
            bound_lower,
            bound_upper,
            slack,
            slack_plus_col: None,
            slack_minus_col: None,
        }
    }

    fn constraint(id: i32, name: &str, terms: Vec<LinearTerm>) -> GenericConstraint {
        GenericConstraint {
            id: EntityId(id),
            name: name.to_string(),
            description: None,
            expression: ConstraintExpression { terms },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        }
    }

    fn coefficients(
        constraints: &[GenericConstraint],
        resolved: &ResolvedParameters,
        stage_ids: &[i32],
        entries: &[Vec<GenericConstraintRowEntry>],
    ) -> ResolvedGenericCoefficients {
        let study_stage_ids: Vec<StageId> = stage_ids.iter().copied().map(StageId).collect();
        let block_counts: Vec<usize> = entries
            .iter()
            .map(|stage| stage.iter().map(|e| e.block_idx + 1).fold(1, usize::max))
            .collect();
        ResolvedGenericCoefficients::build(constraints, resolved, &study_stage_ids, &block_counts)
            .unwrap()
    }

    fn thermal(id: i32) -> VariableRef {
        VariableRef::ThermalGeneration {
            thermal_id: EntityId(id),
            block_id: None,
        }
    }

    fn build(
        entries: &[Vec<GenericConstraintRowEntry>],
        stage_ids: &[i32],
        resolved: &ResolvedParameters,
        constraints: &[GenericConstraint],
    ) -> GenericConstraintEcho {
        build_echo_from_parts(
            entries,
            stage_ids,
            &coefficients(constraints, resolved, stage_ids, entries),
            constraints,
        )
        .unwrap()
    }

    const PLANT_14_MW: f64 = 300.0;
    const BUS_1: [EntityId; 1] = [EntityId(1)];
    const BUS_1_LOAD_1: [(EntityId, EntityId); 1] = [(EntityId(1), EntityId(1))];

    /// The owner of `constraints` over one study stage of one block, with plant 14, one unit
    /// group of [`PLANT_14_MW`], behind the capacities of `layer`, and bus 1, whose load is drawn
    /// as noise, behind its loads.
    fn scenario_coefficients(
        constraints: &[GenericConstraint],
        layer: &ScenarioLayer,
    ) -> ResolvedGenericCoefficients {
        let hydros = [make_hydro(HydroSpec {
            id: 14,
            max_generation_mw: PLANT_14_MW,
            ..HydroSpec::default()
        })];
        let group_bounds = ResolvedHydroUnitGroupBounds::new(&HydroUnitGroupBoundsCountsSpec {
            groups_per_plant: &[1],
            n_stages: 1,
            max_blocks: 1,
        });
        ResolvedGenericCoefficients::build_with_scenario(
            constraints,
            &ScenarioSources {
                layer,
                hydros: &hydros,
                group_bounds: &group_bounds,
                loads: LoadBuses {
                    buses_with_load: &BUS_1,
                    noise_members: &BUS_1,
                    bus_loads: &BUS_1_LOAD_1,
                    bus_ids: &BUS_1,
                },
            },
            &ResolvedParameters::default(),
            &[StageId(7)],
            &[1],
        )
        .unwrap()
    }

    /// The one row of constraint 0 at the one block, with the endpoints the layout takes.
    fn layout_entry(
        rgc: &ResolvedGenericCoefficients,
        entity_id: i32,
    ) -> GenericConstraintRowEntry {
        let endpoints = rgc.endpoints(0, 0, 0, None, None);
        entry(
            0,
            entity_id,
            0,
            false,
            endpoints.lower,
            endpoints.upper,
            None,
        )
    }

    /// derived: the upper bound reads the load of bus 1 (data atom 940), so a solve evaluates it
    /// and the layout holds it at `+inf`; the lower bound `35` is fixed, and the shape counts
    /// both sides.
    #[test]
    fn a_per_solve_side_is_flagged_and_has_no_fixed_bound() {
        let load = || ScalarExpr::param(EntityId(940));
        let layer = ScenarioLayer {
            data_atoms: vec![(
                EntityId(940),
                DataAtom::BusLoadValue {
                    bus_id: EntityId(1),
                    block_id: None,
                },
            )],
            constraints: vec![ConstraintScenario {
                constraint_id: EntityId(13),
                active_when: Some(ResolvedCondition::Compare {
                    lhs: load(),
                    op: CompareOp::Gt,
                    rhs: ScalarExpr::literal(0.0),
                }),
                endpoint_shift: None,
            }],
            ..ScenarioLayer::default()
        };
        let mut gated = constraint(13, "gated", vec![LinearTerm::literal(1.0, thermal(0))]);
        gated.bound_lower = Some(ScalarExpr::literal(35.0));
        gated.bound_upper = Some(load());
        let constraints = vec![gated];
        let rgc = scenario_coefficients(&constraints, &layer);

        let echo = build_echo_from_parts(&[vec![layout_entry(&rgc, 13)]], &[7], &rgc, &constraints)
            .unwrap();

        assert_eq!(echo.rows.len(), 1);
        let r = &echo.rows[0];
        assert_eq!(r.bound_lower, Some(35.0));
        assert_eq!(r.bound_upper, None);
        assert!(!r.lower_per_solve);
        assert!(r.upper_per_solve);
        assert!(r.has_active_when);
        assert_eq!(r.derived_shape, "band");
        assert_eq!(echo.terms.len(), 1);
        assert!(echo.data_reads.is_empty());
    }

    /// derived: plant 14's one unit group of [`PLANT_14_MW`] is its capacity at the one cell, a
    /// setup value, so the upper bound it sets stays fixed.
    #[test]
    fn a_capacity_read_is_a_data_read_with_its_setup_value() {
        let capacity = EntityId(900);
        let layer = ScenarioLayer {
            availability_atoms: vec![(
                capacity,
                AvailabilityAtom {
                    hydro_id: EntityId(14),
                    block_id: None,
                },
            )],
            ..ScenarioLayer::default()
        };
        let mut c = constraint(
            21,
            "under_capacity",
            vec![
                LinearTerm::literal(1.0, thermal(0)),
                LinearTerm::literal(1.0, thermal(1)),
            ],
        );
        c.bound_upper = Some(ScalarExpr::param(capacity));
        let constraints = vec![c];
        let rgc = scenario_coefficients(&constraints, &layer);

        let echo = build_echo_from_parts(&[vec![layout_entry(&rgc, 21)]], &[7], &rgc, &constraints)
            .unwrap();

        assert_eq!(
            echo.terms.iter().map(|t| t.term_index).collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(echo.data_reads.len(), 1);
        let read = &echo.data_reads[0];
        assert_eq!(read.key, echo.rows[0].key);
        assert_eq!(read.data_kind, "hydro_availability");
        assert_eq!(read.data_entity_id, 14);
        assert_eq!(read.data_block_id, None);
        let setup = rgc.setup_value(capacity, 0, 0);
        assert_eq!(setup, Some(PLANT_14_MW));
        assert_eq!(Some(read.value.to_bits()), setup.map(f64::to_bits));
        assert_eq!(echo.rows[0].bound_upper, Some(PLANT_14_MW));
    }

    #[test]
    fn a_term_less_constraint_reading_a_capacity_has_a_row_and_a_read_but_no_term() {
        let layer = ScenarioLayer {
            availability_atoms: vec![(
                EntityId(900),
                AvailabilityAtom {
                    hydro_id: EntityId(14),
                    block_id: Some(0),
                },
            )],
            ..ScenarioLayer::default()
        };
        let mut c = constraint(22, "capacity_floor", vec![]);
        c.bound_lower = Some(ScalarExpr::literal(50.0) - ScalarExpr::param(EntityId(900)));
        let constraints = vec![c];
        let rgc = scenario_coefficients(&constraints, &layer);

        let echo = build_echo_from_parts(&[vec![layout_entry(&rgc, 22)]], &[7], &rgc, &constraints)
            .unwrap();

        assert_eq!(echo.rows.len(), 1);
        assert!(echo.terms.is_empty());
        assert_eq!(echo.data_reads.len(), 1);
        assert_eq!(echo.data_reads[0].data_block_id, Some(0));
        assert_eq!(echo.data_reads[0].value, PLANT_14_MW);
    }

    /// The constraints the scenario layer does not reach read no data and set no per-solve or
    /// condition flag.
    #[test]
    fn a_constraint_without_scenario_data_reads_no_data_and_sets_no_flag() {
        let constraints = vec![
            constraint(
                54,
                "band",
                vec![
                    LinearTerm::literal(1.0, thermal(3)),
                    LinearTerm::literal(-2.0, thermal(4)),
                ],
            ),
            constraint(7, "const_only", vec![]),
        ];
        let entries = vec![vec![
            entry(0, 54, 0, false, Some(35.0), Some(100.0), PER_UNIT_5000),
            entry(0, 54, 1, false, Some(35.0), Some(100.0), PER_UNIT_5000),
            entry(1, 7, 0, true, Some(5.0), None, None),
        ]];

        let echo = build(&entries, &[2], &ResolvedParameters::default(), &constraints);

        let key = |block_id, constraint_id| GenericConstraintEchoKey {
            stage_id: 2,
            block_id,
            constraint_id,
        };
        let band = |block_id| GenericConstraintRowEcho {
            key: key(Some(block_id), 54),
            constraint_name: "band".to_string(),
            bound_lower: Some(35.0),
            bound_upper: Some(100.0),
            derived_shape: "band".to_string(),
            slack: PER_UNIT_5000,
            lower_per_solve: false,
            upper_per_solve: false,
            has_active_when: false,
        };
        let term = |block_id, term_index, thermal_id, coefficient| GenericConstraintTermEcho {
            key: key(Some(block_id), 54),
            term_index,
            variable_kind: "thermal_generation".to_string(),
            variable: format!("thermal_generation(id={thermal_id}, block=all)"),
            variable_entity_id: thermal_id,
            variable_block_id: None,
            variable_bus_id: None,
            coefficient,
        };
        let expected = GenericConstraintEcho {
            rows: vec![
                GenericConstraintRowEcho {
                    key: key(None, 7),
                    constraint_name: "const_only".to_string(),
                    bound_lower: Some(5.0),
                    bound_upper: None,
                    derived_shape: "floor".to_string(),
                    slack: None,
                    ..band(0)
                },
                band(0),
                band(1),
            ],
            terms: vec![
                term(0, 0, 3, 1.0),
                term(0, 1, 4, -2.0),
                term(1, 0, 3, 1.0),
                term(1, 1, 4, -2.0),
            ],
            data_reads: vec![],
        };
        assert_eq!(echo, expected);
    }

    /// An upper-only stage-level entry (the d13 shape) renders a `cap` row with
    /// `block_id = None`, one resolved term, and the entry's slack config.
    #[test]
    fn cap_shape_stage_level_thermal_row() {
        let constraints = vec![constraint(
            13,
            "d13",
            vec![LinearTerm::literal(1.0, thermal(0))],
        )];
        let entries = vec![vec![entry(0, 13, 0, true, None, Some(10.0), PER_UNIT_5000)]];

        let echo = build(&entries, &[7], &ResolvedParameters::default(), &constraints);

        assert_eq!(echo.rows.len(), 1);
        let r = &echo.rows[0];
        assert_eq!(
            r.key,
            GenericConstraintEchoKey {
                stage_id: 7,
                block_id: None,
                constraint_id: 13,
            }
        );
        assert_eq!(r.constraint_name, "d13");
        assert_eq!(r.derived_shape, "cap");
        assert_eq!(r.bound_lower, None);
        assert_eq!(r.bound_upper, Some(10.0));
        assert_eq!(r.slack, PER_UNIT_5000);
        assert_eq!(
            echo.terms,
            [GenericConstraintTermEcho {
                key: r.key,
                term_index: 0,
                variable_kind: "thermal_generation".to_string(),
                variable: "thermal_generation(id=0, block=all)".to_string(),
                variable_entity_id: 0,
                variable_block_id: None,
                variable_bus_id: None,
                coefficient: 1.0,
            }]
        );
    }

    #[test]
    fn stage_volume_row_echoes_the_user_coefficient_not_tau() {
        let constraints = vec![constraint(
            21,
            "vol",
            vec![
                LinearTerm::literal(
                    2.0,
                    VariableRef::HydroOutflowVolume {
                        hydro_id: EntityId(0),
                    },
                ),
                LinearTerm::literal(
                    -1.0,
                    VariableRef::PumpingVolume {
                        station_id: EntityId(1),
                    },
                ),
            ],
        )];
        let entries = vec![vec![entry(0, 21, 0, true, None, Some(9.0), None)]];

        let echo = build(&entries, &[0], &ResolvedParameters::default(), &constraints);

        let terms = &echo.terms;
        assert_eq!(terms.len(), 2);
        assert_eq!(terms[0].term_index, 0);
        assert_eq!(terms[0].key.block_id, None);
        assert_eq!(terms[0].variable_kind, "hydro_outflow_volume");
        assert_eq!(terms[0].variable, "hydro_outflow_volume(id=0)");
        assert_eq!(terms[0].coefficient, 2.0);
        assert_eq!(terms[1].term_index, 1);
        assert_eq!(terms[1].key.block_id, None);
        assert_eq!(terms[1].variable_kind, "pumping_volume");
        assert_eq!(terms[1].variable, "pumping_volume(id=1)");
        assert_eq!(terms[1].coefficient, -1.0);
    }

    /// The echo shows the POST-NORMALIZATION flat form, not the authored
    /// `LHS op RHS` string: `thermal_generation(0) <= 73` echoes one term and
    /// the resolved `bound_upper` — there is no authored-expression field in
    /// [`GenericConstraintRowEcho`] to diverge from.
    #[test]
    fn constant_rhs_echoes_resolved_flat_form_not_authored_string() {
        let constraints = vec![constraint(
            1,
            "cap73",
            vec![LinearTerm::literal(1.0, thermal(0))],
        )];
        let entries = vec![vec![entry(0, 1, 0, true, None, Some(73.0), None)]];

        let echo = build(&entries, &[0], &ResolvedParameters::default(), &constraints);

        assert_eq!(echo.rows.len(), 1);
        let r = &echo.rows[0];
        assert_eq!(r.bound_upper, Some(73.0));
        assert_eq!(r.bound_lower, None);
        assert_eq!(r.derived_shape, "cap");
        assert_eq!(echo.terms.len(), 1);
        assert_eq!(echo.terms[0].variable_kind, "thermal_generation");
    }

    /// A folded endpoint (a parquet base composed with an inline affine
    /// remainder) echoes the already-composed `f64` verbatim — the echo reads
    /// the resolved bound, with no separate base/remainder breakdown.
    #[test]
    fn folded_endpoint_echoes_composed_value() {
        let constraints = vec![constraint(
            2,
            "folded",
            vec![LinearTerm::literal(1.0, thermal(0))],
        )];
        let entries = vec![vec![entry(0, 2, 0, true, None, Some(95.0), None)]];

        let echo = build(&entries, &[0], &ResolvedParameters::default(), &constraints);

        assert_eq!(echo.rows.len(), 1);
        assert_eq!(echo.rows[0].bound_upper, Some(95.0));
        assert_eq!(echo.rows[0].derived_shape, "cap");
    }

    /// A `hydro_useful_volume_final` constraint's `V_lo`-folded lower bound
    /// (already composed by the layout fold before the row entry is built)
    /// reaches `GenericConstraintRowEcho.bound_lower` verbatim, not only the
    /// internal `generic_constraint_rows` layout row it is read from.
    #[test]
    fn useful_volume_folded_lower_bound_reaches_the_echo_row() {
        let hydro_ref = VariableRef::HydroUsefulVolumeFinal {
            hydro_id: EntityId(9),
            block_id: None,
        };
        let constraints = vec![constraint(
            9,
            "useful_volume_floor",
            vec![LinearTerm::literal(1.0, hydro_ref)],
        )];
        // 20.0 (raw) + 1.0 * V_lo(9) = 32.5, already folded by the time it reaches
        // this row entry.
        let entries = vec![vec![entry(0, 9, 0, true, Some(32.5), None, None)]];

        let echo = build(&entries, &[0], &ResolvedParameters::default(), &constraints);

        assert_eq!(echo.rows.len(), 1);
        assert_eq!(echo.rows[0].bound_lower, Some(32.5));
        assert_eq!(echo.rows[0].derived_shape, "floor");
        assert_eq!(echo.terms[0].variable_kind, "hydro_useful_volume_final");
    }

    /// A two-endpoint per-block entry (the d54 shape) renders a `band` row with
    /// `block_id = Some(block_idx)` and both bounds carried through.
    #[test]
    fn band_shape_per_block_row() {
        let constraints = vec![constraint(
            54,
            "d54",
            vec![LinearTerm::literal(1.0, thermal(3))],
        )];
        let entries = vec![vec![entry(0, 54, 1, false, Some(35.0), Some(100.0), None)]];

        let echo = build(&entries, &[2], &ResolvedParameters::default(), &constraints);

        assert_eq!(echo.rows.len(), 1);
        let r = &echo.rows[0];
        assert_eq!(r.derived_shape, "band");
        assert_eq!(r.key.block_id, Some(1));
        assert_eq!(r.bound_lower, Some(35.0));
        assert_eq!(r.bound_upper, Some(100.0));
        assert_eq!(r.slack, None);
    }

    /// A `param * scale` coefficient resolves to `resolved.get(id, stage, block) *
    /// scale`, matching `fill_generic_constraint_entries`, at each stage.
    #[test]
    fn parameter_coefficient_resolves_like_lp() {
        let scale = 2.5;
        let constraints = vec![constraint(
            1,
            "p",
            vec![LinearTerm {
                coefficient: ScalarExpr::param(EntityId(42)) * ScalarExpr::literal(scale),
                variable: thermal(0),
            }],
        )];
        let entries = vec![
            vec![entry(0, 1, 0, true, Some(0.0), None, None)],
            vec![entry(0, 1, 0, true, Some(0.0), None, None)],
        ];
        // Two stages, one block each (length-1 inner), so any block broadcasts.
        let resolved = ResolvedParameters {
            per_param: vec![vec![vec![2.0], vec![3.0]]],
            id_to_slot: vec![(42, 0)],
            ..Default::default()
        };

        let echo = build(&entries, &[0, 1], &resolved, &constraints);

        let terms = &echo.terms;
        assert_eq!(terms.len(), 2);
        assert_eq!(terms[0].key.stage_id, 0);
        assert_eq!(
            terms[0].coefficient,
            resolved.get(EntityId(42), 0, 0) * scale
        );
        assert_eq!(terms[1].key.stage_id, 1);
        assert_eq!(
            terms[1].coefficient,
            resolved.get(EntityId(42), 1, 0) * scale
        );
    }

    /// A block-varying (`PerStageBlock`) coefficient echoes its own block's value:
    /// the block-0 and block-1 terms carry the distinct per-block coefficients, not
    /// a single stage-level one.
    #[test]
    fn parameter_coefficient_reads_the_rows_own_block() {
        let constraints = vec![constraint(
            1,
            "per_block",
            vec![LinearTerm {
                coefficient: ScalarExpr::param(EntityId(42)),
                variable: thermal(0),
            }],
        )];
        // One stage, two per-block rows (is_stage_level = false) at blocks 0 and 1.
        let entries = vec![vec![
            entry(0, 1, 0, false, Some(0.0), None, None),
            entry(0, 1, 1, false, Some(0.0), None, None),
        ]];
        // Slot 0, stage 0 carries two blocks: [10.0, 20.0].
        let resolved = ResolvedParameters {
            per_param: vec![vec![vec![10.0, 20.0]]],
            id_to_slot: vec![(42, 0)],
            ..Default::default()
        };

        let echo = build(&entries, &[0], &resolved, &constraints);

        assert_eq!(echo.terms.len(), 2);
        let coefficient = |block| {
            echo.terms
                .iter()
                .find(|t| t.key.block_id == Some(block))
                .unwrap()
                .coefficient
        };
        assert_eq!(coefficient(0), 10.0);
        assert_eq!(coefficient(1), 20.0);
    }

    /// A parameter coefficient that resolves to `0.0` at one stage still echoes its term.
    #[test]
    fn term_resolving_to_zero_emits_its_row() {
        let constraints = vec![constraint(
            1,
            "zero_at_stage_1",
            vec![
                LinearTerm {
                    coefficient: ScalarExpr::param(EntityId(42)),
                    variable: thermal(0),
                },
                LinearTerm {
                    coefficient: ScalarExpr::literal(1.0),
                    variable: thermal(1),
                },
            ],
        )];
        let entries = vec![
            vec![entry(0, 1, 0, true, Some(0.0), None, None)],
            vec![entry(0, 1, 0, true, Some(0.0), None, None)],
        ];
        let resolved = ResolvedParameters {
            per_param: vec![vec![vec![1.0], vec![0.0]]],
            id_to_slot: vec![(42, 0)],
            ..Default::default()
        };

        let echo = build(&entries, &[0, 1], &resolved, &constraints);

        assert_eq!(echo.terms.len(), 4);
        let param_term = |stage_id: i32| {
            echo.terms
                .iter()
                .find(|t| t.key.stage_id == stage_id && t.term_index == 0)
                .unwrap()
        };
        assert_eq!(param_term(1).coefficient, 0.0);
        assert_eq!(param_term(0).coefficient, 1.0);
    }

    /// Two variable names that address one LP column echo as two separate terms.
    #[test]
    fn aliased_references_stay_separate_rows() {
        let constraints = vec![constraint(
            3,
            "storage_alias",
            vec![
                LinearTerm::literal(
                    1.0,
                    VariableRef::HydroStorage {
                        hydro_id: EntityId(3),
                    },
                ),
                LinearTerm::literal(
                    -1.0,
                    VariableRef::HydroStorageFinal {
                        hydro_id: EntityId(3),
                        block_id: None,
                    },
                ),
            ],
        )];
        let entries = vec![vec![entry(0, 3, 0, true, Some(0.0), None, None)]];

        let echo = build(&entries, &[0], &ResolvedParameters::default(), &constraints);

        let terms = &echo.terms;
        assert_eq!(terms.len(), 2);
        assert_eq!(terms[0].term_index, 0);
        assert_eq!(terms[0].variable_kind, "hydro_storage");
        assert_eq!(terms[0].coefficient, 1.0);
        assert_eq!(terms[1].term_index, 1);
        assert_eq!(terms[1].variable_kind, "hydro_storage_final");
        assert_eq!(terms[1].coefficient, -1.0);
    }

    /// Two `constraints` slices differing only in element order yield
    /// element-for-element identical row sets (declaration-order invariance).
    #[test]
    fn declaration_order_invariance_two_orderings() {
        let c1 = constraint(1, "one", vec![LinearTerm::literal(1.0, thermal(0))]);
        let c2 = constraint(
            2,
            "two",
            vec![LinearTerm::literal(
                2.0,
                VariableRef::HydroStorage {
                    hydro_id: EntityId(5),
                },
            )],
        );
        let resolved = ResolvedParameters::default();

        let constraints_a = vec![c1.clone(), c2.clone()];
        let entries_a = vec![vec![
            entry(0, 1, 0, true, None, Some(10.0), None),
            entry(1, 2, 0, true, Some(5.0), None, None),
        ]];

        // Reverse the constraint order AND the entry order, with each entry's
        // `constraint_idx` re-pointed so it still names its own logical constraint.
        let constraints_b = vec![c2, c1];
        let entries_b = vec![vec![
            entry(0, 2, 0, true, Some(5.0), None, None),
            entry(1, 1, 0, true, None, Some(10.0), None),
        ]];

        let echo_a = build(&entries_a, &[0], &resolved, &constraints_a);
        let echo_b = build(&entries_b, &[0], &resolved, &constraints_b);

        assert_eq!(
            format!("{echo_a:?}"),
            format!("{echo_b:?}"),
            "reordering the constraints must not change the echo"
        );
    }

    /// A constant-only (empty-`terms`) constraint yields one row per `(stage, block)` and no
    /// term.
    #[test]
    fn empty_terms_constraint_emits_one_row_per_block_and_no_term() {
        let constraints = vec![constraint(7, "const_only", vec![])];
        let entries = vec![vec![
            entry(0, 7, 0, false, Some(5.0), None, None),
            entry(0, 7, 1, false, Some(5.0), None, None),
        ]];

        let echo = build(&entries, &[0], &ResolvedParameters::default(), &constraints);

        assert_eq!(
            echo.rows
                .iter()
                .map(|r| (r.key.block_id, r.derived_shape.as_str()))
                .collect::<Vec<_>>(),
            [(Some(0), "floor"), (Some(1), "floor")]
        );
        assert!(echo.terms.is_empty());
        assert!(echo.data_reads.is_empty());
    }

    /// The four reachable null-patterns map to their shape labels.
    #[test]
    fn derived_shape_covers_each_null_pattern() {
        assert_eq!(derived_shape(Some(1.0), None), "floor");
        assert_eq!(derived_shape(None, Some(1.0)), "cap");
        assert_eq!(derived_shape(Some(35.0), Some(100.0)), "band");
        assert_eq!(derived_shape(Some(50.0), Some(50.0)), "equality");
    }

    /// The layout holds a per-solve side at the infinity of its side, which the shape counts as a
    /// present side and never as equal to the other.
    #[test]
    fn a_per_solve_side_counts_in_the_shape_as_the_infinity_of_its_side() {
        assert_eq!(derived_shape(Some(f64::NEG_INFINITY), None), "floor");
        assert_eq!(derived_shape(None, Some(f64::INFINITY)), "cap");
        assert_eq!(derived_shape(Some(35.0), Some(f64::INFINITY)), "band");
        assert_eq!(derived_shape(Some(f64::NEG_INFINITY), Some(100.0)), "band");
        assert_eq!(
            derived_shape(Some(f64::NEG_INFINITY), Some(f64::INFINITY)),
            "band"
        );
    }

    /// A term names its entity, and the block and bus its selectors name: `None` where the kind
    /// takes the selector and it names none, `None` too where the kind takes none.
    #[test]
    fn a_term_names_the_entity_block_and_bus_of_its_variable() {
        let constraints = vec![constraint(
            5,
            "selectors",
            vec![
                LinearTerm::literal(
                    1.0,
                    VariableRef::HydroGeneration {
                        hydro_id: EntityId(66),
                        block_id: Some(1),
                        bus_id: Some(EntityId(4)),
                    },
                ),
                LinearTerm::literal(
                    1.0,
                    VariableRef::HydroTurbined {
                        hydro_id: EntityId(66),
                        block_id: None,
                        bus_id: None,
                    },
                ),
                LinearTerm::literal(
                    1.0,
                    VariableRef::BusDeficit {
                        bus_id: EntityId(4),
                        block_id: Some(0),
                    },
                ),
                LinearTerm::literal(
                    1.0,
                    VariableRef::HydroStorage {
                        hydro_id: EntityId(66),
                    },
                ),
            ],
        )];
        let entries = vec![vec![entry(0, 5, 0, true, Some(0.0), None, None)]];

        let echo = build(&entries, &[0], &ResolvedParameters::default(), &constraints);

        assert_eq!(
            echo.terms
                .iter()
                .map(|t| (t.variable_entity_id, t.variable_block_id, t.variable_bus_id))
                .collect::<Vec<_>>(),
            [
                (66, Some(1), Some(4)),
                (66, None, None),
                (4, Some(0), None),
                (66, None, None),
            ]
        );
    }

    /// Rendered labels match the canonical `kind(args)` form, including `block=all`
    /// for a `None` block and a bus selector on a split plant.
    #[test]
    fn render_variable_labels_are_canonical() {
        let (kind, r) = render_variable(&VariableRef::ThermalGeneration {
            thermal_id: EntityId(0),
            block_id: None,
        });
        assert_eq!(kind, "thermal_generation");
        assert_eq!(r, "thermal_generation(id=0, block=all)");

        let (_, r) = render_variable(&VariableRef::HydroStorage {
            hydro_id: EntityId(66),
        });
        assert_eq!(r, "hydro_storage(id=66)");

        let (_, r) = render_variable(&VariableRef::HydroGeneration {
            hydro_id: EntityId(66),
            block_id: Some(2),
            bus_id: Some(EntityId(1)),
        });
        assert_eq!(r, "hydro_generation(id=66, bus=1, block=2)");

        let (kind, r) = render_variable(&VariableRef::HydroUsefulVolumeInitial {
            hydro_id: EntityId(66),
            block_id: None,
        });
        assert_eq!(kind, "hydro_useful_volume_initial");
        assert_eq!(r, "hydro_useful_volume_initial(id=66, block=all)");

        let (kind, r) = render_variable(&VariableRef::HydroUsefulVolumeFinal {
            hydro_id: EntityId(66),
            block_id: Some(2),
        });
        assert_eq!(kind, "hydro_useful_volume_final");
        assert_eq!(r, "hydro_useful_volume_final(id=66, block=2)");

        let (kind, r) = render_variable(&VariableRef::HydroOutflowVolume {
            hydro_id: EntityId(66),
        });
        assert_eq!(kind, "hydro_outflow_volume");
        assert_eq!(r, "hydro_outflow_volume(id=66)");

        let (kind, r) = render_variable(&VariableRef::HydroDiversionVolume {
            hydro_id: EntityId(66),
        });
        assert_eq!(kind, "hydro_diversion_volume");
        assert_eq!(r, "hydro_diversion_volume(id=66)");

        let (kind, r) = render_variable(&VariableRef::PumpingVolume {
            station_id: EntityId(3),
        });
        assert_eq!(kind, "pumping_volume");
        assert_eq!(r, "pumping_volume(id=3)");
    }
}
