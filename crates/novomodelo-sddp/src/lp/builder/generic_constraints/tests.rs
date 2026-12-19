#![expect(
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::identity_op,
    clippy::erasing_op,
    reason = "test docs name LP symbols that are not code identifiers, the equivalence check takes each varied input explicitly, and offsets spell the full base-plus-stride formula even when a term is zero"
)]

use std::collections::HashMap;
use std::ops::Range;

use super::super::entries::fill_generic_constraints_for_test;
use super::super::layout::variable_ref_is_block_independent;
use super::{HydroInflowTerms, contract_family_slot, resolve_hydro_inflow, resolve_variable_ref};
use crate::InflowNonNegativityMethod;
use crate::hydro_models::{
    EvaporationModel, EvaporationModelSet, FphaPlane, ProductionModelSet, ResolvedProductionModel,
};
use crate::lead_time::resolve_spread;
use crate::lp::builder::{StageLayout, StageTemplates, TemplateBuildCtx, template_digest};
use crate::lp::indexer::{
    AnticipatedPlants, BlockIdx, Boundary, EntityPositions, FphaLocal, HydroCell, HydroCellIndex,
    HydroSys,
};
use crate::test_support::builders::{
    self, BusSpec, ContractSpec, HydroSpec, LineSpec, PumpingSpec, StageSpec, ThermalSpec,
};
use crate::test_support::ctx_fixture::CtxFixture;
use crate::test_support::{
    geometry_hydro, geometry_hydro_with_groups, make_unit_group, minimal_hydros,
};
use crate::time_value::{PostStudyResolved, TimeValue};
use novomodelo_core::entities::{HydroGenerationModel, HydroPenalties};
use novomodelo_core::{
    AnticipatedConfig, Block, BlockMode, BoundsCountsSpec, BoundsDefaults, Bus, CascadeTopology,
    ConstraintExpression, ContractBlockBounds, ContractType, DeficitSegment, EnergyContract,
    EntityId, GenericConstraint, Hydro, HydroBlockBounds, HydroStageBounds, Line, LineBlockBounds,
    LinearTerm, NonControllableSource, PumpingBlockBounds, PumpingStation, ResolvedBounds,
    ResolvedGenericConstraintBounds, Stage, StageStateConfig, Thermal, ThermalBlockBounds,
    VariableRef,
};

// ── Test helpers ──────────────────────────────────────────────────────────

/// A single-stage `Stage` fixture: `n_blks` parallel-mode blocks. Every
/// resolver test in this file uses this [`BlockMode::Parallel`] shape except
/// the chronological storage-boundary tests, which flip `ResolverFixture`'s
/// `stage.block_mode` after construction (see `chronological_default_fixture`)
/// to give the interior-boundary family a genuinely non-empty column range.
fn fixture_stage(n_blks: usize) -> Stage {
    builders::make_stage(
        0,
        StageSpec {
            season_id: Some(0),
            blocks: (0..n_blks)
                .map(|index| Block {
                    index,
                    name: format!("BLK{index}"),
                    duration_hours: 744.0,
                })
                .collect(),
            state_config: StageStateConfig {
                storage: false,
                inflow_lags: false,
            },
            ..StageSpec::default()
        },
    )
}

/// Owns every borrow target for a resolver test's `TemplateBuildCtx`/
/// `StageLayout`, through a [`CtxFixture`] plus the `stage` value
/// `StageLayout::new` also needs. `max_par_order` is fixed at `0`: no
/// resolver test in this file needs a nonzero PAR lag order.
struct ResolverFixture {
    base: CtxFixture,
    stage: Stage,
}

impl ResolverFixture {
    /// `hydros`/`thermals`/`lines`/`buses`/`pumping_stations`/`contracts` must
    /// already be in id-ascending (canonical) order — `ctx()` derives every
    /// position map by enumeration, mirroring `System`'s own canonical sort.
    /// `anticipated_lead_stages` is anticipated-local (length must equal the
    /// number of `thermals` carrying an `anticipated_config`). The resolved
    /// plant limits mirror the entity limits `make_hydro` declares.
    fn new(
        hydros: Vec<Hydro>,
        thermals: Vec<Thermal>,
        lines: Vec<Line>,
        buses: Vec<Bus>,
        n_blks: usize,
        production_models: ProductionModelSet,
        evaporation_models: EvaporationModelSet,
        anticipated_lead_stages: Vec<usize>,
        pumping_stations: Vec<PumpingStation>,
        contracts: Vec<EnergyContract>,
    ) -> Self {
        let hydro_cell_index = HydroCellIndex::build(&hydros);
        let cascade = CascadeTopology::build(&hydros);
        let anticipated_plants = AnticipatedPlants::build(&thermals);
        let n_anticipated = anticipated_lead_stages.len();
        debug_assert_eq!(anticipated_plants.len(), n_anticipated);
        let n_stages = anticipated_lead_stages.iter().copied().max().unwrap_or(0) + 2;
        let stage = fixture_stage(n_blks);
        // Delivery axis wide enough to cover stage 0 + the widest declared
        // lead — otherwise a genuinely-reachable delivery stage indexes past
        // CtxFixture::default's 1-long bounds/time_value axis.
        let bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: hydros.len(),
                n_thermals: 0,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages,
            },
            &BoundsDefaults {
                hydro: HydroStageBounds {
                    min_storage_hm3: 0.0,
                    max_storage_hm3: 0.0,
                    filling_min_rate_m3s: 0.0,
                    water_withdrawal_m3s: 0.0,
                },
                hydro_block: HydroBlockBounds {
                    max_turbined_m3s: 1.0,
                    max_generation_mw: 1.0,
                    ..HydroBlockBounds::default()
                },
                thermal_block: ThermalBlockBounds {
                    min_generation_mw: 0.0,
                    max_generation_mw: 0.0,
                    cost_per_mwh: 0.0,
                },
                line_block: LineBlockBounds {
                    direct_mw: 0.0,
                    reverse_mw: 0.0,
                },
                pumping_block: PumpingBlockBounds {
                    min_flow_m3s: 0.0,
                    max_flow_m3s: 0.0,
                },
                contract_block: ContractBlockBounds {
                    min_mw: 0.0,
                    max_mw: 0.0,
                    price_per_mwh: 0.0,
                },
            },
        );
        let time_value = TimeValue::from_parts(
            Vec::new(),
            vec![1.0; n_stages],
            vec![744.0; n_stages],
            (0..i32::try_from(n_stages).unwrap_or(0)).collect(),
            PostStudyResolved::default(),
        );
        Self {
            base: CtxFixture {
                hydros,
                thermals,
                lines,
                buses,
                cascade,
                hydro_cell_index,
                bounds,
                production_models,
                evaporation_models,
                pumping_stations,
                contracts,
                anticipated_lead_stages,
                anticipated_plants,
                time_value,
                ..CtxFixture::default()
            },
            stage,
        }
    }
}

/// A `Thermal` carrying only the `id`/`anticipated_config` the resolver and
/// `StageLayout::new` read; every other field is an inert value.
fn make_thermal(id: i32, anticipated_config: Option<AnticipatedConfig>) -> Thermal {
    builders::make_thermal(
        EntityId(id),
        ThermalSpec {
            anticipated_config,
            ..ThermalSpec::default()
        },
    )
}

/// A `Line` carrying only the `id`; every other field is an inert value.
fn make_line(id: i32) -> Line {
    builders::make_line(EntityId(id), LineSpec::default())
}

/// A `Bus` carrying the `id` and `max_deficit_segments` deficit segments —
/// `StageLayout::new` derives `max_deficit_segments` as
/// `ctx.buses.iter().map(|b| b.deficit_segments.len()).max()`, so every bus
/// must carry the caller's count for that derivation to reproduce it.
fn make_bus(id: i32, max_deficit_segments: usize) -> Bus {
    builders::make_bus(
        EntityId(id),
        BusSpec {
            deficit_segments: vec![
                DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 0.0,
                };
                max_deficit_segments
            ],
            ..BusSpec::default()
        },
    )
}

/// A single-stage [`ProductionModelSet`] where every one of `n_hydros` hydros
/// is `ConstantProductivity { productivity }`.
fn constant_productivity_models(n_hydros: usize, productivity: f64) -> ProductionModelSet {
    ProductionModelSet::new(
        vec![vec![ResolvedProductionModel::ConstantProductivity { productivity }]; n_hydros],
        &minimal_hydros(n_hydros),
        1,
    )
}

/// N=4 hydros (2 FPHA at positions 0, 2), L=0, T=2 thermals, Ln=1 line, B=2
/// buses (S=2 max deficit segments each), K=3 blocks, parallel mode — the
/// shape most resolver tests in this file share.
///
/// Column layout (identical to a real `StageLayout::new` build of these
/// dims, since that is exactly how this fixture is built):
///   storage:   [0, 4)         = 0..4
///   storage_in:[4, 8)         = 4..8
///   theta = 2*N = 8
///   decision_start = 9
///   turbine:    [9, 9+4*3) = 9..21   (4 hydros * 3 blocks)
///   spillage:   [21, 21+4*3) = 21..33
///   diversion:  [33, 33+4*3) = 33..45  (4 hydros * 3 blocks)
///   thermal:    [45, 45+2*3) = 45..51  (2 thermals * 3 blocks)
///   line_fwd:   [51, 51+1*3) = 51..54  (1 line * 3 blocks)
///   line_rev:   [54, 54+1*3) = 54..57
///   deficit:    [57, 57+2*2*3) = 57..69 (2 buses * 2 segs * 3 blocks)
///   excess:     [69, 69+2*3) = 69..75  (2 buses * 3 blocks)
///   generation: [75, 75+2*3) = 75..81  (2 FPHA hydros * 3 blocks)
///   evap: none
///   withdrawal_slack_neg: [81, 85)  withdrawal_slack_pos: [85, 89) (4 hydros)
///
/// Later families (slacks, pumping, contracts) are read through the layout
/// accessors, not hand-derived.
fn default_fixture() -> ResolverFixture {
    let hydros = vec![
        make_hydro(10, None),
        make_hydro(20, None),
        make_hydro(30, None),
        make_hydro(40, None),
    ];
    let thermals = vec![make_thermal(5, None), make_thermal(6, None)];
    let lines = vec![make_line(50)];
    let buses = vec![make_bus(100, 2), make_bus(200, 2)];
    let pumping_stations = vec![
        make_pumping_station(10, 2.5, EntityId(10), EntityId(20)),
        make_pumping_station(20, 0.75, EntityId(30), EntityId(40)),
    ];
    let contracts = vec![
        make_contract(10, ContractType::Import),
        make_contract(30, ContractType::Import),
        make_contract(20, ContractType::Export),
    ];
    ResolverFixture::new(
        hydros,
        thermals,
        lines,
        buses,
        3,
        make_production_models(),
        EvaporationModelSet::new(vec![EvaporationModel::None; 4]),
        vec![],
        pumping_stations,
        contracts,
    )
}

/// N=2 hydros (hydro 10 evaporating, hydro 20 not), B=1 bus, `n_blks` blocks,
/// parallel mode.
fn evaporation_fixture(n_blks: usize) -> ResolverFixture {
    let hydros = vec![make_hydro(10, None), make_hydro(20, None)];
    let evaporation_models = EvaporationModelSet::new(vec![
        EvaporationModel::Linearized {
            coefficients: Vec::new(),
            reference_volumes_hm3: Vec::new(),
        },
        EvaporationModel::None,
    ]);
    ResolverFixture::new(
        hydros,
        vec![],
        vec![],
        vec![make_bus(100, 1)],
        n_blks,
        constant_productivity_models(2, 1.0),
        evaporation_models,
        vec![],
        vec![],
        vec![],
    )
}

/// N=0 hydros, T=2 thermals (thermal 5 regular, thermal 6 anticipated with
/// `lead_stages = 2`), B=1 bus, K=2 blocks.
fn anticipated_fixture() -> ResolverFixture {
    let thermals = vec![
        make_thermal(5, None),
        make_thermal(6, Some(AnticipatedConfig::LeadStages(2))),
    ];
    ResolverFixture::new(
        vec![],
        thermals,
        vec![],
        vec![make_bus(100, 1)],
        2,
        ProductionModelSet::new(vec![], &[], 1),
        EvaporationModelSet::new(vec![]),
        vec![2],
        vec![],
        vec![],
    )
}

/// Minimal `Hydro` carrying only the `id`/`downstream_id` that
/// [`CascadeTopology::build`] reads; every other field is an inert default.
fn make_hydro(id: i32, downstream_id: Option<i32>) -> Hydro {
    builders::make_hydro(
        EntityId(id),
        HydroSpec {
            downstream_id: downstream_id.map(EntityId),
            max_storage_hm3: 1.0,
            max_turbined_m3s: 1.0,
            max_generation_mw: 1.0,
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            ..HydroSpec::default()
        },
    )
}

fn make_production_models() -> ProductionModelSet {
    let fpha_plane = FphaPlane {
        intercept: 0.0,
        gamma_v: 0.1,
        gamma_q: 0.5,
        gamma_s: 0.0,
    };
    let fpha_model = || ResolvedProductionModel::Fpha {
        planes: vec![fpha_plane],
    };
    let models: Vec<Vec<ResolvedProductionModel>> = vec![
        vec![fpha_model(), fpha_model()],
        vec![
            ResolvedProductionModel::ConstantProductivity { productivity: 2.5 },
            ResolvedProductionModel::ConstantProductivity { productivity: 2.5 },
        ],
        vec![fpha_model(), fpha_model()],
        vec![
            ResolvedProductionModel::ConstantProductivity { productivity: 1.0 },
            ResolvedProductionModel::ConstantProductivity { productivity: 1.0 },
        ],
    ];
    ProductionModelSet::new(models, &minimal_hydros(4), 2)
}

/// Resolve `var_ref` at `block_idx` (stage 0) against `ctx`/`layout` — the same
/// pair `resolve_variable_ref` reads in production. A test that needs a cascade,
/// pumping/contract set, or production-model set different from the fixture's own
/// overrides the relevant `ctx` field with struct-update syntax before calling.
///
/// [`call_with_inflow`] also returns the realized-inflow `(hydro position,
/// multiplier)` pairs, which a `HydroInflow` reference writes apart from the column pairs.
fn call(
    var_ref: VariableRef,
    block_idx: usize,
    ctx: &TemplateBuildCtx<'_>,
    layout: &StageLayout<'_>,
) -> Vec<(usize, f64)> {
    call_with_inflow(var_ref, block_idx, ctx, layout).1
}

type Entries = Vec<(usize, f64)>;

fn call_with_inflow(
    var_ref: VariableRef,
    block_idx: usize,
    ctx: &TemplateBuildCtx<'_>,
    layout: &StageLayout<'_>,
) -> (Entries, Entries) {
    let mut inflow = Vec::new();
    let columns = resolve_variable_ref(&var_ref, block_idx, 0, 0, ctx, layout, &mut inflow);
    (inflow, columns)
}

/// An energy contract carrying only the `id`/`bus_id`/`contract_type` the
/// resolver and load-balance fill read; every other field is an inert value.
fn make_contract(id: i32, contract_type: ContractType) -> EnergyContract {
    builders::make_contract(
        EntityId(id),
        ContractSpec {
            contract_type,
            max_mw: 1.0,
            ..ContractSpec::default()
        },
    )
}

/// A pumping station carrying a `consumption_mw_per_m3s` rate and its
/// source/destination hydro references (naming fixture hydros); every other
/// field is an inert value the resolver does not read.
fn make_pumping_station(
    id: i32,
    consumption_mw_per_m3s: f64,
    source_hydro_id: EntityId,
    destination_hydro_id: EntityId,
) -> PumpingStation {
    builders::make_pumping_station(
        EntityId(id),
        PumpingSpec {
            source_hydro_id,
            destination_hydro_id,
            consumption_mw_per_m3s,
            max_flow_m3s: 1.0,
            ..PumpingSpec::default()
        },
    )
}

// ── ThermalGeneration tests ───────────────────────────────────────────────

/// `ThermalGeneration` column arithmetic across the `block_id`/position axes
/// the per-arm coverage requires: one `block_id = None`, one `block_id = Some`,
/// and one `position != 0`. All resolve through `resolve_thermal_generation`
/// with `layout.geometry.thermal.start = 45`, `n_blks = 3`.
#[test]
fn thermal_generation_column_arithmetic() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    // (case_name, thermal_id, block_id, block_idx, expected_col)
    let cases: [(&str, EntityId, Option<usize>, usize, usize); 3] = [
        ("none_block_1", EntityId(5), None, 1, 45 + 0 * 3 + 1),
        ("some_block_2", EntityId(5), Some(2), 2, 45 + 0 * 3 + 2),
        ("second_thermal", EntityId(6), None, 0, 45 + 1 * 3 + 0),
    ];

    for (case_name, thermal_id, block_id, block_idx, expected_col) in cases {
        let result = call(
            VariableRef::ThermalGeneration {
                thermal_id,
                block_id,
            },
            block_idx,
            &ctx,
            &layout,
        );
        assert_eq!(
            result,
            vec![(expected_col, 1.0)],
            "thermal_generation case `{case_name}`",
        );
    }
}

// ── HydroStorage tests ────────────────────────────────────────────────────

/// storage.start = 0, hydro_pos[EntityId(10)] = 0 → column 0, regardless of block_idx.
#[test]
fn hydro_storage_stage_level_ignores_block() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    for block_idx in [0, 1, 2] {
        let result = call(
            VariableRef::HydroStorage {
                hydro_id: EntityId(10),
            },
            block_idx,
            &ctx,
            &layout,
        );
        assert_eq!(result, vec![(0, 1.0)], "block_idx={block_idx}");
    }

    let result2 = call(
        VariableRef::HydroStorage {
            hydro_id: EntityId(30),
        },
        0,
        &ctx,
        &layout,
    );
    // storage.start = 0, pos = 2 → column 2
    assert_eq!(result2, vec![(2, 1.0)]);
}

// ── HydroOutflow tests ────────────────────────────────────────────────────

/// hydro_pos[EntityId(40)] = 3, block_idx=0, turbine.start = 9, spillage.start = 21,
/// n_blks = 3 → [(9 + 3*3, 1.0), (21 + 3*3, 1.0)] = [(18, 1.0), (30, 1.0)].
#[test]
fn hydro_outflow_expands_to_turbine_and_spillage() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroOutflow {
            hydro_id: EntityId(40),
            block_id: None,
        },
        0, // block_idx
        &ctx,
        &layout,
    );

    let turbine_col = 9 + 3 * 3 + 0; // 18
    let spillage_col = 21 + 3 * 3 + 0; // 30
    assert_eq!(result.len(), 2);
    assert_eq!(result[0], (turbine_col, 1.0));
    assert_eq!(result[1], (spillage_col, 1.0));
}

/// derived: tau = 744 h * 3600 s/h / 1e6 m³/hm³
#[test]
fn hydro_outflow_volume_resolves_tau_weighted_turbine_and_spillage_on_every_block() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let tau = 744.0 * (3_600.0 / 1_000_000.0);
    let t0 = layout.geometry.turbine.start + 3 * 3;
    let s0 = layout.geometry.spillage.start + 3 * 3;

    let result = call(
        VariableRef::HydroOutflowVolume {
            hydro_id: EntityId(40),
        },
        1, // block_idx, ignored
        &ctx,
        &layout,
    );

    assert_eq!(
        result,
        vec![
            (t0, tau),
            (s0, tau),
            (t0 + 1, tau),
            (s0 + 1, tau),
            (t0 + 2, tau),
            (s0 + 2, tau)
        ]
    );
}

#[test]
fn hydro_outflow_block_id_some_uses_explicit_block() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroOutflow {
            hydro_id: EntityId(10),
            block_id: Some(1),
        },
        0, // block_idx is irrelevant when block_id = Some
        &ctx,
        &layout,
    );

    // hydro pos=0, turbine.start=9, spillage.start=21, block=1, n_blks=3
    assert_eq!(result, vec![(9 + 0 * 3 + 1, 1.0), (21 + 0 * 3 + 1, 1.0)]);
}

// ── Stage-volume tests ────────────────────────────────────────────────────

/// Gives the stage's three blocks unequal hours and returns each block's `tau`.
///
/// derived: tau_k = h_k * 3600 s/h / 1e6 m³/hm³
fn set_unequal_block_hours(fx: &mut ResolverFixture) -> [f64; 3] {
    let hours = [100.0, 300.0, 344.0];
    for (block, h) in fx.stage.blocks.iter_mut().zip(hours) {
        block.duration_hours = h;
    }
    hours.map(|h| h * (3_600.0 / 1_000_000.0))
}

#[test]
fn hydro_outflow_volume_weights_each_block_by_its_own_hours() {
    let mut fx = default_fixture();
    let [tau0, tau1, tau2] = set_unequal_block_hours(&mut fx);
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let t0 = layout.geometry.turbine.start + 3 * 3;
    let s0 = layout.geometry.spillage.start + 3 * 3;

    let result = call(
        VariableRef::HydroOutflowVolume {
            hydro_id: EntityId(40),
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(
        result,
        vec![
            (t0, tau0),
            (s0, tau0),
            (t0 + 1, tau1),
            (s0 + 1, tau1),
            (t0 + 2, tau2),
            (s0 + 2, tau2)
        ]
    );
}

#[test]
fn hydro_diversion_volume_weights_each_block_by_its_own_hours() {
    let mut fx = default_fixture();
    let [tau0, tau1, tau2] = set_unequal_block_hours(&mut fx);
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let d0 = layout.geometry.diversion.start + 3;

    let result = call(
        VariableRef::HydroDiversionVolume {
            hydro_id: EntityId(20),
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(d0, tau0), (d0 + 1, tau1), (d0 + 2, tau2)]);
}

#[test]
fn pumping_volume_weights_each_block_by_its_own_hours() {
    let mut fx = default_fixture();
    let [tau0, tau1, tau2] = set_unequal_block_hours(&mut fx);
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let p0 = layout.geometry.pumping_flow.start;

    let result = call(
        VariableRef::PumpingVolume {
            station_id: EntityId(20),
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(p0 + 3, tau0), (p0 + 4, tau1), (p0 + 5, tau2)]);
}

/// derived: a chronological stage reserves `n_hydros * (n_blks - 1)` interior
/// storage-boundary columns ahead of the turbine family, so every flow column sits
/// that many columns above its parallel counterpart; weights and order are unchanged.
#[test]
fn stage_volume_resolution_ignores_the_block_argument_and_the_block_mode() {
    let mut parallel = default_fixture();
    set_unequal_block_hours(&mut parallel);
    let interior_boundary_columns = parallel.base.hydros.len() * (parallel.stage.blocks.len() - 1);
    let parallel_ctx = parallel.base.ctx();
    let parallel_layout = StageLayout::new(&parallel_ctx, &parallel.stage, 0);

    let mut chronological = chronological_default_fixture();
    set_unequal_block_hours(&mut chronological);
    let chronological_ctx = chronological.base.ctx();
    let chronological_layout = StageLayout::new(&chronological_ctx, &chronological.stage, 0);

    let variants = [
        VariableRef::HydroOutflowVolume {
            hydro_id: EntityId(40),
        },
        VariableRef::HydroDiversionVolume {
            hydro_id: EntityId(20),
        },
        VariableRef::PumpingVolume {
            station_id: EntityId(20),
        },
    ];
    for variant in variants {
        let at_block_0 = call(variant, 0, &parallel_ctx, &parallel_layout);
        let at_block_2 = call(variant, 2, &parallel_ctx, &parallel_layout);
        let chronological_at_0 = call(variant, 0, &chronological_ctx, &chronological_layout);
        let parallel_shifted: Vec<(usize, f64)> = at_block_0
            .iter()
            .map(|&(col, coeff)| (col + interior_boundary_columns, coeff))
            .collect();

        assert!(!at_block_0.is_empty(), "{variant:?}");
        assert_eq!(at_block_0, at_block_2, "{variant:?}");
        assert_eq!(chronological_at_0, parallel_shifted, "{variant:?}");
    }
}

#[test]
fn stage_volume_variants_are_block_independent() {
    assert!(variable_ref_is_block_independent(
        &VariableRef::HydroOutflowVolume {
            hydro_id: EntityId(40),
        }
    ));
    assert!(variable_ref_is_block_independent(
        &VariableRef::HydroDiversionVolume {
            hydro_id: EntityId(20),
        }
    ));
    assert!(variable_ref_is_block_independent(
        &VariableRef::PumpingVolume {
            station_id: EntityId(20),
        }
    ));
    assert!(!variable_ref_is_block_independent(
        &VariableRef::HydroOutflow {
            hydro_id: EntityId(40),
            block_id: None,
        }
    ));
}

#[test]
fn stage_volume_of_an_undeclared_entity_resolves_to_no_columns() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let outflow = call(
        VariableRef::HydroOutflowVolume {
            hydro_id: EntityId(99),
        },
        0,
        &ctx,
        &layout,
    );
    let pumping = call(
        VariableRef::PumpingVolume {
            station_id: EntityId(99),
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(outflow, vec![]);
    assert_eq!(pumping, vec![]);
}

// ── HydroGeneration tests ─────────────────────────────────────────────────

/// hydro_pos[EntityId(20)] = 1 → constant productivity 2.5; turbine.start = 9,
/// n_blks = 3, block_idx = 0 → [(9 + 1*3, 2.5)] = [(12, 2.5)].
#[test]
fn hydro_generation_constant_productivity_maps_to_turbine() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroGeneration {
            hydro_id: EntityId(20),
            block_id: None,
            bus_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(9 + 1 * 3 + 0, 2.5)]);
}

/// hydro_pos[EntityId(10)] = 0 → FPHA (local FPHA index 0); generation.start = 75,
/// n_blks = 3, block_idx = 0 → [(75, 1.0)].
#[test]
fn hydro_generation_fpha_maps_to_generation_column() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroGeneration {
            hydro_id: EntityId(10),
            block_id: None,
            bus_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(75 + 0 * 3 + 0, 1.0)]);
}

/// hydro_pos[EntityId(30)] = 2 → FPHA (local FPHA index 1); generation.start = 75,
/// n_blks = 3, block_idx = 2 → [(75 + 1*3 + 2, 1.0)] = [(80, 1.0)].
#[test]
fn hydro_generation_fpha_second_hydro_block_2() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroGeneration {
            hydro_id: EntityId(30),
            block_id: None,
            bus_id: None,
        },
        2,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(75 + 1 * 3 + 2, 1.0)]);
}

/// An FPHA plant whose resolved limit is 0 MW in every block of the stage is
/// dropped from the FPHA set, so a generic row carries no generation term for
/// it and the generation family holds the remaining FPHA plant alone. The
/// unmodified twin resolves the same reference to its generation column.
///
/// derived: one FPHA hydro is left, so the generation family is `75..78` and
/// hydro 30 is its first entry: `75 + 0 * 3 + 2` at block 2.
#[test]
fn hydro_generation_of_a_plant_without_capacity_has_no_term() {
    let mut twin = default_fixture();
    let twin_ctx = twin.base.ctx();
    let twin_layout = StageLayout::new(&twin_ctx, &twin.stage, 0);
    let generation_of = |hydro_id: i32| VariableRef::HydroGeneration {
        hydro_id: EntityId(hydro_id),
        block_id: None,
        bus_id: None,
    };
    assert_eq!(
        call(generation_of(10), 0, &twin_ctx, &twin_layout),
        vec![(75, 1.0)]
    );

    let mut fx = default_fixture();
    fx.base.bounds.hydro_block_base_mut(0, 0).max_generation_mw = 0.0;
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    assert_eq!(
        layout.fpha_local_index,
        vec![None, None, Some(FphaLocal::new(0)), None]
    );
    assert_eq!(call(generation_of(10), 0, &ctx, &layout), vec![]);
    assert_eq!(
        call(generation_of(30), 2, &ctx, &layout),
        vec![(75 + 0 * 3 + 2, 1.0)]
    );
}

/// A plant without capacity keeps its turbine term: the turbine family is
/// sized by every hydro, so dropping the plant from the FPHA set moves no
/// turbine column.
///
/// derived: hydro 10 is position 0, so block 1 is `9 + 0 * 3 + 1`.
#[test]
fn hydro_turbined_of_a_plant_without_capacity_keeps_its_turbine_term() {
    let mut fx = default_fixture();
    fx.base.bounds.hydro_block_base_mut(0, 0).max_generation_mw = 0.0;
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroTurbined {
            hydro_id: EntityId(10),
            block_id: None,
            bus_id: None,
        },
        1,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(9 + 0 * 3 + 1, 1.0)]);
}

/// A constant-productivity plant is never dropped for lack of capacity: its
/// generation term stays the turbine column scaled by its productivity, and
/// the column is frozen by its bounds rather than removed.
///
/// derived: hydro 20 is position 1 at productivity 2.5, so block 0 is
/// `(9 + 1 * 3 + 0, 2.5)`.
#[test]
fn hydro_generation_of_a_constant_productivity_plant_without_capacity_keeps_its_turbine_term() {
    let mut fx = default_fixture();
    fx.base.bounds.hydro_block_base_mut(1, 0).max_generation_mw = 0.0;
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroGeneration {
            hydro_id: EntityId(20),
            block_id: None,
            bus_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(9 + 1 * 3 + 0, 2.5)]);
}

// ── Bus-selector tests ────────────────────────────────────────────────────

/// A padding plant (1 cell, global index 0) plus a two-bus split plant (cells
/// 1 and 2) whose group ids (78, 77) differ from their `unit_groups`
/// positions — the fixture shape both bus-selector resolver tests need to
/// discriminate a cell-bus lookup from a first-cell shortcut.
fn bus_selector_hydros(generation_model: HydroGenerationModel) -> Vec<Hydro> {
    let padding = geometry_hydro(0);
    let split = geometry_hydro_with_groups(
        1,
        vec![
            make_unit_group(EntityId(78), EntityId(10), 0.0, 100.0, 0.0, 50.0),
            make_unit_group(EntityId(77), EntityId(20), 0.0, 200.0, 0.0, 80.0),
        ],
        generation_model,
    );
    vec![padding, split]
}

/// Shared fixture builder for the two `ConstantProductivity` bus-selector
/// tests below ([`resolve_turbine_bus_selector_picks_one_cell`],
/// [`resolve_generation_bus_selector_on_constant_productivity_picks_one_cell`]):
/// 3 cells (1 padding + 2 split), n_blks=5.
fn turbine_bus_selector_fixture() -> ResolverFixture {
    let hydros = bus_selector_hydros(HydroGenerationModel::ConstantProductivity);
    let n = hydros.len();
    ResolverFixture::new(
        hydros,
        vec![],
        vec![],
        vec![],
        5,
        constant_productivity_models(n, 1.0),
        EvaporationModelSet::new(vec![EvaporationModel::None; n]),
        vec![],
        vec![],
        vec![],
    )
}

/// `HydroTurbined{bus_id: Some(b)}` resolves to exactly the requested cell's
/// own turbine column — never the plant's other cell, never both — and
/// `bus_id: None` stays the unchanged one-pair-per-cell sum. The split
/// plant's `Hydro::bus_id` (999) equals neither group's bus (10, 20):
/// resolving against it (instead of `HydroCellIndex::bus_of`) misses and
/// returns empty for `bus_id: Some(20)`; resolving via `first_cell_of`
/// instead of `cell_of_bus` returns the FIRST cell's column instead.
#[test]
fn resolve_turbine_bus_selector_picks_one_cell() {
    let mut fx = turbine_bus_selector_fixture();
    let ctx = fx.base.ctx();
    assert_eq!(ctx.hydro_cell_index.n_cells(), 3);
    assert_eq!(ctx.hydro_cell_index.cells_of(HydroSys::new(1)), 1..3);
    assert_eq!(ctx.hydro_cell_index.bus_of(HydroCell::new(1)), EntityId(10));
    assert_eq!(
        ctx.hydro_cell_index.bus_of(HydroCell::new(2)),
        EntityId(20),
        "cell 2 (ascending bus order) is the SECOND cell under test"
    );
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let n_blks = layout.clock.n_blks();
    let turbine_start = layout.geometry.turbine.start;

    let picked = call(
        VariableRef::HydroTurbined {
            hydro_id: ctx.hydros[1].id,
            block_id: Some(3),
            bus_id: Some(EntityId(20)),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(picked, vec![(turbine_start + 2 * n_blks + 3, 1.0)]);

    let summed = call(
        VariableRef::HydroTurbined {
            hydro_id: ctx.hydros[1].id,
            block_id: Some(3),
            bus_id: None,
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        summed,
        vec![
            (turbine_start + 1 * n_blks + 3, 1.0),
            (turbine_start + 2 * n_blks + 3, 1.0),
        ]
    );
}

/// `HydroGeneration{bus_id: Some(b)}` on a `ConstantProductivity` plant
/// resolves to exactly the requested cell's own turbine column scaled by the
/// plant's `ρ` — never the plant's first cell, and never the sum over cells.
/// Same fixture as [`resolve_turbine_bus_selector_picks_one_cell`] (the split
/// plant's `Hydro::bus_id` (999) equals neither group's bus (10, 20)), but
/// resolved through `resolve_hydro_generation`'s `ConstantProductivity` arm —
/// the combination neither that test (`HydroTurbined`) nor
/// [`resolve_generation_bus_selector_maps_to_the_cells_fpha_column`]
/// (`HydroGeneration` × FPHA) reaches. `productivity != 1.0` distinguishes the
/// scaled result from the raw turbine coefficient.
#[test]
fn resolve_generation_bus_selector_on_constant_productivity_picks_one_cell() {
    let mut fx = turbine_bus_selector_fixture();
    let mut ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let n_blks = layout.clock.n_blks();
    let turbine_start = layout.geometry.turbine.start;

    let productivity = 2.5;
    let prod = ProductionModelSet::new(
        vec![
            vec![ResolvedProductionModel::ConstantProductivity { productivity: 1.0 }],
            vec![ResolvedProductionModel::ConstantProductivity { productivity }],
        ],
        ctx.hydros,
        1,
    );
    ctx.production_models = &prod;

    let picked = call(
        VariableRef::HydroGeneration {
            hydro_id: ctx.hydros[1].id,
            block_id: Some(3),
            bus_id: Some(EntityId(20)),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(picked, vec![(turbine_start + 2 * n_blks + 3, productivity)]);

    let summed = call(
        VariableRef::HydroGeneration {
            hydro_id: ctx.hydros[1].id,
            block_id: Some(3),
            bus_id: None,
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        summed,
        vec![
            (turbine_start + 1 * n_blks + 3, productivity),
            (turbine_start + 2 * n_blks + 3, productivity),
        ]
    );
}

/// Production models for the FPHA bus-selector fixture: hydro 0
/// (`ConstantProductivity`, padding), hydro 1 (`Fpha`, one zero-coefficient
/// plane).
fn fpha_bus_selector_production_models() -> ProductionModelSet {
    ProductionModelSet::new(
        vec![
            vec![ResolvedProductionModel::ConstantProductivity { productivity: 1.0 }],
            vec![ResolvedProductionModel::Fpha {
                planes: vec![FphaPlane {
                    intercept: 0.0,
                    gamma_v: 0.0,
                    gamma_q: 0.0,
                    gamma_s: 0.0,
                }],
            }],
        ],
        &minimal_hydros(2),
        1,
    )
}

/// `HydroGeneration{bus_id: Some(b)}` on an FPHA plant maps the selected cell
/// to its OFFSET within the plant's own cell range
/// (`fpha_cell_local_start[fpha_local] + (cell.get() - cells_of(h).start)`),
/// never the cell's absolute index — the leading non-FPHA padding plant makes
/// the two diverge (`cells_of(h).start == 1` while `fpha_cell_local_start[0]
/// == 0`, since the FPHA-local prefix sums only over FPHA plants).
/// `bus_id: None` stays the unchanged one-pair-per-cell resolution.
#[test]
fn resolve_generation_bus_selector_maps_to_the_cells_fpha_column() {
    let hydros = bus_selector_hydros(HydroGenerationModel::Fpha);
    let mut fx = ResolverFixture::new(
        hydros,
        vec![],
        vec![],
        vec![],
        4,
        fpha_bus_selector_production_models(),
        EvaporationModelSet::new(vec![EvaporationModel::None; 2]),
        vec![],
        vec![],
        vec![],
    );
    let ctx = fx.base.ctx();
    assert_eq!(ctx.hydro_cell_index.cells_of(HydroSys::new(1)), 1..3);
    assert_eq!(ctx.hydro_cell_index.bus_of(HydroCell::new(2)), EntityId(20));

    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let n_blks = layout.clock.n_blks();
    let generation_start = layout.geometry.generation.start;

    let picked = call(
        VariableRef::HydroGeneration {
            hydro_id: ctx.hydros[1].id,
            block_id: Some(3),
            bus_id: Some(EntityId(20)),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(picked, vec![(generation_start + 1 * n_blks + 3, 1.0)]);

    let summed = call(
        VariableRef::HydroGeneration {
            hydro_id: ctx.hydros[1].id,
            block_id: Some(3),
            bus_id: None,
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        summed,
        vec![
            (generation_start + 0 * n_blks + 3, 1.0),
            (generation_start + 1 * n_blks + 3, 1.0),
        ]
    );
}

// ── HydroEvaporation tests ────────────────────────────────────────────────

/// Dedicated evap-hydro geom (evap hydro at pos 0):
/// N=2, L=0, T=0, Ln=0, B=1, K=1, no penalty, no FPHA.
/// theta = 2*N = 4
/// turbine:    [5, 7)
/// spillage:   [7, 9)
/// diversion:  [9, 11)
/// deficit:   [11, 12)
/// excess:    [12, 13)
/// evap cols: [13, 16)  → evaporation_flow=13, f_evap_plus=14, f_evap_minus=15
#[test]
fn hydro_evaporation_maps_to_evaporation_flow_col() {
    let mut fx = evaporation_fixture(1);
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroEvaporation {
            hydro_id: EntityId(10),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(13, 1.0)]);
}

#[test]
fn hydro_evaporation_no_evap_model_returns_empty() {
    let mut fx = evaporation_fixture(1);
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    // Hydro 20 (pos=1) has no evaporation in evap_hydro_indices=[0]
    let result = call(
        VariableRef::HydroEvaporation {
            hydro_id: EntityId(20),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert!(result.is_empty());
}

/// At `K = 3` on a parallel stage, `HydroEvaporation{None}` and every named block
/// resolve to the SAME single stage-level slot (one entry, NOT a sum over blocks);
/// an out-of-range block still resolves to empty.
#[test]
fn hydro_evaporation_parallel_every_block_resolves_stage_slot() {
    let mut fx = evaporation_fixture(3);
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    assert_eq!(
        layout.geometry.evap_indices.len(),
        1,
        "a parallel stage reserves exactly one evaporation slot per evaporating hydro"
    );

    let resolve = |block_id: Option<usize>| {
        call(
            VariableRef::HydroEvaporation {
                hydro_id: EntityId(10),
                block_id,
            },
            0,
            &ctx,
            &layout,
        )
    };

    let none = resolve(None);
    assert_eq!(
        none.len(),
        1,
        "None resolves to one column, not a K-block sum"
    );
    assert_eq!(none, resolve(Some(0)), "None resolves to block 0");
    assert_eq!(
        resolve(Some(0)),
        resolve(Some(1)),
        "every block on a parallel stage names the same stage-level slot"
    );
    assert_eq!(
        resolve(Some(1)),
        resolve(Some(2)),
        "every block on a parallel stage names the same stage-level slot"
    );
    assert!(
        resolve(Some(3)).is_empty(),
        "out-of-range block resolves to empty"
    );
}

// ── Pumping tests ─────────────────────────────────────────────────────────
//
// `default_fixture` declares two real pumping stations, id 10 (p_idx 0,
// consumption 2.5 MW/(m³/s), pumping hydro 10 into hydro 20) and id 20
// (p_idx 1, consumption 0.75, pumping hydro 30 into hydro 40) — real fixture
// hydro references, not the inert `EntityId(0)` placeholder. Block-major
// column = col_pumping_start + p_idx * n_blks + blk, read from the real
// layout, never a hand-picked base.

/// The pumping-flow column family's full extent for this stage
/// (`col_pumping_start .. col_pumping_start + n_pumping * n_blks`) — the range
/// every resolved `PumpingFlow`/`PumpingPower` column must fall inside.
fn pumping_col_range(layout: &StageLayout<'_>) -> Range<usize> {
    layout.geometry.pumping_flow.clone()
}

/// `PumpingFlow{station, Some(blk)}` → the block-major flow column × 1.0.
///
/// Station id 20 at p_idx 1, blk 2: col = col_pumping_start + 1*n_blks + 2.
#[test]
fn pumping_flow_resolves_to_flow_column_with_unit_coeff() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let col_pumping_start = layout.geometry.pumping_flow.start;
    let n_blks = layout.clock.n_blks();

    let result = call(
        VariableRef::PumpingFlow {
            station_id: EntityId(20),
            block_id: Some(2),
        },
        0, // block_idx — overridden by block_id = Some(2)
        &ctx,
        &layout,
    );

    let expected_col = col_pumping_start + 1 * n_blks + 2;
    assert_eq!(result, vec![(expected_col, 1.0)]);
    assert!(pumping_col_range(&layout).contains(&expected_col));
}

/// `PumpingPower{station, Some(blk)}` → the SAME flow column × consumption.
///
/// Station id 10 at p_idx 0, blk 1: col = col_pumping_start + 0*n_blks + 1,
/// coeff = 2.5. The column is identical to `PumpingFlow` for the same
/// (station, blk) — the power term aliases the flow column, it is not a
/// separate column.
#[test]
fn pumping_power_resolves_to_flow_column_with_consumption_coeff() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let col_pumping_start = layout.geometry.pumping_flow.start;
    let n_blks = layout.clock.n_blks();

    let blk = 1;
    let power = call(
        VariableRef::PumpingPower {
            station_id: EntityId(10),
            block_id: Some(blk),
        },
        0,
        &ctx,
        &layout,
    );
    let flow = call(
        VariableRef::PumpingFlow {
            station_id: EntityId(10),
            block_id: Some(blk),
        },
        0,
        &ctx,
        &layout,
    );

    let expected_col = col_pumping_start + 0 * n_blks + blk;
    assert_eq!(power, vec![(expected_col, 2.5)]);
    // Same column as flow — PumpingPower must alias, not allocate a new column.
    assert_eq!(power[0].0, flow[0].0);
    assert!(pumping_col_range(&layout).contains(&expected_col));
}

/// `PumpingFlow{station, None}` with `block_idx = k` resolves the single
/// column for block `k` (`eff_blk = block_id.unwrap_or(block_idx)`), so the
/// caller's per-block loop yields one `(col, 1.0)` entry per block in order.
#[test]
fn pumping_flow_none_resolves_per_block() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let col_pumping_start = layout.geometry.pumping_flow.start;
    let n_blks = layout.clock.n_blks();
    let range = pumping_col_range(&layout);

    let per_block: Vec<(usize, f64)> = (0..n_blks)
        .map(|blk| {
            let r = call(
                VariableRef::PumpingFlow {
                    station_id: EntityId(10),
                    block_id: None,
                },
                blk, // block_idx supplies the effective block
                &ctx,
                &layout,
            );
            assert_eq!(r.len(), 1);
            assert!(range.contains(&r[0].0));
            r[0]
        })
        .collect();

    assert_eq!(
        per_block,
        vec![
            (col_pumping_start + 0, 1.0),
            (col_pumping_start + 1, 1.0),
            (col_pumping_start + 2, 1.0),
        ]
    );
}

/// `PumpingPower{station, None}` resolves to the per-block column × consumption.
///
/// Station id 20 at p_idx 1, consumption 0.75.
#[test]
fn pumping_power_none_resolves_per_block_with_consumption() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let col_pumping_start = layout.geometry.pumping_flow.start;
    let n_blks = layout.clock.n_blks();
    let range = pumping_col_range(&layout);

    let per_block: Vec<(usize, f64)> = (0..n_blks)
        .map(|blk| {
            let r = call(
                VariableRef::PumpingPower {
                    station_id: EntityId(20),
                    block_id: None,
                },
                blk,
                &ctx,
                &layout,
            );
            assert_eq!(r.len(), 1);
            assert!(range.contains(&r[0].0));
            r[0]
        })
        .collect();

    assert_eq!(
        per_block,
        vec![
            (col_pumping_start + 1 * n_blks + 0, 0.75),
            (col_pumping_start + 1 * n_blks + 1, 0.75),
            (col_pumping_start + 1 * n_blks + 2, 0.75),
        ]
    );
}

#[test]
fn pumping_unknown_station_returns_empty() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    for var_ref in [
        VariableRef::PumpingFlow {
            station_id: EntityId(999),
            block_id: None,
        },
        VariableRef::PumpingPower {
            station_id: EntityId(999),
            block_id: Some(0),
        },
    ] {
        let result = call(var_ref, 0, &ctx, &layout);
        assert!(
            result.is_empty(),
            "unknown station must return empty vec, got: {result:?} for {var_ref:?}"
        );
    }
}

/// `n_pumping == 0` (no stations) resolves to `vec![]` — the empty `positions`
/// lookup misses before `col_pumping_start` is ever used. Deliberately overrides
/// the fixture's own declared two stations with none.
#[test]
fn pumping_no_stations_returns_empty() {
    let mut fx = default_fixture();
    let mut ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let no_stations: Vec<PumpingStation> = Vec::new();
    ctx.pumping_stations = &no_stations;
    let positions_no_stations = EntityPositions::from_slices(
        ctx.hydros.iter().map(|h| h.id),
        ctx.thermals.iter().map(|t| t.id),
        ctx.lines.iter().map(|l| l.id),
        ctx.buses.iter().map(|b| b.id),
        [],
        ctx.contracts.iter().map(|c| c.id),
        ctx.non_controllable_sources.iter().map(|n| n.id),
    );
    ctx.positions = &positions_no_stations;

    for var_ref in [
        VariableRef::PumpingFlow {
            station_id: EntityId(10),
            block_id: Some(0),
        },
        VariableRef::PumpingPower {
            station_id: EntityId(10),
            block_id: None,
        },
    ] {
        let result = call(var_ref, 0, &ctx, &layout);
        assert!(
            result.is_empty(),
            "n_pumping == 0 must return empty vec, got: {result:?} for {var_ref:?}"
        );
    }
}

// ── Contract resolution tests ─────────────────────────────────────────────

/// `contract_family_slot` counts only same-direction contracts before `c_sys`.
/// Slice order: import(10), export(20), import(30), export(40) → import slots
/// 0,1 and export slots 0,1.
#[test]
fn contract_family_slot_counts_per_direction() {
    let contracts = vec![
        make_contract(10, ContractType::Import),
        make_contract(20, ContractType::Export),
        make_contract(30, ContractType::Import),
        make_contract(40, ContractType::Export),
    ];
    assert_eq!(
        contract_family_slot(&contracts, 0),
        (ContractType::Import, 0)
    );
    assert_eq!(
        contract_family_slot(&contracts, 1),
        (ContractType::Export, 0)
    );
    assert_eq!(
        contract_family_slot(&contracts, 2),
        (ContractType::Import, 1)
    );
    assert_eq!(
        contract_family_slot(&contracts, 3),
        (ContractType::Export, 1)
    );
}

/// Two imports + one export, on the default fixture's own REAL declared
/// contracts (`n_contract_import = 2`, `n_contract_export = 1`) and their real
/// `layout.geometry.contract_import`/`contract_export` bases — the second
/// import (id 30, per-family slot 1) at block 0 is
/// `layout.geometry.contract_col(Import, 1, 0) = import_start + n_blks`.
#[test]
fn contract_import_resolves_to_column_with_unit_coefficient() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::ContractImport {
            contract_id: EntityId(30),
            block_id: Some(0),
        },
        0,
        &ctx,
        &layout,
    );

    let import_start = layout.geometry.contract_import.start;
    let expected_col = import_start + 1 * layout.clock.n_blks() + 0;
    assert_eq!(result, vec![(expected_col, 1.0)]);
    assert!(layout.geometry.contract_import.contains(&expected_col));
}

/// The variable's own coefficient is `+1.0`; the injection/withdrawal sign is
/// owned by the load-balance fill, not here. Same fixture's real contracts as
/// the import test: export id 20 is per-family slot 0,
/// `grid.flat(export_start, 0, 2)`.
#[test]
fn contract_export_resolves_to_column_with_unit_coefficient() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::ContractExport {
            contract_id: EntityId(20),
            block_id: Some(2),
        },
        0,
        &ctx,
        &layout,
    );

    let export_start = layout.geometry.contract_export.start;
    let expected_col = export_start + 0 * layout.clock.n_blks() + 2;
    assert_eq!(result, vec![(expected_col, 1.0)]);
    assert!(layout.geometry.contract_export.contains(&expected_col));
}

/// An unknown contract id misses `contract_pos` and resolves to empty — the
/// defense-in-depth fallback past referential validation.
#[test]
fn contract_unknown_id_returns_empty() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::ContractImport {
            contract_id: EntityId(99),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert!(result.is_empty());
}

// ── NonControllableGeneration tests ───────────────────────────────────────

/// N=0 hydros, B=1 bus, K=2 blocks, two non-controllable sources: id 3 at
/// position 0 and id 7 at position 1.
fn ncs_fixture() -> ResolverFixture {
    let mut fx = ResolverFixture::new(
        vec![],
        vec![],
        vec![],
        vec![make_bus(100, 1)],
        2,
        ProductionModelSet::new(vec![], &[], 1),
        EvaporationModelSet::new(vec![]),
        vec![],
        vec![],
        vec![],
    );
    let source = |id| NonControllableSource {
        id: EntityId(id),
        name: String::new(),
        operational_start_date: chrono::NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
        bus_id: EntityId(100),
        entry_stage_id: None,
        exit_stage_id: None,
        max_generation_mw: 0.0,
        allow_curtailment: false,
        curtailment_cost: 0.0,
    };
    fx.base.non_controllable_sources = vec![source(3), source(7)];
    fx
}

/// Source 7 is NCS position 1 of a K=2 stage: `ncs_start + 1*2 + blk`, at the
/// current block for `block_id = None` and at block 0 for `Some(0)`.
#[test]
fn non_controllable_generation_resolves_to_its_generation_column() {
    let mut fx = ncs_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let ncs_start = layout.geometry.ncs_generation.start;
    let source_7 = |block_id| VariableRef::NonControllableGeneration {
        source_id: EntityId(7),
        block_id,
    };

    assert_eq!(
        call(source_7(None), 1, &ctx, &layout),
        vec![(ncs_start + 1 * 2 + 1, 1.0)]
    );
    assert_eq!(
        call(source_7(Some(0)), 1, &ctx, &layout),
        vec![(ncs_start + 1 * 2 + 0, 1.0)]
    );
}

#[test]
fn unknown_non_controllable_source_resolves_to_nothing() {
    let mut fx = ncs_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::NonControllableGeneration {
            source_id: EntityId(999),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert!(result.is_empty());
}

// ── Stub entity tests ─────────────────────────────────────────────────────

/// `HydroWithdrawal` resolves to an empty vec: withdrawal carries no LP
/// decision column (a schedule fixed by bounds, not a decision variable), so
/// a generic-constraint term referencing it contributes no `(column,
/// coefficient)` pair — the deliberate stub contract documented above the
/// `resolve_variable_ref` stub arm. `EntityId(999)` is in no `hydro_pos`
/// entry, confirming the empty return is unconditional, not a missing-id
/// fall-through.
#[test]
fn hydro_withdrawal_returns_empty() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroWithdrawal {
            hydro_id: EntityId(999),
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(
        result,
        Vec::<(usize, f64)>::new(),
        "HydroWithdrawal must resolve to no column (no-LP-column stub contract)"
    );
}

/// `NonControllableCurtailment` resolves to an empty vec: curtailment has no
/// decision column of its own, so a generic-constraint term referencing it
/// contributes no `(column, coefficient)` pair — the same deliberate stub
/// contract as `HydroWithdrawal`. `EntityId(999)` is
/// in no position map, confirming the empty return is unconditional, not a
/// missing-id fall-through.
#[test]
fn non_controllable_curtailment_returns_empty() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::NonControllableCurtailment {
            source_id: EntityId(999),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(
        result,
        Vec::<(usize, f64)>::new(),
        "NonControllableCurtailment must resolve to no column (no-LP-column stub contract)"
    );
}

// ── Missing entity ID test ─────────────────────────────────────────────────

#[test]
fn missing_entity_id_returns_empty() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::ThermalGeneration {
            thermal_id: EntityId(999),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert!(result.is_empty());
}

// ── BusDeficit tests ──────────────────────────────────────────────────────

/// bus_pos[EntityId(100)] = 0, deficit.start = 57, S = 2, n_blks = 3, block_idx = 0 →
/// [(57 + 0*2*3 + 0*3, 1.0), (57 + 0*2*3 + 1*3, 1.0)] = [(57, 1.0), (60, 1.0)].
#[test]
fn bus_deficit_returns_one_entry_per_segment() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::BusDeficit {
            bus_id: EntityId(100),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result.len(), 2);
    assert_eq!(result[0], (57, 1.0));
    assert_eq!(result[1], (60, 1.0));
}

/// bus_pos[EntityId(200)] = 1, deficit.start = 57, S = 2, n_blks = 3, blk = 1:
/// seg0 = 57 + 1*2*3 + 0*3 + 1 = 64; seg1 = 57 + 1*2*3 + 1*3 + 1 = 67.
#[test]
fn bus_deficit_second_bus_block_1() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::BusDeficit {
            bus_id: EntityId(200),
            block_id: None,
        },
        1,
        &ctx,
        &layout,
    );

    assert_eq!(result.len(), 2);
    assert_eq!(result[0], (64, 1.0));
    assert_eq!(result[1], (67, 1.0));
}

// ── BusExcess tests ───────────────────────────────────────────────────────

/// bus_pos[EntityId(100)] = 0, excess.start = 69, n_blks = 3, block = 2 →
/// [(69 + 0*3 + 2, 1.0)] = [(71, 1.0)].
#[test]
fn bus_excess_maps_to_excess_column() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::BusExcess {
            bus_id: EntityId(100),
            block_id: None,
        },
        2,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(69 + 0 * 3 + 2, 1.0)]);
}

// ── LineDirect / LineReverse tests ────────────────────────────────────────

/// line_pos[EntityId(50)] = 0, line_fwd.start = 51, n_blks = 3, block = 1 →
/// [(51 + 0*3 + 1, 1.0)] = [(52, 1.0)].
#[test]
fn line_direct_maps_to_fwd_column() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::LineDirect {
            line_id: EntityId(50),
            block_id: None,
        },
        1,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(51 + 0 * 3 + 1, 1.0)]);
}

/// line_pos[EntityId(50)] = 0, line_rev.start = 54, n_blks = 3, block = 0 → [(54, 1.0)].
#[test]
fn line_reverse_maps_to_rev_column() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::LineReverse {
            line_id: EntityId(50),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(54, 1.0)]);
}

// ── LineExchange tests ──────────────────────────────────────────────────────

/// LineExchange maps to both line_fwd and line_rev columns with opposite signs.
///
/// line_pos[EntityId(50)] = 0, line_fwd.start = 51, line_rev.start = 54,
/// n_blks = 3, block = 1
/// Expected: [(51 + 0*3 + 1, 1.0), (54 + 0*3 + 1, -1.0)] = [(52, 1.0), (55, -1.0)]
#[test]
fn line_exchange_maps_to_fwd_and_rev_columns() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::LineExchange {
            line_id: EntityId(50),
            block_id: None,
        },
        1,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(52, 1.0), (55, -1.0)]);
}

/// `line_exchange` and `line_direct` on one line land on the same forward column,
/// so each generic row stores one summed entry there and the exchange's reverse
/// entry on the reverse column.
///
/// derived: forward 1.0 + 1.0; reverse -1.0
#[test]
fn generic_row_merges_line_exchange_and_line_direct() {
    let line = EntityId(50);
    let mut expression = ConstraintExpression {
        terms: vec![
            LinearTerm::literal(
                1.0,
                VariableRef::LineExchange {
                    line_id: line,
                    block_id: None,
                },
            ),
            LinearTerm::literal(
                1.0,
                VariableRef::LineDirect {
                    line_id: line,
                    block_id: None,
                },
            ),
        ],
    };
    expression.canonicalize();
    let constraint = GenericConstraint {
        id: EntityId(7),
        name: "line_alias".to_string(),
        description: None,
        expression,
        slack: None,
        bound_lower: None,
        bound_upper: None,
    };

    let mut fx = default_fixture();
    let id_map: HashMap<i32, usize> = [(7, 0)].into_iter().collect();
    let rows = [(7_i32, 0_i32, None::<i32>, None, Some(100.0_f64))];
    fx.base.resolved_generic_bounds =
        ResolvedGenericConstraintBounds::new(&id_map, rows.into_iter());
    fx.base.generic_constraints = vec![constraint];
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let n_blks = layout.clock.n_blks();
    assert_eq!(
        layout.geometry.generic_constraint.len(),
        n_blks,
        "a block-dependent expression expands to one generic row per block"
    );

    let fill = fill_generic_constraints_for_test(
        &ctx,
        &fx.stage,
        0,
        &layout,
        vec![Vec::new(); layout.num_cols],
    );

    for blk in 0..n_blks {
        let direct = VariableRef::LineDirect {
            line_id: line,
            block_id: None,
        };
        let exchange = VariableRef::LineExchange {
            line_id: line,
            block_id: None,
        };
        let forward = call(direct, blk, &ctx, &layout)[0].0;
        let reverse = call(exchange, blk, &ctx, &layout)[1].0;
        let row = layout.generic_row(blk);
        let at = |col: usize| -> Vec<f64> {
            fill.col_entries[col]
                .iter()
                .filter(|&&(r, _)| r == row)
                .map(|&(_, v)| v)
                .collect()
        };
        assert_eq!(at(forward), vec![2.0], "blk {blk}: forward column");
        assert_eq!(at(reverse), vec![-1.0], "blk {blk}: reverse column");
    }
}

/// LineExchange with explicit block_id overrides current block_idx.
///
/// block_idx = 2 but block_id = Some(0)
/// Expected: [(51, 1.0), (54, -1.0)]
#[test]
fn line_exchange_with_explicit_block() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::LineExchange {
            line_id: EntityId(50),
            block_id: Some(0),
        },
        2,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(51, 1.0), (54, -1.0)]);
}

#[test]
fn line_exchange_unknown_id_returns_empty() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::LineExchange {
            line_id: EntityId(999),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert!(result.is_empty());
}

// ── AnticipatedDecision tests ─────────────────────────────────────────────
//
// `anticipated_fixture` builds N=0 hydros, T=2 thermals (pos 0 = regular, pos
// 1 = anticipated), Ln=0, B=1 bus, K=2 blocks, n_anticipated=1, lead_stages=2
// — the same dims [`anticipated_decision_maps_to_correct_column`]'s doc
// derives `anticipated_decision.start = 9` from.

/// `AnticipatedDecision` for an anticipated thermal maps to
/// `anticipated_decision.start + local_idx`: EntityId(6) at sys_pos=1
/// (`anticipated_plants`'s only entry), anticipated_decision.start = 9, local_idx = 0
/// → column 9.
#[test]
fn anticipated_decision_maps_to_correct_column() {
    let mut fx = anticipated_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    assert_eq!(
        layout.geometry.anticipated_decision.start, 9,
        "anticipated_decision.start should be 9, got {}",
        layout.geometry.anticipated_decision.start
    );

    let result = call(
        VariableRef::AnticipatedDecision {
            thermal_id: EntityId(6), // sys_pos=1, local anticipated idx=0
        },
        0, // block_idx is ignored for stage-level variable
        &ctx,
        &layout,
    );

    assert_eq!(
        result,
        vec![(9, 1.0)],
        "AnticipatedDecision(6) should resolve to column 9 (anticipated_decision.start + 0)"
    );
}

/// `AnticipatedDecision` is stage-level — the returned column is the same
/// regardless of `block_idx`.
#[test]
fn anticipated_decision_ignores_block_idx() {
    let mut fx = anticipated_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    for block_idx in [0, 1] {
        let result = call(
            VariableRef::AnticipatedDecision {
                thermal_id: EntityId(6),
            },
            block_idx,
            &ctx,
            &layout,
        );
        assert_eq!(
            result,
            vec![(9, 1.0)],
            "AnticipatedDecision must be stage-level (block_idx={block_idx} should not change column)"
        );
    }
}

/// A regular (non-anticipated) thermal returns empty (defense-in-depth):
/// EntityId(5) at sys_pos=0 is NOT in `anticipated_plants`.
#[test]
fn anticipated_decision_non_anticipated_thermal_returns_empty() {
    let mut fx = anticipated_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::AnticipatedDecision {
            thermal_id: EntityId(5), // sys_pos=0, NOT anticipated
        },
        0,
        &ctx,
        &layout,
    );

    assert!(
        result.is_empty(),
        "AnticipatedDecision for non-anticipated thermal must return empty vec, got: {result:?}"
    );
}

#[test]
fn anticipated_decision_unknown_entity_returns_empty() {
    let mut fx = anticipated_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::AnticipatedDecision {
            thermal_id: EntityId(999), // unknown
        },
        0,
        &ctx,
        &layout,
    );

    assert!(
        result.is_empty(),
        "AnticipatedDecision for unknown entity must return empty vec, got: {result:?}"
    );
}

// ── Single-column resolver family/range tests ─────────────────────────────

/// Each single-column family's resolver (`resolve_hydro_spillage`,
/// `resolve_hydro_diversion`, `resolve_thermal_generation`,
/// `resolve_line_direct`, `resolve_line_reverse`, `resolve_bus_excess`) lands
/// inside its matching `layout.geometry.<family>` range — the contract
/// `resolve_block_column` upholds for every one of its six callers.
#[test]
fn single_column_resolvers_land_inside_their_equipment_range() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let cases: [(VariableRef, &Range<usize>); 6] = [
        (
            VariableRef::HydroSpillage {
                hydro_id: EntityId(20),
                block_id: Some(1),
            },
            &layout.geometry.spillage,
        ),
        (
            VariableRef::HydroDiversion {
                hydro_id: EntityId(20),
                block_id: Some(1),
            },
            &layout.geometry.diversion,
        ),
        (
            VariableRef::ThermalGeneration {
                thermal_id: EntityId(5),
                block_id: Some(1),
            },
            &layout.geometry.thermal,
        ),
        (
            VariableRef::LineDirect {
                line_id: EntityId(50),
                block_id: Some(1),
            },
            &layout.geometry.line_fwd,
        ),
        (
            VariableRef::LineReverse {
                line_id: EntityId(50),
                block_id: Some(1),
            },
            &layout.geometry.line_rev,
        ),
        (
            VariableRef::BusExcess {
                bus_id: EntityId(100),
                block_id: Some(1),
            },
            &layout.geometry.excess,
        ),
    ];

    for (var_ref, range) in cases {
        let result = call(var_ref, 0, &ctx, &layout);
        assert_eq!(result.len(), 1, "{var_ref:?}");
        assert!(
            range.contains(&result[0].0),
            "{var_ref:?} resolved outside its family range"
        );
    }
}

// ── HydroTurbined / HydroSpillage tests ───────────────────────────────────

#[test]
fn hydro_turbined_maps_to_turbine_column() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    // hydro pos=1 (EntityId 20), turbine.start=9, n_blks=3, block=2
    let result = call(
        VariableRef::HydroTurbined {
            hydro_id: EntityId(20),
            block_id: None,
            bus_id: None,
        },
        2,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(9 + 1 * 3 + 2, 1.0)]);
}

#[test]
fn hydro_spillage_maps_to_spillage_column() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    // hydro pos=3 (EntityId 40), spillage.start=21, n_blks=3, block=1
    let result = call(
        VariableRef::HydroSpillage {
            hydro_id: EntityId(40),
            block_id: None,
        },
        1,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(21 + 3 * 3 + 1, 1.0)]);
}

/// `layout.geometry.diversion.start = 33`. For hydro pos=1 (EntityId 20),
/// n_blks=3, block=2 the flat block-major address is `33 + 1*3 + 2 = 38` with
/// the unit coefficient.
#[test]
fn diversion_maps_to_diversion_column() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroDiversion {
            hydro_id: EntityId(20),
            block_id: None,
        },
        2,
        &ctx,
        &layout,
    );

    assert_eq!(result, vec![(33 + 1 * 3 + 2, 1.0)]);
}

// ── HydroInflow tests ──────────────────────────────────────────────────────

/// Cascade for the total-inflow tests: EntityId(10) and EntityId(20) both
/// flow into EntityId(40), so `upstream(40) = [10, 20]` (ID-sorted). The
/// three hydros map to system positions 0, 1, 3 via `make_hydro_pos`.
fn make_inflow_cascade() -> CascadeTopology {
    CascadeTopology::build(&[
        make_hydro(10, Some(40)),
        make_hydro(20, Some(40)),
        make_hydro(30, None),
        make_hydro(40, None),
    ])
}

/// A two-upstream hydro (no diversion-into) resolves at block `k` to its own
/// realized-inflow pair plus, in canonical upstream order, each upstream plant's
/// turbine + spillage column, all coefficients `+1.0`.
/// Target EntityId(40) at pos_h=3; upstream [10, 20] at pos 0, 1.
/// turbine.start=9, spillage.start=21, n_blks=3, k=2.
#[test]
fn hydro_inflow_two_upstream_canonical_order() {
    let mut fx = default_fixture();
    let mut ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let cascade = make_inflow_cascade();
    ctx.cascade = &cascade;

    let blk = 2;
    let (inflow, columns) = call_with_inflow(
        VariableRef::HydroInflow {
            hydro_id: EntityId(40),
            block_id: Some(blk),
        },
        0, // block_idx — overridden by block_id = Some(blk)
        &ctx,
        &layout,
    );

    let turb = 9; // turbine.start
    let spill = 21; // spillage.start
    let nb = 3; // n_blks
    assert_eq!(inflow, vec![(3, 1.0)]);
    assert_eq!(
        columns,
        vec![
            (turb + 0 * nb + blk, 1.0),  // upstream 10 turbine
            (spill + 0 * nb + blk, 1.0), // upstream 10 spillage
            (turb + 1 * nb + blk, 1.0),  // upstream 20 turbine
            (spill + 1 * nb + blk, 1.0), // upstream 20 spillage
        ]
    );
}

/// `block_id = None` with `block_idx = k` matches `block_id = Some(k)`
/// (the resolver uses `eff_blk = block_id.unwrap_or(block_idx)`).
#[test]
fn hydro_inflow_none_matches_some_block_idx() {
    let mut fx = default_fixture();
    let mut ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let cascade = make_inflow_cascade();
    ctx.cascade = &cascade;

    let blk = 2;
    let none_result = call_with_inflow(
        VariableRef::HydroInflow {
            hydro_id: EntityId(40),
            block_id: None,
        },
        blk, // block_idx supplies the effective block
        &ctx,
        &layout,
    );
    let some_result = call_with_inflow(
        VariableRef::HydroInflow {
            hydro_id: EntityId(40),
            block_id: Some(blk),
        },
        0,
        &ctx,
        &layout,
    );

    assert_eq!(none_result, some_result);
}

/// A hydro that also has a plant diverting into it gets the diversion column
/// ahead of the upstream terms (both are the hydro's own local inflow rate), after
/// its own realized-inflow pair. `diversion_upstream[40] = [2]` (system index 2),
/// diversion.start=33, n_blks=3, k=1 → (33 + 2*3 + 1, 1.0) = (40, 1.0).
#[test]
fn hydro_inflow_diversion_into_appends_diversion_column() {
    let mut fx = default_fixture();
    let mut ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let cascade = make_inflow_cascade();
    let div: HashMap<EntityId, Vec<usize>> = [(EntityId(40), vec![2])].into_iter().collect();
    ctx.cascade = &cascade;
    ctx.diversion_upstream = &div;

    let blk = 1;
    let (inflow, columns) = call_with_inflow(
        VariableRef::HydroInflow {
            hydro_id: EntityId(40),
            block_id: Some(blk),
        },
        0,
        &ctx,
        &layout,
    );

    let turb = 9; // turbine.start
    let spill = 21; // spillage.start
    let div_start = 33; // diversion.start
    let nb = 3; // n_blks
    assert_eq!(inflow, vec![(3, 1.0)]);
    assert_eq!(
        columns,
        vec![
            (div_start + 2 * nb + blk, 1.0), // diversion-into, system index 2
            (turb + 0 * nb + blk, 1.0),
            (spill + 0 * nb + blk, 1.0),
            (turb + 1 * nb + blk, 1.0),
            (spill + 1 * nb + blk, 1.0),
        ]
    );
}

/// A headwater hydro (no upstream, no diversion-into) resolves to exactly its own
/// realized-inflow pair and no column. EntityId(30) at pos=2 is a headwater in
/// `make_inflow_cascade`.
#[test]
fn hydro_inflow_headwater_resolves_to_its_own_inflow_only() {
    let mut fx = default_fixture();
    let mut ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let cascade = make_inflow_cascade();
    ctx.cascade = &cascade;

    for block_idx in [0, 1, 2] {
        let (inflow, columns) = call_with_inflow(
            VariableRef::HydroInflow {
                hydro_id: EntityId(30),
                block_id: None,
            },
            block_idx,
            &ctx,
            &layout,
        );
        assert_eq!(inflow, vec![(2, 1.0)], "block_idx={block_idx}");
        assert!(columns.is_empty(), "block_idx={block_idx}");
    }
}

/// `hydro_count == 0` resolves to `vec![]`: `anticipated_fixture` has no hydros,
/// so the resolver must short-circuit to `[]`.
#[test]
fn hydro_inflow_empty_when_no_hydros() {
    let mut fx = anticipated_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    assert_eq!(ctx.state.hydro_count, 0, "fixture must have no hydros");

    let result = call(
        VariableRef::HydroInflow {
            hydro_id: EntityId(0),
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert!(
        result.is_empty(),
        "HydroInflow with hydro_count == 0 must return empty vec, got: {result:?}"
    );
}

/// Two `HydroInflow` terms on one hydro merge into one inflow-coupling entry on the
/// row, summed in push order; two terms that cancel exactly leave no entry.
///
/// derived: a realized-inflow term enters at unit rate, so each term's multiplier is
/// its coefficient; `0.1 + 0.2` is not `0.3`, which `to_bits` can tell.
#[test]
fn inflow_coupling_merges_generic_hydro_inflow_terms_on_one_hydro() {
    let hydro_id = EntityId(20);
    let inflow = |coefficient: f64, block_id: Option<usize>| {
        LinearTerm::literal(coefficient, VariableRef::HydroInflow { hydro_id, block_id })
    };
    let constraint = |id: i32, terms: Vec<LinearTerm>| GenericConstraint {
        id: EntityId(id),
        name: format!("inflow_{id}"),
        description: None,
        expression: ConstraintExpression { terms },
        slack: None,
        bound_lower: None,
        bound_upper: None,
    };
    let (a, b, cancelled) = (0.1_f64, 0.2_f64, 0.7_f64);
    let unit_rate = 1.0_f64;

    let mut fx = default_fixture();
    let id_map: HashMap<i32, usize> = [(7, 0), (8, 1)].into_iter().collect();
    let rows = [
        (7_i32, 0_i32, Some(0_i32), None::<f64>, Some(100.0_f64)),
        (8, 0, Some(0), None, Some(100.0)),
    ];
    fx.base.resolved_generic_bounds =
        ResolvedGenericConstraintBounds::new(&id_map, rows.into_iter());
    fx.base.generic_constraints = vec![
        constraint(7, vec![inflow(a, None), inflow(b, Some(1))]),
        constraint(
            8,
            vec![inflow(cancelled, None), inflow(-cancelled, Some(1))],
        ),
    ];
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    assert_eq!(layout.geometry.generic_constraint.len(), 2);

    let coupling = fill_generic_constraints_for_test(
        &ctx,
        &fx.stage,
        0,
        &layout,
        vec![Vec::new(); layout.num_cols],
    )
    .coupling;

    let target = ctx.positions.hydro(hydro_id).unwrap();
    for h in 0..layout.state.hydro_count {
        let entries: Vec<(usize, u64)> = coupling
            .hydro_entries(HydroSys::new(h))
            .map(|(row, coefficient)| (row, coefficient.to_bits()))
            .collect();
        let expected = if h == target {
            vec![(
                layout.generic_row(0),
                (a * unit_rate + b * unit_rate).to_bits(),
            )]
        } else {
            Vec::new()
        };
        assert_eq!(entries, expected, "hydro {h}");
    }
}

#[test]
fn hydro_inflow_unknown_id_returns_empty() {
    let mut fx = default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let result = call(
        VariableRef::HydroInflow {
            hydro_id: EntityId(999), // unknown
            block_id: None,
        },
        0,
        &ctx,
        &layout,
    );

    assert!(
        result.is_empty(),
        "HydroInflow for unknown id must return empty vec, got: {result:?}"
    );
}

/// `up (10) -> mid (20) -> down (30)`: `mid` is `PreFilling` at stage id 1, `up -> mid`
/// carries a travel-time arc, and `up` also diverts into `down`.
fn inflow_term_fixture(block_mode: BlockMode) -> ResolverFixture {
    let mut mid = make_hydro(20, Some(30));
    mid.exit_stage_id = Some(1);
    let mut fx = ResolverFixture::new(
        vec![make_hydro(10, Some(20)), mid, make_hydro(30, None)],
        vec![],
        vec![],
        vec![make_bus(100, 1)],
        2,
        constant_productivity_models(3, 1.0),
        EvaporationModelSet::new(vec![EvaporationModel::None; 3]),
        vec![],
        vec![],
        vec![],
    );
    fx.stage.id = 1;
    fx.stage.block_mode = block_mode;
    fx.base.inflow_method = InflowNonNegativityMethod::Truncation;
    fx.base.diversion_upstream = HashMap::from([(EntityId(30), vec![0])]);
    fx.base.topology.column_order = vec![(HydroSys::new(1), 1)];
    fx.base.topology.per_stage_mask = vec![vec![1]];
    fx.base.topology.arc_arrival_density = HashMap::from([(0, vec![Some(vec![0.25, 0.75])])]);
    match block_mode {
        BlockMode::Parallel => {
            fx.base.topology.arc_stage_weights = HashMap::from([(0, vec![vec![0.6, 0.4]])]);
        }
        BlockMode::Chronological => {
            let spread = resolve_spread(250.0, 0, &[1488.0, 1488.0], Some(&[744.0, 744.0]));
            fx.base.topology.arc_spread_chrono = HashMap::from([(0, vec![Some(spread)])]);
        }
    }
    fx
}

#[test]
fn hydro_inflow_table_matches_the_resolver_for_every_hydro_and_block() {
    let bits = |pairs: &[(usize, f64)]| -> Vec<(usize, u64)> {
        pairs.iter().map(|&(i, c)| (i, c.to_bits())).collect()
    };
    for block_mode in [BlockMode::Parallel, BlockMode::Chronological] {
        let mut fx = inflow_term_fixture(block_mode);
        let ctx = fx.base.ctx();
        let layout = StageLayout::new(&ctx, &fx.stage, 0);
        let n_blks = layout.clock.n_blks();

        let table = HydroInflowTerms::build(&ctx, &layout, fx.stage.id, 0);

        for (h, hydro) in ctx.hydros.iter().enumerate() {
            for blk in 0..n_blks {
                let mut inflow = Vec::new();
                let columns = resolve_hydro_inflow(
                    hydro.id,
                    BlockIdx::new(blk),
                    fx.stage.id,
                    0,
                    &ctx,
                    &layout,
                    &mut inflow,
                );
                let slot = h * n_blks + blk;
                for (owner, terms) in [
                    ("built", &table),
                    ("stored", &layout.geometry.hydro_inflow_terms),
                ] {
                    let (slot_inflow, slot_columns) = terms.slot(slot);
                    let case = format!("{block_mode:?} {owner} hydro {h} block {blk}");
                    assert_eq!(bits(slot_inflow), bits(&inflow), "{case}: inflow");
                    assert_eq!(bits(slot_columns), bits(&columns), "{case}: columns");
                }
            }
        }

        let (down_inflow, down_columns) = table.slot(2 * n_blks);
        assert_eq!(down_inflow, [(2, 1.0), (1, 1.0)], "{block_mode:?}");
        let geometry = &layout.geometry;
        for col in [
            geometry.inflow_slack_col(HydroSys::new(1)),
            geometry.diversion_col(HydroSys::new(0), BlockIdx::new(0)),
            geometry.spillage_col(HydroSys::new(0), BlockIdx::new(0)),
            ctx.state.transit_buckets_in.start,
        ] {
            assert!(
                down_columns.iter().any(|&(c, _)| c == col),
                "{block_mode:?}: column {col} missing from {down_columns:?}"
            );
        }
    }
}

#[test]
fn hydro_inflow_table_of_a_stage_without_hydros_is_empty() {
    let mut fx = anticipated_fixture();
    let ctx = fx.base.ctx();
    let geometry = StageLayout::new(&ctx, &fx.stage, 0).geometry;

    let terms = &geometry.hydro_inflow_terms;
    assert_eq!(terms.inflow_offsets, [0]);
    assert_eq!(terms.column_offsets, [0]);

    let mut templates = StageTemplates::empty(1.0);
    templates.geometry_per_stage = vec![geometry];
    template_digest(&templates, ctx.state, ctx.time_value);
}

// ── Per-block storage boundary tests ──────────────────────────────────────
//
// A K=3 chronological build of `default_fixture`'s own hydro/thermal/line/bus
// set: `default_fixture`'s `Stage` is always parallel, whose interior stride
// is zero, so the interior-boundary family needs a genuinely chronological
// stage to reserve real columns — never a copied/overridden grid.

/// `default_fixture` with its `Stage` flipped to [`BlockMode::Chronological`]
/// after construction, so `StageLayout::new` reserves a real, non-empty
/// interior-boundary column family (`n_interior = n_blks - 1`) for the
/// per-block storage boundary tests below. `ctx.state` (storage/storage_in) is
/// block-mode-independent and unaffected.
fn chronological_default_fixture() -> ResolverFixture {
    let mut fx = default_fixture();
    fx.stage.block_mode = BlockMode::Chronological;
    fx
}

/// `VariableRef::HydroStorageInitial`/`HydroStorageFinal` resolve to the S⁰/
/// interior/Sᴷ boundary columns, each computed from the layout's own owners
/// (`ctx.state.storage_in`/`storage`, `layout.geometry.storage_internal_start`)
/// independently of `StorageBoundaryGrid::col` itself, so a regression in its
/// match arms fails this test, not just an identity of the owner with itself.
///
/// Seam B of the geometry cross-check guard — pairs with
/// `stage_geometry_block_storage_col_matches_layout` (Seam A, in
/// `super::super::template::tests`), each independently anchored
/// against its own hand-computed oracle rather than compared to each other.
#[test]
fn hydro_storage_boundary_resolves_each_boundary() {
    let mut fx = chronological_default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let storage_internal_start = layout.geometry.storage_internal_start;

    // Hydro EntityId(10) at pos 0; K = 3.
    let initial_0 = call(
        VariableRef::HydroStorageInitial {
            hydro_id: EntityId(10),
            block_id: Some(0),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        initial_0,
        vec![(ctx.state.storage_in.start + 0, 1.0)],
        "S⁰ = storage_in.start + 0"
    );

    let initial_1 = call(
        VariableRef::HydroStorageInitial {
            hydro_id: EntityId(10),
            block_id: Some(1),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        initial_1,
        vec![(storage_internal_start + 0, 1.0)],
        "S¹ = storage_internal_start + 0 (interior boundary)"
    );

    let final_2 = call(
        VariableRef::HydroStorageFinal {
            hydro_id: EntityId(10),
            block_id: Some(2),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        final_2,
        vec![(ctx.state.storage.start + 0, 1.0)],
        "S³ = Sᴷ = storage.start + 0 (K=3, last block)"
    );
}

/// `HydroStorageFinal{K-1}` resolves to the SAME column as `HydroStorage` (Sᴷ).
#[test]
fn hydro_storage_final_last_block_equals_hydro_storage() {
    let mut fx = chronological_default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let final_last = call(
        VariableRef::HydroStorageFinal {
            hydro_id: EntityId(10),
            block_id: Some(2),
        },
        0,
        &ctx,
        &layout,
    );
    let storage = call(
        VariableRef::HydroStorage {
            hydro_id: EntityId(10),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(final_last, storage);
    assert_eq!(final_last, vec![(ctx.state.storage.start + 0, 1.0)]);
}

/// A block's final boundary is the next block's initial: `Final{0}` and
/// `Initial{1}` both resolve to the interior column `S¹`.
#[test]
fn hydro_storage_final_shares_interior_column_with_next_initial() {
    let mut fx = chronological_default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);
    let storage_internal_start = layout.geometry.storage_internal_start;

    let final_0 = call(
        VariableRef::HydroStorageFinal {
            hydro_id: EntityId(10),
            block_id: Some(0),
        },
        0,
        &ctx,
        &layout,
    );
    let initial_1 = call(
        VariableRef::HydroStorageInitial {
            hydro_id: EntityId(10),
            block_id: Some(1),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(final_0, initial_1);
    assert_eq!(final_0, vec![(storage_internal_start + 0, 1.0)]);
}

/// `block_id = None` resolves to the fixed stage endpoint — `S⁰` for initial,
/// `Sᴷ` for final — independent of the caller's `block_idx`.
#[test]
fn hydro_storage_boundary_none_resolves_stage_endpoint() {
    let mut fx = chronological_default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    for blk in 0..3 {
        let initial = call(
            VariableRef::HydroStorageInitial {
                hydro_id: EntityId(10),
                block_id: None,
            },
            blk,
            &ctx,
            &layout,
        );
        assert_eq!(
            initial,
            vec![(
                layout.block_storage_col(HydroSys::new(0), Boundary::Incoming),
                1.0
            )]
        );

        let final_ = call(
            VariableRef::HydroStorageFinal {
                hydro_id: EntityId(10),
                block_id: None,
            },
            blk,
            &ctx,
            &layout,
        );
        assert_eq!(
            final_,
            vec![(
                layout.block_storage_col(HydroSys::new(0), Boundary::Outgoing),
                1.0
            )]
        );
    }
}

#[test]
fn hydro_storage_boundary_unknown_id_returns_empty() {
    let mut fx = chronological_default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    for var_ref in [
        VariableRef::HydroStorageInitial {
            hydro_id: EntityId(999),
            block_id: Some(1),
        },
        VariableRef::HydroStorageFinal {
            hydro_id: EntityId(999),
            block_id: None,
        },
    ] {
        let result = call(var_ref, 0, &ctx, &layout);
        assert!(result.is_empty(), "unknown id must resolve to empty vec");
    }
}

/// `HydroUsefulVolumeInitial`/`HydroUsefulVolumeFinal` resolve to the SAME
/// column as `HydroStorageInitial`/`HydroStorageFinal` (the `-V_lo` shift is a
/// bound-fold concern, not a resolution-time offset), and are block-independent
/// like their storage counterparts.
#[test]
fn hydro_useful_volume_boundary_matches_storage_boundary() {
    let mut fx = chronological_default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    for block_id in [None, Some(0), Some(1), Some(2)] {
        let useful_initial = call(
            VariableRef::HydroUsefulVolumeInitial {
                hydro_id: EntityId(10),
                block_id,
            },
            0,
            &ctx,
            &layout,
        );
        let storage_initial = call(
            VariableRef::HydroStorageInitial {
                hydro_id: EntityId(10),
                block_id,
            },
            0,
            &ctx,
            &layout,
        );
        assert_eq!(useful_initial, storage_initial);

        let useful_final = call(
            VariableRef::HydroUsefulVolumeFinal {
                hydro_id: EntityId(10),
                block_id,
            },
            0,
            &ctx,
            &layout,
        );
        let storage_final = call(
            VariableRef::HydroStorageFinal {
                hydro_id: EntityId(10),
                block_id,
            },
            0,
            &ctx,
            &layout,
        );
        assert_eq!(useful_final, storage_final);

        assert!(variable_ref_is_block_independent(
            &VariableRef::HydroUsefulVolumeInitial {
                hydro_id: EntityId(10),
                block_id,
            }
        ));
        assert!(variable_ref_is_block_independent(
            &VariableRef::HydroUsefulVolumeFinal {
                hydro_id: EntityId(10),
                block_id,
            }
        ));
    }
}

/// `resolve_hydro_storage_boundary` resolves both useful-volume boundary
/// variants at coefficient exactly `1.0` — the unit coefficient
/// `useful_volume_bound_shift` relies on when it folds `V_lo` without a
/// `* multiplier` factor.
#[test]
fn hydro_useful_volume_boundary_multiplier_is_exactly_one() {
    let mut fx = chronological_default_fixture();
    let ctx = fx.base.ctx();
    let layout = StageLayout::new(&ctx, &fx.stage, 0);

    let useful_initial = call(
        VariableRef::HydroUsefulVolumeInitial {
            hydro_id: EntityId(10),
            block_id: Some(0),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        useful_initial,
        vec![(ctx.state.storage_in.start + 0, 1.0)],
        "S⁰ = storage_in.start + 0"
    );

    let useful_final = call(
        VariableRef::HydroUsefulVolumeFinal {
            hydro_id: EntityId(10),
            block_id: Some(2),
        },
        0,
        &ctx,
        &layout,
    );
    assert_eq!(
        useful_final,
        vec![(ctx.state.storage.start + 0, 1.0)],
        "S³ = Sᴷ = storage.start + 0 (K=3, last block)"
    );
}
