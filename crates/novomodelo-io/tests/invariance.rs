//! Declaration-order invariance tests for `novomodelo_io::load_case`.
//!
//! `load_case` must produce bit-for-bit identical [`System`] values regardless
//! of entity declaration order: collections are stored in canonical
//! (operational_start_date, id) order, so any permutation of the entity arrays
//! and of the override rows must yield an equal result.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::doc_markdown
)]

mod helpers;

use novomodelo_core::{EntityId, System};
use novomodelo_io::load_case;
use serde_json::{Value, json};
use tempfile::TempDir;

// ── make_shuffled_multi_entity_case ───────────────────────────────────────────

/// Same logical data as [`helpers::make_multi_entity_case`], with entity arrays
/// reversed. Only buses and stages have >1 entity, so only those are
/// meaningfully reordered; lines, hydros, and thermals are single-entity no-ops.
fn make_shuffled_multi_entity_case(dir: &TempDir) {
    let root = dir.path();

    helpers::write_file(root, "config.json", helpers::VALID_CONFIG_JSON);
    helpers::write_file(root, "penalties.json", helpers::VALID_PENALTIES_JSON);

    // Stages deliberately reversed (id=1 before id=0) — do not "fix" to canonical order.
    helpers::write_file(
        root,
        "stages.json",
        r#"{
    "policy_graph": {
        "type": "finite_horizon",
        "annual_discount_rate": 0.06,
        "transitions": [
            { "source_id": 0, "target_id": 1, "probability": 1.0 }
        ]
    },
    "stages": [
        {
            "id": 1,
            "start_date": "2024-02-01",
            "end_date": "2024-03-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 672.0 }],
            "num_openings": 10
        },
        {
            "id": 0,
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 744.0 }],
            "num_openings": 10
        }
    ]
}"#,
    );

    helpers::write_file(
        root,
        "initial_conditions.json",
        helpers::VALID_INITIAL_CONDITIONS_JSON,
    );

    // Buses deliberately reversed (id=2 first) — do not "fix" to canonical order.
    helpers::write_file(
        root,
        "system/buses.json",
        r#"{
    "buses": [
        { "id": 2, "name": "BUS_S", "operational_start_date": "2024-01-01" },
        { "id": 1, "name": "BUS_SE", "operational_start_date": "2024-01-01" }
    ]
}"#,
    );

    helpers::write_file(
        root,
        "system/lines.json",
        r#"{
    "lines": [
        {
            "id": 1,
            "name": "SE-S",
            "operational_start_date": "2024-01-01",
            "source_bus_id": 1,
            "target_bus_id": 2,
            "capacity": { "direct_mw": 2000.0, "reverse_mw": 1500.0 }
        }
    ]
}"#,
    );

    helpers::write_file(
        root,
        "system/hydros.json",
        r#"{
    "hydros": [
        {
            "id": 1,
            "name": "HYDRO_1",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
                "model": "constant_productivity",
                "min_turbined_m3s": 0.0,
                "max_turbined_m3s": 200.0,
                "min_generation_mw": 0.0,
                "max_generation_mw": 200.0
            },
            "unit_groups": [
                {
                    "id": 0,
                    "name": "HYDRO_1",
                    "bus_id": 1,
                    "min_generation_mw": 0.0,
                    "max_generation_mw": 200.0,
                    "min_turbined_m3s": 0.0,
                    "max_turbined_m3s": 200.0
                }
            ]
        }
    ]
}"#,
    );

    helpers::write_file(
        root,
        "system/thermals.json",
        r#"{
    "thermals": [
        {
            "id": 1,
            "name": "THERMAL_1",
            "operational_start_date": "2024-01-01",
            "bus_id": 2,
            "cost_per_mwh": 80.0,
            "generation": { "min_mw": 0.0, "max_mw": 300.0 }
        }
    ]
}"#,
    );

    helpers::write_file(
        root,
        "system/hydro_production_models.json",
        r#"{
    "production_models": [
        {
            "hydro_id": 1,
            "selection_mode": "stage_ranges",
            "stage_ranges": [
                {
                    "start_stage_id": 0,
                    "end_stage_id": null,
                    "model": "constant_productivity",
                    "productivity_mw_per_m3s": 0.9
                }
            ]
        }
    ]
}"#,
    );
}

// ── test_bus_ordering_invariance ──────────────────────────────────────────────

fn load_canonical_and_shuffled() -> (System, System) {
    let canonical_dir = TempDir::new().unwrap();
    helpers::make_multi_entity_case(&canonical_dir);

    let shuffled_dir = TempDir::new().unwrap();
    make_shuffled_multi_entity_case(&shuffled_dir);

    let canonical = load_case(canonical_dir.path())
        .unwrap_or_else(|e| panic!("canonical case should load successfully, got: {e}"));

    let shuffled = load_case(shuffled_dir.path())
        .unwrap_or_else(|e| panic!("shuffled case should load successfully, got: {e}"));

    (canonical, shuffled)
}

#[test]
fn test_bus_ordering_invariance() {
    let (canonical, shuffled) = load_canonical_and_shuffled();

    assert_eq!(
        canonical.n_buses(),
        shuffled.n_buses(),
        "bus count must match between canonical and shuffled cases"
    );

    let canonical_bus1 = canonical
        .bus(EntityId(1))
        .unwrap_or_else(|| panic!("bus id=1 must exist in canonical case"));
    let shuffled_bus1 = shuffled
        .bus(EntityId(1))
        .unwrap_or_else(|| panic!("bus id=1 must exist in shuffled case"));

    assert_eq!(
        canonical_bus1.name, shuffled_bus1.name,
        "bus id=1 name must be identical in canonical and shuffled cases"
    );

    let canonical_bus2 = canonical
        .bus(EntityId(2))
        .unwrap_or_else(|| panic!("bus id=2 must exist in canonical case"));
    let shuffled_bus2 = shuffled
        .bus(EntityId(2))
        .unwrap_or_else(|| panic!("bus id=2 must exist in shuffled case"));

    assert_eq!(
        canonical_bus2.name, shuffled_bus2.name,
        "bus id=2 name must be identical in canonical and shuffled cases"
    );

    assert_eq!(
        canonical, shuffled,
        "Systems from canonical and shuffled bus orderings must be equal"
    );
}

// ── test_stage_ordering_invariance ────────────────────────────────────────────

#[test]
fn test_stage_ordering_invariance() {
    let (canonical, shuffled) = load_canonical_and_shuffled();

    assert_eq!(
        canonical.n_stages(),
        shuffled.n_stages(),
        "stage count must match between canonical and shuffled cases"
    );

    let canonical_first = canonical
        .stages()
        .first()
        .unwrap_or_else(|| panic!("canonical case must have at least one stage"));
    let shuffled_first = shuffled
        .stages()
        .first()
        .unwrap_or_else(|| panic!("shuffled case must have at least one stage"));

    assert_eq!(
        canonical_first.id, 0,
        "canonical case: stages must be sorted so stages[0].id == 0"
    );
    assert_eq!(
        shuffled_first.id, 0,
        "shuffled case: stages must be sorted so stages[0].id == 0 even when declared in reversed order"
    );

    assert_eq!(
        canonical_first.id, shuffled_first.id,
        "first stage id must be the same in both canonical and shuffled cases"
    );
}

// ── test_full_case_ordering_invariance ────────────────────────────────────────

#[test]
fn test_full_case_ordering_invariance() {
    let (canonical, shuffled) = load_canonical_and_shuffled();

    assert_eq!(
        canonical, shuffled,
        "Systems built from canonical and fully-shuffled input must be structurally equal"
    );

    let canonical_bus1 = canonical
        .bus(EntityId(1))
        .unwrap_or_else(|| panic!("bus id=1 must exist in canonical case"));
    let shuffled_bus1 = shuffled
        .bus(EntityId(1))
        .unwrap_or_else(|| panic!("bus id=1 must exist in shuffled case"));

    assert_eq!(
        canonical_bus1.name, shuffled_bus1.name,
        "bus(EntityId(1)).name must be identical regardless of declaration order"
    );

    assert_eq!(
        canonical.n_hydros(),
        shuffled.n_hydros(),
        "hydro count must match between canonical and shuffled cases"
    );
    assert_eq!(
        canonical.n_stages(),
        shuffled.n_stages(),
        "stage count must match between canonical and shuffled cases"
    );
}

mod permuted_declaration {
    use std::path::Path;
    use std::sync::Arc;

    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use novomodelo_core::{DeficitDepthOverride, EntityId, System};
    use novomodelo_io::constraints::BusDeficitOverrideRow;
    use novomodelo_io::load_case;
    use parquet::arrow::ArrowWriter;
    use proptest::prelude::*;
    use tempfile::TempDir;

    use super::helpers;

    const DECLARED: [(i32, &str); 3] = [(1, "2030-01-01"), (2, "2020-01-01"), (3, "2020-01-01")];
    const CANONICAL_IDS: [i32; 3] = [2, 3, 1];

    /// Bus `id` carries `id` deficit segments, so the counts follow neither the
    /// declaration order nor the canonical one.
    fn bus(id: i32, date: &str) -> String {
        let segments: Vec<String> = (0..id)
            .map(|seg| {
                let depth = if seg == id - 1 {
                    "null".to_string()
                } else {
                    format!("{}.0", 100 * (seg + 1))
                };
                format!(
                    r#"{{ "depth_mw": {depth}, "cost": {}.0 }}"#,
                    1000 * (seg + 1)
                )
            })
            .collect();
        format!(
            r#"{{ "id": {id}, "name": "BUS_{id}", "operational_start_date": "{date}", "deficit_segments": [{}] }}"#,
            segments.join(",")
        )
    }
    fn line(id: i32, date: &str) -> String {
        let to = id % 3 + 1;
        format!(
            r#"{{ "id": {id}, "name": "LINE_{id}", "operational_start_date": "{date}", "source_bus_id": {id}, "target_bus_id": {to}, "capacity": {{ "direct_mw": 100{id}.0, "reverse_mw": 90{id}.0 }} }}"#
        )
    }
    fn hydro(id: i32, date: &str) -> String {
        format!(
            r#"{{ "id": {id}, "name": "HYDRO_{id}", "operational_start_date": "{date}", "downstream_id": null,
            "reservoir": {{ "min_storage_hm3": 0.0, "max_storage_hm3": 100{id}.0 }},
            "outflow": {{ "min_outflow_m3s": 0.0, "max_outflow_m3s": null }},
            "generation": {{ "model": "constant_productivity", "min_turbined_m3s": 0.0, "max_turbined_m3s": 100{id}.0, "min_generation_mw": 0.0, "max_generation_mw": 100{id}.0 }},
            "unit_groups": [{{ "id": 0, "name": "HYDRO_{id}", "bus_id": 1, "min_generation_mw": 0.0, "max_generation_mw": 100{id}.0, "min_turbined_m3s": 0.0, "max_turbined_m3s": 100{id}.0 }}] }}"#
        )
    }
    fn thermal(id: i32, date: &str) -> String {
        format!(
            r#"{{ "id": {id}, "name": "THERMAL_{id}", "operational_start_date": "{date}", "bus_id": 1, "cost_per_mwh": 8{id}.0, "generation": {{ "min_mw": 0.0, "max_mw": 100{id}.0 }} }}"#
        )
    }
    fn pumping(id: i32, date: &str) -> String {
        format!(
            r#"{{ "id": {id}, "name": "PUMP_{id}", "operational_start_date": "{date}", "bus_id": 1, "source_hydro_id": 1, "destination_hydro_id": 2, "consumption_mw_per_m3s": 0.5, "flow": {{ "min_m3s": 0.0, "max_m3s": 100{id}.0 }} }}"#
        )
    }
    fn contract(id: i32, date: &str) -> String {
        format!(
            r#"{{ "id": {id}, "name": "CONTRACT_{id}", "operational_start_date": "{date}", "bus_id": 1, "type": "import", "price_per_mwh": 5{id}.0, "limits": {{ "min_mw": 0.0, "max_mw": 100{id}.0 }} }}"#
        )
    }
    fn ncs(id: i32, date: &str) -> String {
        format!(
            r#"{{ "id": {id}, "name": "NCS_{id}", "operational_start_date": "{date}", "bus_id": 1, "max_generation_mw": 100{id}.0 }}"#
        )
    }

    struct Collection {
        file: &'static str,
        array_key: &'static str,
        entity: fn(i32, &str) -> String,
        override_file: &'static str,
        id_column: &'static str,
        value_column: &'static str,
    }

    const COLLECTIONS: [Collection; 7] = [
        Collection {
            file: "system/buses.json",
            array_key: "buses",
            entity: bus,
            override_file: "constraints/penalty_overrides_bus.parquet",
            id_column: "bus_id",
            value_column: "excess_cost",
        },
        Collection {
            file: "system/lines.json",
            array_key: "lines",
            entity: line,
            override_file: "constraints/line_bounds.parquet",
            id_column: "line_id",
            value_column: "direct_mw",
        },
        Collection {
            file: "system/hydros.json",
            array_key: "hydros",
            entity: hydro,
            override_file: "constraints/hydro_bounds.parquet",
            id_column: "hydro_id",
            value_column: "max_turbined_m3s",
        },
        Collection {
            file: "system/thermals.json",
            array_key: "thermals",
            entity: thermal,
            override_file: "constraints/thermal_bounds.parquet",
            id_column: "thermal_id",
            value_column: "max_generation_mw",
        },
        Collection {
            file: "system/pumping_stations.json",
            array_key: "pumping_stations",
            entity: pumping,
            override_file: "constraints/pumping_bounds.parquet",
            id_column: "pumping_station_id",
            value_column: "max_m3s",
        },
        Collection {
            file: "system/energy_contracts.json",
            array_key: "contracts",
            entity: contract,
            override_file: "constraints/contract_bounds.parquet",
            id_column: "contract_id",
            value_column: "max_mw",
        },
        Collection {
            file: "system/non_controllable_sources.json",
            array_key: "non_controllable_sources",
            entity: ncs,
            override_file: "constraints/ncs_bounds.parquet",
            id_column: "ncs_id",
            value_column: "available_generation_mw",
        },
    ];

    /// (entity id, stage id, value): two stages per entity, value unique per row.
    fn override_rows() -> Vec<(i32, i32, f64)> {
        let mut rows = Vec::new();
        for (id, _) in DECLARED {
            for stage in 0..2 {
                rows.push((id, stage, f64::from(500 + 10 * id + stage)));
            }
        }
        rows
    }

    /// Per bus, a stage-wide key at stage 0 and a block-0 key at stage 1, each over
    /// the bus's whole curve with the last depth unbounded and every other depth unique.
    fn deficit_rows() -> Vec<BusDeficitOverrideRow> {
        let mut rows = Vec::new();
        for (id, _) in DECLARED {
            for (stage_id, block_id) in [(0, None), (1, Some(0))] {
                for segment_index in 0..id {
                    rows.push(BusDeficitOverrideRow {
                        bus_id: EntityId::from(id),
                        stage_id,
                        block_id,
                        segment_index,
                        depth_mw: (segment_index < id - 1)
                            .then(|| f64::from(2000 + 100 * id + 10 * stage_id + segment_index)),
                    });
                }
            }
        }
        rows
    }

    fn write_override(root: &Path, c: &Collection, rows: &[(i32, i32, f64)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(c.id_column, DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new(c.value_column, DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let file = std::fs::File::create(root.join(c.override_file)).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn load_permuted(orders: &[(Vec<usize>, Vec<usize>)], deficit_order: &[usize]) -> System {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        helpers::make_multi_entity_case(&dir);
        let pm: Vec<String> = DECLARED.iter().map(|(id, _)| format!(r#"{{ "hydro_id": {id}, "selection_mode": "stage_ranges", "stage_ranges": [{{ "start_stage_id": 0, "end_stage_id": null, "model": "constant_productivity", "productivity_mw_per_m3s": 0.9 }}] }}"#)).collect();
        helpers::write_file(
            root,
            "system/hydro_production_models.json",
            &format!(r#"{{ "production_models": [{}] }}"#, pm.join(",")),
        );
        std::fs::create_dir_all(root.join("constraints")).unwrap();
        let rows = override_rows();
        for (c, (entity_order, row_order)) in COLLECTIONS.iter().zip(orders) {
            let entities: Vec<String> = entity_order
                .iter()
                .map(|&i| (c.entity)(DECLARED[i].0, DECLARED[i].1))
                .collect();
            helpers::write_file(
                root,
                c.file,
                &format!(r#"{{ "{}": [{}] }}"#, c.array_key, entities.join(",")),
            );
            let permuted: Vec<_> = row_order.iter().map(|&i| rows[i]).collect();
            write_override(root, c, &permuted);
        }
        let deficit = deficit_rows();
        let permuted: Vec<_> = deficit_order.iter().map(|&i| deficit[i].clone()).collect();
        helpers::write_bus_deficit_override_parquet(root, &permuted);
        load_case(root).unwrap_or_else(|e| panic!("permuted deck must load: {e}"))
    }

    fn declared_orders() -> Vec<(Vec<usize>, Vec<usize>)> {
        (0..7)
            .map(|_| ((0..3).collect(), (0..6).collect()))
            .collect()
    }

    fn declared_deficit_order() -> Vec<usize> {
        (0..deficit_rows().len()).collect()
    }

    fn orders() -> impl Strategy<Value = (Vec<usize>, Vec<usize>)> {
        (
            Just((0..3).collect::<Vec<usize>>()).prop_shuffle(),
            Just((0..6).collect::<Vec<usize>>()).prop_shuffle(),
        )
    }

    fn deficit_order() -> impl Strategy<Value = Vec<usize>> {
        Just(declared_deficit_order()).prop_shuffle()
    }

    fn ids<T>(items: &[T], id: fn(&T) -> i32) -> Vec<i32> {
        items.iter().map(id).collect()
    }

    #[test]
    fn declared_deck_loads_in_canonical_order() {
        let system = load_permuted(&declared_orders(), &declared_deficit_order());
        assert_eq!(ids(system.buses(), |e| e.id.0), CANONICAL_IDS);
        assert_eq!(ids(system.lines(), |e| e.id.0), CANONICAL_IDS);
        assert_eq!(ids(system.hydros(), |e| e.id.0), CANONICAL_IDS);
        assert_eq!(ids(system.thermals(), |e| e.id.0), CANONICAL_IDS);
        assert_eq!(ids(system.pumping_stations(), |e| e.id.0), CANONICAL_IDS);
        assert_eq!(ids(system.contracts(), |e| e.id.0), CANONICAL_IDS);
        assert_eq!(
            ids(system.non_controllable_sources(), |e| e.id.0),
            CANONICAL_IDS
        );

        let thermal_2_stage_0 = system.bounds().thermal_block_base(0, 0).max_generation_mw;
        assert!(
            (thermal_2_stage_0 - 520.0).abs() < 1e-12,
            "thermal 2, stage 0: {thermal_2_stage_0}"
        );
        let bus_1_stage_1 = system.penalties().bus_penalties(2, 1).excess_cost;
        assert!(
            (bus_1_stage_1 - 511.0).abs() < 1e-12,
            "bus 1, stage 1: {bus_1_stage_1}"
        );
        let ncs_3_stage_1 = system.resolved_ncs_bounds().available_generation(1, 1);
        assert!(
            (ncs_3_stage_1 - 531.0).abs() < 1e-12,
            "ncs 3, stage 1: {ncs_3_stage_1}"
        );

        let depth = |bus, stage, seg| {
            system
                .penalties()
                .bus_deficit_depth_at_block(bus, stage, 0, seg)
        };
        assert_eq!(
            depth(0, 0, 0),
            DeficitDepthOverride::Capped(2200.0),
            "bus 2, stage 0"
        );
        assert_eq!(
            depth(0, 1, 0),
            DeficitDepthOverride::Capped(2210.0),
            "bus 2, stage 1"
        );
        assert_eq!(
            depth(0, 0, 1),
            DeficitDepthOverride::Unbounded,
            "bus 2, last segment"
        );
        assert_eq!(
            depth(1, 0, 0),
            DeficitDepthOverride::Capped(2300.0),
            "bus 3, stage 0"
        );
        assert_eq!(
            depth(1, 1, 1),
            DeficitDepthOverride::Capped(2311.0),
            "bus 3, stage 1"
        );
        assert_eq!(
            depth(1, 1, 2),
            DeficitDepthOverride::Unbounded,
            "bus 3, last segment"
        );
        assert_eq!(
            depth(2, 0, 0),
            DeficitDepthOverride::Unbounded,
            "bus 1, only segment"
        );
        assert_eq!(
            depth(2, 1, 0),
            DeficitDepthOverride::Unbounded,
            "bus 1, only segment"
        );
    }

    #[test]
    fn load_case_ignores_entity_and_override_row_declaration_order() {
        let reference = load_permuted(&declared_orders(), &declared_deficit_order());
        proptest!(ProptestConfig::with_cases(32), |(
            buses in orders(), lines in orders(), hydros in orders(), thermals in orders(),
            pumping in orders(), contracts in orders(), ncs in orders(), deficit in deficit_order(),
        )| {
            let permuted = load_permuted(
                &[buses, lines, hydros, thermals, pumping, contracts, ncs],
                &deficit,
            );
            prop_assert_eq!(&permuted, &reference);
        });
    }
}

// ── boundary_conditions_ordering_invariance ───────────────────────────────────

const STUDY_STAGES_JSON: &str = r#""policy_graph": {
        "type": "finite_horizon",
        "annual_discount_rate": 0.06,
        "transitions": [
            { "source_id": 0, "target_id": 1, "probability": 1.0 }
        ]
    },
    "stages": [
        {
            "id": 0,
            "start_date": "2024-01-01",
            "end_date": "2024-02-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 744.0 }],
            "num_openings": 10
        },
        {
            "id": 1,
            "start_date": "2024-02-01",
            "end_date": "2024-03-01",
            "blocks": [{ "id": 0, "name": "FLAT", "hours": 696.0 }],
            "num_openings": 10
        }
    ]"#;

const POST_STUDY_LISTS_CANONICAL: &str = r#""post_study_thermal_stages": [
        { "id": 2, "start_date": "2024-03-01", "end_date": "2024-03-08" },
        { "id": 3, "start_date": "2024-03-08", "end_date": "2024-03-15" }
    ],
    "post_study_water_stages": [
        { "id": 10, "start_date": "2024-03-01", "end_date": "2024-03-08" },
        { "id": 11, "start_date": "2024-03-08", "end_date": "2024-03-15" }
    ]"#;

// Every array reversed — do not "fix" to canonical order. The thermal ids keep
// their start-date pairing (2 = 2024-03-01, 3 = 2024-03-08).
const POST_STUDY_LISTS_REVERSED: &str = r#""post_study_thermal_stages": [
        { "id": 3, "start_date": "2024-03-08", "end_date": "2024-03-15" },
        { "id": 2, "start_date": "2024-03-01", "end_date": "2024-03-08" }
    ],
    "post_study_water_stages": [
        { "id": 11, "start_date": "2024-03-08", "end_date": "2024-03-15" },
        { "id": 10, "start_date": "2024-03-01", "end_date": "2024-03-08" }
    ]"#;

const BOUNDARY_CONDITIONS_CANONICAL: &str = r#"{
    "hydros": [
        {
            "hydro_id": 1,
            "storage_hm3": 500.0,
            "recent_inflows": [
                { "start_date": "2023-12-15", "end_date": "2023-12-25", "value_m3s": 11.0 },
                { "start_date": "2023-12-25", "end_date": "2024-01-01", "value_m3s": 12.0 }
            ],
            "past_defluences": [
                { "start_date": "2023-11-01", "end_date": "2023-12-01", "value_m3s": 21.0 },
                { "start_date": "2023-12-01", "end_date": "2024-01-01", "value_m3s": 22.0 }
            ]
        },
        {
            "hydro_id": 2,
            "storage_hm3": 250.0,
            "recent_inflows": [
                { "start_date": "2023-12-15", "end_date": "2023-12-25", "value_m3s": 31.0 },
                { "start_date": "2023-12-25", "end_date": "2024-01-01", "value_m3s": 32.0 }
            ],
            "past_defluences": [
                { "start_date": "2023-11-01", "end_date": "2023-12-01", "value_m3s": 41.0 },
                { "start_date": "2023-12-01", "end_date": "2024-01-01", "value_m3s": 42.0 }
            ]
        }
    ],
    "thermals": [
        {
            "thermal_id": 1,
            "commitments": [
                { "start_date": "2024-01-01", "end_date": "2024-02-01", "value_mw": 10.0 },
                { "start_date": "2024-02-01", "end_date": "2024-03-01", "value_mw": 20.0 }
            ],
            "post_study_bounds": [
                { "stage_id": 2, "cost_per_mwh": 210.0, "min_mw": 0.0, "max_mw": 250.0 },
                { "stage_id": 3, "cost_per_mwh": 220.0, "min_mw": 0.0, "max_mw": 260.0 }
            ]
        },
        {
            "thermal_id": 2,
            "commitments": [
                { "start_date": "2024-01-01", "end_date": "2024-02-01", "value_mw": 30.0 },
                { "start_date": "2024-02-01", "end_date": "2024-03-01", "value_mw": 40.0 }
            ],
            "post_study_bounds": [
                { "stage_id": 2, "cost_per_mwh": 230.0, "min_mw": 0.0, "max_mw": 270.0 },
                { "stage_id": 3, "cost_per_mwh": 240.0, "min_mw": 0.0, "max_mw": 280.0 }
            ]
        }
    ]
}"#;

// Every array reversed at every nesting level — do not "fix" to canonical order.
const BOUNDARY_CONDITIONS_REVERSED: &str = r#"{
    "thermals": [
        {
            "thermal_id": 2,
            "post_study_bounds": [
                { "stage_id": 3, "cost_per_mwh": 240.0, "min_mw": 0.0, "max_mw": 280.0 },
                { "stage_id": 2, "cost_per_mwh": 230.0, "min_mw": 0.0, "max_mw": 270.0 }
            ],
            "commitments": [
                { "start_date": "2024-02-01", "end_date": "2024-03-01", "value_mw": 40.0 },
                { "start_date": "2024-01-01", "end_date": "2024-02-01", "value_mw": 30.0 }
            ]
        },
        {
            "thermal_id": 1,
            "post_study_bounds": [
                { "stage_id": 3, "cost_per_mwh": 220.0, "min_mw": 0.0, "max_mw": 260.0 },
                { "stage_id": 2, "cost_per_mwh": 210.0, "min_mw": 0.0, "max_mw": 250.0 }
            ],
            "commitments": [
                { "start_date": "2024-02-01", "end_date": "2024-03-01", "value_mw": 20.0 },
                { "start_date": "2024-01-01", "end_date": "2024-02-01", "value_mw": 10.0 }
            ]
        }
    ],
    "hydros": [
        {
            "hydro_id": 2,
            "past_defluences": [
                { "start_date": "2023-12-01", "end_date": "2024-01-01", "value_m3s": 42.0 },
                { "start_date": "2023-11-01", "end_date": "2023-12-01", "value_m3s": 41.0 }
            ],
            "recent_inflows": [
                { "start_date": "2023-12-25", "end_date": "2024-01-01", "value_m3s": 32.0 },
                { "start_date": "2023-12-15", "end_date": "2023-12-25", "value_m3s": 31.0 }
            ],
            "storage_hm3": 250.0
        },
        {
            "hydro_id": 1,
            "past_defluences": [
                { "start_date": "2023-12-01", "end_date": "2024-01-01", "value_m3s": 22.0 },
                { "start_date": "2023-11-01", "end_date": "2023-12-01", "value_m3s": 21.0 }
            ],
            "recent_inflows": [
                { "start_date": "2023-12-25", "end_date": "2024-01-01", "value_m3s": 12.0 },
                { "start_date": "2023-12-15", "end_date": "2023-12-25", "value_m3s": 11.0 }
            ],
            "storage_hm3": 500.0
        }
    ]
}"#;

fn hydro_json(id: i32) -> Value {
    json!({
        "id": id,
        "name": format!("HYDRO_{id}"),
        "operational_start_date": "2024-01-01",
        "downstream_id": null,
        "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
        "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
        "generation": {
            "model": "constant_productivity",
            "min_turbined_m3s": 0.0,
            "max_turbined_m3s": 200.0,
            "min_generation_mw": 0.0,
            "max_generation_mw": 200.0
        },
        "unit_groups": [{
            "id": 0,
            "name": format!("HYDRO_{id}"),
            "bus_id": 1,
            "min_generation_mw": 0.0,
            "max_generation_mw": 200.0,
            "min_turbined_m3s": 0.0,
            "max_turbined_m3s": 200.0
        }]
    })
}

fn production_model_json(hydro_id: i32) -> Value {
    json!({
        "hydro_id": hydro_id,
        "selection_mode": "stage_ranges",
        "stage_ranges": [{
            "start_stage_id": 0,
            "end_stage_id": null,
            "model": "constant_productivity",
            "productivity_mw_per_m3s": 0.9
        }]
    })
}

fn anticipated_thermal_json(id: i32) -> Value {
    json!({
        "id": id,
        "name": format!("THERMAL_{id}"),
        "operational_start_date": "2024-01-01",
        "bus_id": 2,
        "cost_per_mwh": 80.0,
        "generation": { "min_mw": 0.0, "max_mw": 300.0 },
        "anticipated_config": { "lead_stages": 2 }
    })
}

/// Two hydros and two anticipated thermals (lead 2 reaches both post-study
/// thermal stages), with the boundary data supplied by `boundary_conditions.json`.
fn write_boundary_case(dir: &TempDir, post_study_lists: &str, boundary_conditions: &str) {
    helpers::make_multi_entity_case(dir);
    let root = dir.path();

    std::fs::remove_file(root.join("initial_conditions.json")).unwrap();
    helpers::write_file(
        root,
        "system/hydros.json",
        &json!({ "hydros": [hydro_json(1), hydro_json(2)] }).to_string(),
    );
    helpers::write_file(
        root,
        "system/hydro_production_models.json",
        &json!({ "production_models": [production_model_json(1), production_model_json(2)] })
            .to_string(),
    );
    helpers::write_file(
        root,
        "system/thermals.json",
        &json!({ "thermals": [anticipated_thermal_json(1), anticipated_thermal_json(2)] })
            .to_string(),
    );
    helpers::write_file(
        root,
        "stages.json",
        &format!("{{ {STUDY_STAGES_JSON},\n{post_study_lists} }}"),
    );
    helpers::write_file(root, "boundary_conditions.json", boundary_conditions);
}

#[test]
fn boundary_conditions_ordering_invariance() {
    let canonical_dir = TempDir::new().unwrap();
    write_boundary_case(
        &canonical_dir,
        POST_STUDY_LISTS_CANONICAL,
        BOUNDARY_CONDITIONS_CANONICAL,
    );
    let reversed_dir = TempDir::new().unwrap();
    write_boundary_case(
        &reversed_dir,
        POST_STUDY_LISTS_REVERSED,
        BOUNDARY_CONDITIONS_REVERSED,
    );

    let canonical = load_case(canonical_dir.path())
        .unwrap_or_else(|e| panic!("canonical case should load successfully, got: {e}"));
    let reversed = load_case(reversed_dir.path())
        .unwrap_or_else(|e| panic!("reversed case should load successfully, got: {e}"));

    let initial_conditions = canonical.initial_conditions();
    let post_study = canonical
        .post_study_stages()
        .unwrap_or_else(|| panic!("canonical case declares post-study calendars"));
    assert_eq!(
        (
            initial_conditions.storage.len(),
            initial_conditions.recent_observations.len(),
            initial_conditions.past_defluences.len(),
            initial_conditions.past_anticipated_commitments.len(),
            post_study.thermal_stages.len(),
            post_study.thermal_bounds.len(),
        ),
        (2, 4, 4, 4, 2, 4),
        "the case must exercise every boundary list, or the comparison below is vacuous"
    );

    assert_eq!(
        canonical.initial_conditions(),
        reversed.initial_conditions(),
        "initial conditions must not depend on boundary_conditions.json declaration order"
    );
    assert_eq!(
        canonical.post_study_stages(),
        reversed.post_study_stages(),
        "post-study stages must not depend on declaration order"
    );
    assert_eq!(
        canonical, reversed,
        "Systems built from canonical and fully-reversed boundary input must be equal"
    );
}
