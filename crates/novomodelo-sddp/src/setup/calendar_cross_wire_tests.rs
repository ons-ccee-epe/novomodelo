use std::collections::BTreeMap;

use chrono::TimeDelta;
use novomodelo_core::{
    AnticipatedConfig, Block, DeficitSegment, EntityId, PostStudyStage, PostStudyStages,
    PostStudyThermalBound, Stage, System, SystemBuilder, WaterBucketStages,
};
use novomodelo_stochastic::par::precompute::PrecomputedPar;

use super::{
    DeliveryStageDates, ResolvedStateLayout, build_extended_delivery_dates,
    resolve_state_and_topology,
};
use crate::bucket_topology::TransitBucketTopology;
use crate::lp::builder::{FactGroups, encode_time_value_facts};
use crate::lp::indexer::AnticipatedPlants;
use crate::test_support::builders::{self, BusSpec, StageSpec, ThermalSpec};
use crate::test_support::{geometry_hydro, ymd};
use crate::time_value::{DeliveryCalendar, TimeValue, WaterDeliveryBasis};

const STUDY_MONTHS: [(u32, f64); 6] = [
    (1, 744.0),
    (2, 696.0),
    (3, 744.0),
    (4, 720.0),
    (5, 744.0),
    (6, 720.0),
];
const POST_STUDY_MONTHS: [(u32, f64); 3] = [(7, 744.0), (8, 744.0), (9, 720.0)];
const THERMAL_ID: EntityId = EntityId(7);
const ARC_TRAVEL_HOURS: f64 = 2300.0;
const LEAD_TIME_HOURS: f64 = 1000.0;

fn water_stages(stage_hours: f64) -> Vec<PostStudyStage> {
    let n_stages = ((ARC_TRAVEL_HOURS + 744.0) / stage_hours).ceil() as i64;
    (0..n_stages)
        .map(|k| PostStudyStage {
            start_date: ymd(2024, 7, 1) + TimeDelta::days(k * (stage_hours / 24.0) as i64),
            duration_hours: stage_hours,
        })
        .collect()
}

fn system_with_post_study(n_post: usize, water_stage_hours: f64) -> System {
    let stages: Vec<Stage> = STUDY_MONTHS
        .iter()
        .enumerate()
        .map(|(index, &(month, duration_hours))| {
            builders::make_stage(
                index,
                StageSpec {
                    start_date: ymd(2024, month, 1),
                    end_date: ymd(2024, month + 1, 1),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();
    let post_study = PostStudyStages {
        thermal_stages: POST_STUDY_MONTHS[..n_post]
            .iter()
            .map(|&(month, duration_hours)| PostStudyStage {
                start_date: ymd(2024, month, 1),
                duration_hours,
            })
            .collect(),
        thermal_bounds: (0..n_post)
            .map(|post_study_stage_index| PostStudyThermalBound {
                thermal_id: THERMAL_ID,
                post_study_stage_index,
                cost_per_mwh: 50.0,
                min_mw: 0.0,
                max_mw: 500.0,
            })
            .collect(),
        water_bucket_stages: WaterBucketStages::Declared(water_stages(water_stage_hours)),
    };
    let mut upstream = geometry_hydro(1);
    upstream.downstream_id = Some(EntityId(0));
    upstream.travel_time_hours = Some(ARC_TRAVEL_HOURS);
    SystemBuilder::new()
        .buses(vec![builders::make_bus(
            EntityId(0),
            BusSpec {
                name: "B".to_string(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                ..BusSpec::default()
            },
        )])
        .hydros(vec![geometry_hydro(0), upstream])
        .thermals(vec![builders::make_thermal(
            THERMAL_ID,
            ThermalSpec {
                name: "T".to_string(),
                max_generation_mw: 500.0,
                cost_per_mwh: 50.0,
                anticipated_config: Some(AnticipatedConfig::LeadTime(LEAD_TIME_HOURS)),
                ..ThermalSpec::default()
            },
        )])
        .stages(stages)
        .post_study_stages(Some(post_study))
        .build()
        .expect("fixture system builds")
}

fn system_a() -> System {
    system_with_post_study(1, 720.0)
}

fn system_b() -> System {
    system_with_post_study(POST_STUDY_MONTHS.len(), 336.0)
}

fn resolve(
    system: &System,
    thermal: &DeliveryCalendar,
    water: &DeliveryCalendar,
) -> (TransitBucketTopology, ResolvedStateLayout) {
    resolve_state_and_topology(
        system,
        thermal,
        water,
        WaterDeliveryBasis::of(system),
        &PrecomputedPar::default(),
        None,
        false,
    )
    .expect("fixture resolves")
}

#[derive(Debug, PartialEq)]
struct ThermalFacts {
    time_value: FactGroups,
    n_delivery: usize,
    max_fanout: usize,
    delivery: Vec<DeliveryStageDates>,
}

fn thermal_facts(
    system: &System,
    thermal: &DeliveryCalendar,
    water: &DeliveryCalendar,
) -> ThermalFacts {
    let (_, layout) = resolve(system, thermal, water);
    let plants = AnticipatedPlants::build(system.thermals());
    let mut time_value = FactGroups::new();
    encode_time_value_facts(
        &TimeValue::from_system(system, &plants, thermal.clone()),
        &mut time_value,
    );
    ThermalFacts {
        time_value,
        n_delivery: layout.state.n_delivery(),
        max_fanout: layout.state.anticipated_resolution.max_fanout(),
        delivery: build_extended_delivery_dates(system, thermal),
    }
}

fn water_facts(topology: &TransitBucketTopology) -> String {
    format!(
        "{:?}{:?}{:?}{:?}{:?}",
        topology.column_order,
        topology.per_stage_mask,
        topology
            .arc_stage_weights
            .iter()
            .collect::<BTreeMap<_, _>>(),
        topology
            .arc_spread_chrono
            .iter()
            .collect::<BTreeMap<_, _>>(),
        topology
            .arc_arrival_density
            .iter()
            .collect::<BTreeMap<_, _>>(),
    )
}

#[test]
fn thermal_consumers_ignore_the_water_calendar() {
    let (a, b) = (system_a(), system_b());
    let thermal = DeliveryCalendar::thermal(&a);

    assert_eq!(
        thermal_facts(
            &a,
            &thermal,
            &DeliveryCalendar::water(&a, WaterDeliveryBasis::of(&a))
        ),
        thermal_facts(
            &a,
            &thermal,
            &DeliveryCalendar::water(&b, WaterDeliveryBasis::of(&b))
        ),
    );
}

#[test]
fn water_consumers_ignore_the_thermal_calendar() {
    let (a, b) = (system_a(), system_b());
    let (thermal_a, thermal_b) = (DeliveryCalendar::thermal(&a), DeliveryCalendar::thermal(&b));
    let (water_a, water_b) = (
        DeliveryCalendar::water(&a, WaterDeliveryBasis::of(&a)),
        DeliveryCalendar::water(&b, WaterDeliveryBasis::of(&b)),
    );

    assert_eq!(
        water_facts(&resolve(&a, &thermal_a, &water_b).0),
        water_facts(&resolve(&a, &thermal_b, &water_b).0),
    );
    assert_ne!(
        water_facts(&resolve(&a, &thermal_a, &water_a).0),
        water_facts(&resolve(&a, &thermal_a, &water_b).0),
    );
}

#[test]
fn thermal_consumers_follow_the_thermal_calendar() {
    let (a, b) = (system_a(), system_b());
    let water = DeliveryCalendar::water(&a, WaterDeliveryBasis::of(&a));

    let from_a = thermal_facts(&a, &DeliveryCalendar::thermal(&a), &water);
    let from_b = thermal_facts(&a, &DeliveryCalendar::thermal(&b), &water);

    assert!(from_b.n_delivery > from_a.n_delivery);
    assert_ne!(from_b.time_value, from_a.time_value);
    assert!(from_b.delivery.len() > from_a.delivery.len());
}
