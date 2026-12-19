//! Canonical little-endian byte encoding of the stage-LP builder's facts,
//! exhaustively destructured so an added field cannot escape the digest.

use std::collections::BTreeMap;
use std::ops::Range;

use novomodelo_core::{BlockMode, EntityId, PenaltyBasis, PostStudyThermalBound, SlackConfig};
use novomodelo_solver::StageTemplate;
use novomodelo_stochastic::{FNV1A_OFFSET, fnv1a_fold};

use crate::lp::builder::generic_constraints::HydroInflowTerms;
use crate::lp::builder::layout::{OperViolationRanges, PerSolveRow};
use crate::lp::builder::{GenericConstraintRowEntry, SparseRowEntities, StageGeometry, StateBox};
use crate::lp::indexer::{
    BlockRowFamily, EvaporationIndices, HydroSys, StateSpace, StorageBoundaryGrid,
};
use crate::time_value::TimeValue;

use super::StageTemplates;

pub(crate) type FactGroups = BTreeMap<&'static str, Vec<u8>>;

fn group<'g>(groups: &'g mut FactGroups, key: &'static str) -> &'g mut Vec<u8> {
    groups.entry(key).or_default()
}

fn put_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn put_usize(buf: &mut Vec<u8>, value: usize) {
    put_u64(buf, value as u64);
}

fn put_i32(buf: &mut Vec<u8>, value: i32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn put_f64(buf: &mut Vec<u8>, value: f64) {
    put_u64(buf, value.to_bits());
}

fn put_i32_slice(buf: &mut Vec<u8>, values: &[i32]) {
    put_usize(buf, values.len());
    for &v in values {
        put_i32(buf, v);
    }
}

fn put_f64_slice(buf: &mut Vec<u8>, values: &[f64]) {
    put_usize(buf, values.len());
    for &v in values {
        put_f64(buf, v);
    }
}

fn put_usize_slice(buf: &mut Vec<u8>, values: &[usize]) {
    put_usize(buf, values.len());
    for &v in values {
        put_usize(buf, v);
    }
}

fn put_bool(buf: &mut Vec<u8>, value: bool) {
    buf.push(u8::from(value));
}

fn put_option_f64(buf: &mut Vec<u8>, value: Option<f64>) {
    match value {
        Some(v) => {
            buf.push(1);
            put_f64(buf, v);
        }
        None => buf.push(0),
    }
}

fn put_option_usize(buf: &mut Vec<u8>, value: Option<usize>) {
    match value {
        Some(v) => {
            buf.push(1);
            put_usize(buf, v);
        }
        None => buf.push(0),
    }
}

fn put_range(buf: &mut Vec<u8>, range: &Range<usize>) {
    put_usize(buf, range.start);
    put_usize(buf, range.end);
}

fn put_block_row_family(buf: &mut Vec<u8>, family: BlockRowFamily) {
    let (start, end, per_block) = family.canonical_fields();
    put_usize(buf, start);
    put_usize(buf, end);
    put_bool(buf, per_block);
}

/// Group keys [`encode_lp_facts`] writes, guaranteed present even for zero
/// stages — the fixed key set [`encode_stage_templates_facts`]'s contract
/// depends on.
const LP_FACT_GROUP_KEYS: [&str; 7] = [
    "lp.dims",
    "lp.sparsity",
    "lp.values",
    "lp.col_bounds",
    "lp.row_bounds",
    "lp.objective",
    "lp.scaling",
];

pub(crate) fn encode_lp_facts(templates: &[StageTemplate], groups: &mut FactGroups) {
    for key in LP_FACT_GROUP_KEYS {
        group(groups, key);
    }
    for (stage, template) in templates.iter().enumerate() {
        let StageTemplate {
            num_cols,
            num_rows,
            num_nz,
            col_starts,
            row_indices,
            values,
            col_lower,
            col_upper,
            objective,
            row_lower,
            row_upper,
            col_scale,
            row_scale,
        } = template;

        let dims = group(groups, "lp.dims");
        put_usize(dims, stage);
        put_usize(dims, *num_cols);
        put_usize(dims, *num_rows);

        let sparsity = group(groups, "lp.sparsity");
        put_usize(sparsity, stage);
        put_usize(sparsity, *num_nz);
        put_i32_slice(sparsity, col_starts);
        put_i32_slice(sparsity, row_indices);

        let vals = group(groups, "lp.values");
        put_usize(vals, stage);
        put_f64_slice(vals, values);

        let col_bounds = group(groups, "lp.col_bounds");
        put_usize(col_bounds, stage);
        put_f64_slice(col_bounds, col_lower);
        put_f64_slice(col_bounds, col_upper);

        let row_bounds = group(groups, "lp.row_bounds");
        put_usize(row_bounds, stage);
        put_f64_slice(row_bounds, row_lower);
        put_f64_slice(row_bounds, row_upper);

        let objective_group = group(groups, "lp.objective");
        put_usize(objective_group, stage);
        put_f64_slice(objective_group, objective);

        let scaling = group(groups, "lp.scaling");
        put_usize(scaling, stage);
        put_f64_slice(scaling, col_scale);
        put_f64_slice(scaling, row_scale);
    }
}

fn put_evap_indices(buf: &mut Vec<u8>, indices: &EvaporationIndices) {
    let EvaporationIndices {
        evaporation_flow_col,
        f_evap_plus_col,
        f_evap_minus_col,
        evap_row,
    } = indices;
    put_usize(buf, *evaporation_flow_col);
    put_usize(buf, *f_evap_plus_col);
    put_usize(buf, *f_evap_minus_col);
    put_usize(buf, *evap_row);
}

fn put_per_solve_row(buf: &mut Vec<u8>, per_solve_row: &PerSolveRow) {
    let PerSolveRow {
        row,
        entry,
        base_lower,
        base_upper,
        volume_shift,
    } = per_solve_row;
    put_usize(buf, *row);
    put_usize(buf, *entry);
    put_option_f64(buf, *base_lower);
    put_option_f64(buf, *base_upper);
    put_option_f64(buf, *volume_shift);
}

fn put_hydro_inflow_terms(buf: &mut Vec<u8>, terms: &HydroInflowTerms) {
    let n_slots = terms.inflow_offsets.len() - 1;
    put_usize(buf, n_slots);
    for slot in 0..n_slots {
        let (inflow, columns) = terms.slot(slot);
        for pairs in [inflow, columns] {
            put_usize(buf, pairs.len());
            for &(index, coefficient) in pairs {
                put_usize(buf, index);
                put_f64(buf, coefficient);
            }
        }
    }
}

fn put_hydro_sys_slice(buf: &mut Vec<u8>, values: &[HydroSys]) {
    put_usize(buf, values.len());
    for &v in values {
        put_usize(buf, v.get());
    }
}

fn put_gc_entry(buf: &mut Vec<u8>, entry: &GenericConstraintRowEntry) {
    let GenericConstraintRowEntry {
        constraint_idx,
        entity_id,
        block_idx,
        is_stage_level,
        bound_lower,
        bound_upper,
        slack,
        slack_plus_col,
        slack_minus_col,
    } = entry;
    put_usize(buf, *constraint_idx);
    put_i32(buf, *entity_id);
    put_usize(buf, *block_idx);
    put_bool(buf, *is_stage_level);
    put_option_f64(buf, *bound_lower);
    put_option_f64(buf, *bound_upper);
    put_option_slack(buf, *slack);
    put_option_usize(buf, *slack_plus_col);
    put_option_usize(buf, *slack_minus_col);
}

fn put_option_slack(buf: &mut Vec<u8>, value: Option<SlackConfig>) {
    match value {
        Some(SlackConfig {
            penalty,
            penalty_basis,
        }) => {
            buf.push(1);
            put_f64(buf, penalty);
            buf.push(match penalty_basis {
                PenaltyBasis::PerHour => 0,
                PenaltyBasis::PerUnit => 1,
            });
        }
        None => buf.push(0),
    }
}

fn entities_per_block(
    geometry_per_stage: &[StageGeometry],
    family: fn(&StageGeometry) -> &Range<usize>,
) -> usize {
    geometry_per_stage
        .first()
        .map_or(0, |g| family(g).len() / g.n_blks)
}

fn put_geometry(buf: &mut Vec<u8>, geometry: &StageGeometry, state: &StateSpace) {
    let StageGeometry {
        turbine,
        spillage,
        diversion,
        thermal,
        anticipated_decision,
        line_fwd,
        line_rev,
        deficit,
        excess,
        generation,
        // Encoded under layout.ncs_cols / layout.pumping_cols instead — see below.
        ncs_generation: _ncs_generation,
        pumping_flow: _pumping_flow,
        evap_indices,
        inflow_slack,
        withdrawal_slack_neg,
        withdrawal_slack_pos,
        outflow_below_slack,
        outflow_above_slack,
        turbine_below_slack,
        generation_below_slack,
        plant_turbine_below_slack,
        plant_generation_below_slack,
        contract_import,
        contract_export,
        water_balance,
        transit_bucket_definition,
        load_balance,
        fpha,
        evaporation,
        oper_violation,
        filling_target,
        filling_target_col,
        filled_min_storage_floor,
        filled_min_storage_floor_col,
        fpha_slack,
        plant_max_turbine,
        plant_max_generation,
        anticipated_fishing,
        anticipated_state_out_def,
        anticipated_slot_definition,
        generic_constraint,
        per_solve_rows,
        hydro_inflow_terms,
        n_blks,
        storage_internal_start,
        block_mode,
        fpha_hydro_indices,
        fpha_plane_counts,
        evap_hydro_indices,
        filling_target_hydro_indices,
        filled_min_storage_floor_hydro_indices,
        plant_floor_hydro_indices,
        plant_cap_hydro_indices,
        sparse_row_entities,
    } = geometry;
    let OperViolationRanges {
        min_outflow,
        max_outflow,
        min_turbine,
        min_generation,
        plant_min_turbine,
        plant_min_generation,
    } = oper_violation;

    put_usize(buf, state.theta);
    put_range(buf, turbine);
    put_range(buf, spillage);
    put_range(buf, diversion);
    put_range(buf, thermal);
    put_range(buf, anticipated_decision);
    put_range(buf, line_fwd);
    put_range(buf, line_rev);
    put_range(buf, deficit);
    put_range(buf, excess);
    put_range(buf, generation);

    put_usize(buf, evap_indices.len());
    for indices in evap_indices {
        put_evap_indices(buf, indices);
    }

    put_range(buf, inflow_slack);
    put_range(buf, withdrawal_slack_neg);
    put_range(buf, withdrawal_slack_pos);
    put_range(buf, outflow_below_slack);
    put_range(buf, outflow_above_slack);
    put_range(buf, turbine_below_slack);
    put_range(buf, generation_below_slack);
    put_range(buf, plant_turbine_below_slack);
    put_range(buf, plant_generation_below_slack);
    put_range(buf, contract_import);
    put_range(buf, contract_export);
    put_block_row_family(buf, *water_balance);
    put_range(buf, transit_bucket_definition);
    put_block_row_family(buf, *load_balance);
    put_range(buf, fpha);
    put_range(buf, evaporation);
    for range in [
        min_outflow,
        max_outflow,
        min_turbine,
        min_generation,
        plant_min_turbine,
        plant_min_generation,
    ] {
        put_range(buf, range);
    }
    put_range(buf, filling_target);
    put_range(buf, filling_target_col);
    put_range(buf, filled_min_storage_floor);
    put_range(buf, filled_min_storage_floor_col);
    put_range(buf, fpha_slack);
    put_range(buf, plant_max_turbine);
    put_range(buf, plant_max_generation);
    put_range(buf, anticipated_fishing);
    put_range(buf, anticipated_state_out_def);
    put_range(buf, anticipated_slot_definition);
    put_range(buf, generic_constraint);
    put_usize(buf, per_solve_rows.len());
    for row in per_solve_rows {
        put_per_solve_row(buf, row);
    }
    put_hydro_inflow_terms(buf, hydro_inflow_terms);

    put_usize(buf, *n_blks);

    put_usize(buf, state.storage_in.start);
    put_usize(buf, state.storage.start);
    for field in StorageBoundaryGrid::new(*storage_internal_start, *n_blks).canonical_fields() {
        put_usize(buf, field);
    }

    buf.push(match block_mode {
        BlockMode::Parallel => 0,
        BlockMode::Chronological => 1,
    });

    put_hydro_sys_slice(buf, fpha_hydro_indices);
    put_usize_slice(buf, fpha_plane_counts);
    put_hydro_sys_slice(buf, evap_hydro_indices);
    put_hydro_sys_slice(buf, filling_target_hydro_indices);
    put_hydro_sys_slice(buf, filled_min_storage_floor_hydro_indices);
    put_hydro_sys_slice(buf, plant_floor_hydro_indices);
    put_hydro_sys_slice(buf, plant_cap_hydro_indices);

    put_sparse_row_entities(buf, sparse_row_entities);
}

fn put_sparse_row_entities(buf: &mut Vec<u8>, entities: &SparseRowEntities) {
    let SparseRowEntities {
        transit_bucket,
        anticipated_fishing,
        anticipated_state_out_def,
        anticipated_slot_definition,
    } = entities;
    put_usize(buf, transit_bucket.len());
    for &(hydro, lag) in transit_bucket {
        put_usize(buf, hydro.get());
        put_usize(buf, lag);
    }
    for thermals in [anticipated_fishing, anticipated_state_out_def] {
        put_usize(buf, thermals.len());
        for thermal in thermals {
            put_usize(buf, thermal.get());
        }
    }
    put_usize(buf, anticipated_slot_definition.len());
    for &(thermal, target) in anticipated_slot_definition {
        put_usize(buf, thermal.get());
        put_usize(buf, target);
    }
}

/// Encode every fact of [`StageTemplates`] — the LP templates plus every
/// other field of the struct and the nested types it holds, destructured
/// exhaustively so an added field fails to compile rather than
/// silently escaping the digest.
pub(crate) fn encode_stage_templates_facts(
    templates: &StageTemplates,
    state: &StateSpace,
    groups: &mut FactGroups,
) {
    let StageTemplates {
        templates,
        state_boxes,
        #[cfg(any(test, feature = "test-support"))]
            pre_scaling_templates: _,
        block_hours_per_stage,
        cost_scale_factor,
        load_bus_indices,
        generic_constraint_row_entries,
        geometry_per_stage,
        inflow_coupling_per_stage,
        deterministic_loads_per_stage,
        diversion_upstream,
        hydro_productivities_per_stage,
    } = templates;

    encode_lp_facts(templates, groups);

    let state_boxes_buf = group(groups, "state_boxes");
    for (stage, state_box) in state_boxes.iter().enumerate() {
        let StateBox { lower, upper } = state_box;
        put_usize(state_boxes_buf, stage);
        put_f64_slice(state_boxes_buf, lower);
        put_f64_slice(state_boxes_buf, upper);
    }

    let buf = group(groups, "layout.ncs_cols");
    put_usize(buf, geometry_per_stage.len());
    for g in geometry_per_stage {
        put_usize(buf, g.ncs_generation.start);
    }
    put_usize(
        buf,
        entities_per_block(geometry_per_stage, |g| &g.ncs_generation),
    );

    let buf = group(groups, "layout.pumping_cols");
    put_usize(buf, geometry_per_stage.len());
    for g in geometry_per_stage {
        put_usize(buf, g.pumping_flow.start);
    }
    put_usize(
        buf,
        entities_per_block(geometry_per_stage, |g| &g.pumping_flow),
    );

    let geometry_buf = group(groups, "layout.geometry");
    for (stage, geometry) in geometry_per_stage.iter().enumerate() {
        put_usize(geometry_buf, stage);
        put_geometry(geometry_buf, geometry, state);
    }

    let coupling_buf = group(groups, "lp.inflow_coupling");
    for (stage, coupling) in inflow_coupling_per_stage.iter().enumerate() {
        put_usize(coupling_buf, stage);
        for h in 0..coupling.n_hydros() {
            let entries: Vec<(usize, f64)> = coupling.hydro_entries(HydroSys::new(h)).collect();
            put_usize(coupling_buf, entries.len());
            for (row, coefficient) in entries {
                put_usize(coupling_buf, row);
                put_f64(coupling_buf, coefficient);
            }
        }
        let touched_rows: Vec<usize> = coupling
            .touched_rows()
            .iter()
            .map(|&r| r as usize)
            .collect();
        put_usize_slice(coupling_buf, &touched_rows);
        put_f64_slice(coupling_buf, coupling.touched_row_lower());
        put_f64_slice(coupling_buf, coupling.touched_row_upper());
    }

    let buf = group(groups, "stochastic.load_buses");
    put_usize(buf, load_bus_indices.len());
    put_usize_slice(buf, load_bus_indices);

    let buf = group(groups, "lp.deterministic_loads");
    for (stage, loads) in deterministic_loads_per_stage.iter().enumerate() {
        put_usize(buf, stage);
        put_f64_slice(buf, loads);
    }

    put_f64(
        group(groups, "reporting.cost_scale_factor"),
        *cost_scale_factor,
    );

    let block_hours_buf = group(groups, "reporting.block_hours_per_stage");
    for (stage, hours) in block_hours_per_stage.iter().enumerate() {
        put_usize(block_hours_buf, stage);
        put_f64_slice(block_hours_buf, hours);
    }

    let productivities_buf = group(groups, "reporting.hydro_productivities_per_stage");
    for (stage, productivities) in hydro_productivities_per_stage.iter().enumerate() {
        put_usize(productivities_buf, stage);
        put_f64_slice(productivities_buf, productivities);
    }

    let gc_buf = group(groups, "reporting.generic_constraint_row_entries");
    for (stage, entries) in generic_constraint_row_entries.iter().enumerate() {
        put_usize(gc_buf, stage);
        put_usize(gc_buf, entries.len());
        for entry in entries {
            put_gc_entry(gc_buf, entry);
        }
    }

    let buf = group(groups, "reporting.diversion_upstream");
    let mut sorted: Vec<(&EntityId, &Vec<usize>)> = diversion_upstream.iter().collect();
    sorted.sort_by_key(|(id, _)| id.0);
    put_usize(buf, sorted.len());
    for (id, values) in sorted {
        put_i32(buf, id.0);
        put_usize_slice(buf, values);
    }
}

fn put_post_study_thermal_bound(buf: &mut Vec<u8>, bound: &PostStudyThermalBound) {
    let PostStudyThermalBound {
        thermal_id,
        post_study_stage_index,
        cost_per_mwh,
        min_mw,
        max_mw,
    } = bound;
    put_i32(buf, thermal_id.0);
    put_usize(buf, *post_study_stage_index);
    put_f64(buf, *cost_per_mwh);
    put_f64(buf, *min_mw);
    put_f64(buf, *max_mw);
}

fn put_option_triple(buf: &mut Vec<u8>, value: Option<(f64, f64, f64)>) {
    match value {
        Some((a, b, c)) => {
            buf.push(1);
            put_f64(buf, a);
            put_f64(buf, b);
            put_f64(buf, c);
        }
        None => buf.push(0),
    }
}

/// Encode every fact of [`TimeValue`], destructured exhaustively via
/// [`TimeValue::canonical_fields`] (and its nested
/// [`crate::time_value::PostStudyResolved::canonical_fields`]/
/// [`crate::time_value::PostStudyThermalLookup::canonical_fields`]) so an added
/// field fails to compile rather than silently escaping the digest.
/// `time_value.cumulative_discount_factors` is written through
/// [`TimeValue::cumulative_discount_factors`] (the prefix accessor), never
/// recomputed, so it stays the single derivation.
pub(crate) fn encode_time_value_facts(time_value: &TimeValue, groups: &mut FactGroups) {
    let (
        discount_factors,
        delivery_cumulative_discount_factors,
        delivery_stage_ids,
        calendar,
        post_study,
    ) = time_value.canonical_fields();

    put_f64_slice(
        group(groups, "time_value.discount_factors"),
        discount_factors,
    );
    put_f64_slice(
        group(groups, "time_value.cumulative_discount_factors"),
        time_value.cumulative_discount_factors(),
    );
    put_f64_slice(
        group(groups, "time_value.delivery_cumulative_discount_factors"),
        delivery_cumulative_discount_factors,
    );

    // Dates are not LP facts; their sole LP effect, the post-study discount
    // continuation, is already digested via `post_study` below.
    let (total_hours, _post_study_stages) = calendar.canonical_fields();
    put_f64_slice(
        group(groups, "time_value.delivery_total_hours"),
        total_hours,
    );
    put_i32_slice(
        group(groups, "time_value.delivery_stage_ids"),
        delivery_stage_ids,
    );

    let (
        post_study_cumulative_discount_factors,
        thermal_bounds,
        anticipated_bounds,
        anticipated_bounds_stride,
    ) = post_study.canonical_fields();
    let buf = group(groups, "time_value.post_study");
    put_f64_slice(buf, calendar.post_study_total_hours());
    put_f64_slice(buf, post_study_cumulative_discount_factors);
    let bounds = thermal_bounds.canonical_fields();
    put_usize(buf, bounds.len());
    for bound in bounds {
        put_post_study_thermal_bound(buf, bound);
    }
    put_usize(buf, anticipated_bounds.len());
    for &bound in anticipated_bounds {
        put_option_triple(buf, bound);
    }
    put_usize(buf, anticipated_bounds_stride);
}

/// The fact groups [`template_digest`] folds: every fact of `templates` and
/// of `time_value`.
pub(crate) fn digest_fact_groups(
    templates: &StageTemplates,
    state: &StateSpace,
    time_value: &TimeValue,
) -> FactGroups {
    let mut groups = FactGroups::new();
    encode_stage_templates_facts(templates, state, &mut groups);
    encode_time_value_facts(time_value, &mut groups);
    groups
}

fn fold_fact_groups(groups: &FactGroups) -> u64 {
    groups.iter().fold(FNV1A_OFFSET, |hash, (key, bytes)| {
        let hash = fnv1a_fold(hash, &(key.len() as u64).to_le_bytes());
        let hash = fnv1a_fold(hash, key.as_bytes());
        let hash = fnv1a_fold(hash, &(bytes.len() as u64).to_le_bytes());
        fnv1a_fold(hash, bytes)
    })
}

/// 64-bit FNV-1a digest of [`digest_fact_groups`].
pub(crate) fn template_digest(
    templates: &StageTemplates,
    state: &StateSpace,
    time_value: &TimeValue,
) -> u64 {
    fold_fact_groups(&digest_fact_groups(templates, state, time_value))
}

#[cfg(test)]
mod tests {
    use super::{
        EntityId, FactGroups, StageTemplate, StageTemplates, encode_lp_facts,
        encode_stage_templates_facts, encode_time_value_facts, fold_fact_groups, template_digest,
    };
    use crate::lp::builder::generic_constraints::HydroInflowTerms;
    use crate::test_support::{equipment_free_geometry, state_layout};
    use crate::time_value::{PostStudyResolved, TimeValue};

    fn one_stage(template: StageTemplate) -> FactGroups {
        let mut groups = FactGroups::new();
        encode_lp_facts(&[template], &mut groups);
        groups
    }

    const SEMANTIC_GROUPS: [&str; 7] = [
        "lp.col_bounds",
        "lp.dims",
        "lp.objective",
        "lp.row_bounds",
        "lp.scaling",
        "lp.sparsity",
        "lp.values",
    ];

    const INTERNAL_GROUPS: [&str; 18] = [
        "layout.geometry",
        "layout.ncs_cols",
        "layout.pumping_cols",
        "lp.deterministic_loads",
        "lp.inflow_coupling",
        "reporting.block_hours_per_stage",
        "reporting.cost_scale_factor",
        "reporting.diversion_upstream",
        "reporting.generic_constraint_row_entries",
        "reporting.hydro_productivities_per_stage",
        "state_boxes",
        "stochastic.load_buses",
        "time_value.cumulative_discount_factors",
        "time_value.delivery_cumulative_discount_factors",
        "time_value.delivery_stage_ids",
        "time_value.delivery_total_hours",
        "time_value.discount_factors",
        "time_value.post_study",
    ];

    #[test]
    fn every_fact_group_belongs_to_exactly_one_layer() {
        let in_both: Vec<&str> = SEMANTIC_GROUPS
            .into_iter()
            .filter(|key| INTERNAL_GROUPS.contains(key))
            .collect();
        assert!(
            in_both.is_empty(),
            "fact groups listed in both layers: {in_both:?}"
        );

        let lp_groups = one_stage(StageTemplate::empty());
        let mut stage_groups = FactGroups::new();
        encode_stage_templates_facts(
            &StageTemplates::empty(1.0),
            &state_layout(0, 0),
            &mut stage_groups,
        );
        let time_value =
            TimeValue::from_parts(vec![], vec![], vec![], vec![], PostStudyResolved::default());
        let mut time_value_groups = FactGroups::new();
        encode_time_value_facts(&time_value, &mut time_value_groups);

        let checks: [(&str, Vec<&str>, Vec<&str>); 2] = [
            (
                "encode_lp_facts",
                lp_groups.keys().copied().collect(),
                SEMANTIC_GROUPS.to_vec(),
            ),
            (
                "encode_stage_templates_facts and encode_time_value_facts",
                stage_groups
                    .keys()
                    .chain(time_value_groups.keys())
                    .copied()
                    .collect(),
                [SEMANTIC_GROUPS.as_slice(), INTERNAL_GROUPS.as_slice()].concat(),
            ),
        ];
        for (encoders, written, listed) in checks {
            let mut extra = written;
            let mut missing = Vec::new();
            for key in listed {
                if let Some(at) = extra.iter().position(|&written_key| written_key == key) {
                    extra.remove(at);
                } else {
                    missing.push(key);
                }
            }
            assert!(
                missing.is_empty() && extra.is_empty(),
                "{encoders}: missing groups (listed, not written) {missing:?}, extra groups \
                 (written, not listed) {extra:?}; a new or renamed group goes into \
                 SEMANTIC_GROUPS when it encodes the StageTemplate the solver receives and into \
                 INTERNAL_GROUPS otherwise, in the same change"
            );
        }
    }

    #[test]
    fn signed_zero_moves_only_the_values_group() {
        let mut positive_template = StageTemplate::empty();
        positive_template.values = vec![0.0];
        let mut negative_template = StageTemplate::empty();
        negative_template.values = vec![-0.0];

        let positive = one_stage(positive_template);
        let negative = one_stage(negative_template);

        for (&key, value) in &positive {
            let other = &negative[key];
            if key == "lp.values" {
                assert_ne!(value, other, "lp.values must differ on signed zero");
            } else {
                assert_eq!(value, other, "{key} must not move on a values-only change");
            }
        }
    }

    #[test]
    fn encoding_is_a_pure_function_of_the_templates() {
        let mut stage_0 = StageTemplate::empty();
        stage_0.values = vec![1.0, 2.0];
        let mut stage_1 = StageTemplate::empty();
        stage_1.col_starts = vec![0, 1];
        let templates = vec![stage_0, stage_1];

        let mut a = FactGroups::new();
        encode_lp_facts(&templates, &mut a);
        let mut b = FactGroups::new();
        encode_lp_facts(&templates, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn diversion_order_does_not_change_the_bytes() {
        let mut a = StageTemplates::empty(1.0);
        let mut b = StageTemplates::empty(1.0);
        a.diversion_upstream.insert(EntityId(1), vec![10, 11]);
        a.diversion_upstream.insert(EntityId(2), vec![20]);
        b.diversion_upstream.insert(EntityId(2), vec![20]);
        b.diversion_upstream.insert(EntityId(1), vec![10, 11]);

        let mut groups_a = FactGroups::new();
        encode_stage_templates_facts(&a, &state_layout(0, 0), &mut groups_a);
        let mut groups_b = FactGroups::new();
        encode_stage_templates_facts(&b, &state_layout(0, 0), &mut groups_b);
        assert_eq!(groups_a, groups_b);
    }

    #[test]
    fn one_discount_factor_moves_only_its_group() {
        let a = TimeValue::from_parts(
            vec![1.0],
            vec![1.0],
            vec![10.0],
            vec![0],
            PostStudyResolved::default(),
        );
        let b = TimeValue::from_parts(
            vec![0.5],
            vec![1.0],
            vec![10.0],
            vec![0],
            PostStudyResolved::default(),
        );

        let mut groups_a = FactGroups::new();
        encode_time_value_facts(&a, &mut groups_a);
        let mut groups_b = FactGroups::new();
        encode_time_value_facts(&b, &mut groups_b);

        for (&key, value) in &groups_a {
            let other = &groups_b[key];
            if key == "time_value.discount_factors" {
                assert_ne!(value, other, "time_value.discount_factors must differ");
            } else {
                assert_eq!(
                    value, other,
                    "{key} must not move on a discount-only change"
                );
            }
        }
    }

    #[test]
    fn template_digest_changes_with_a_hydro_inflow_term() {
        let digest = |coefficient: f64| {
            let mut geometry = equipment_free_geometry(&[1]).remove(0);
            geometry.hydro_inflow_terms = HydroInflowTerms {
                inflow_offsets: vec![0, 1],
                inflow_pairs: vec![(0, 1.0)],
                column_offsets: vec![0, 1],
                column_pairs: vec![(3, coefficient)],
            };
            let mut templates = StageTemplates::empty(1.0);
            templates.geometry_per_stage = vec![geometry];
            let time_value =
                TimeValue::from_parts(vec![], vec![], vec![], vec![], PostStudyResolved::default());
            template_digest(&templates, &state_layout(0, 0), &time_value)
        };
        assert_eq!(digest(0.5), digest(0.5));
        assert_ne!(digest(0.5), digest(0.25));
    }

    #[test]
    fn template_digest_frames_each_group_by_key_and_length() {
        let digest = |groups: &[(&'static str, Vec<u8>)]| {
            fold_fact_groups(&groups.iter().cloned().collect::<FactGroups>())
        };
        assert_ne!(digest(&[("a", vec![0])]), digest(&[("a\u{1}", vec![])]));
        let mut framed_c = 1_u64.to_le_bytes().to_vec();
        framed_c.push(b'c');
        assert_ne!(
            digest(&[("a", vec![]), ("c", vec![])]),
            digest(&[("a", framed_c)])
        );
    }

    #[test]
    fn template_digest_changes_with_one_byte_of_one_group() {
        let mut template = StageTemplate::empty();
        template.values = vec![1.0];
        let groups = one_stage(template);
        let mut moved = groups.clone();
        *moved
            .get_mut("lp.values")
            .and_then(|bytes| bytes.last_mut())
            .expect("lp.values holds the value") ^= 1;
        assert_eq!(fold_fact_groups(&groups), fold_fact_groups(&groups.clone()));
        assert_ne!(fold_fact_groups(&groups), fold_fact_groups(&moved));
    }
}
