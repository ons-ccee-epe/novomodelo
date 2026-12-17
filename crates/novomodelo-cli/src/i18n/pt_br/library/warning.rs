use novomodelo_stochastic::correlation::partial_groups::{PartialGroup, decode_partial_groups};

use super::super::super::{NumberText, WarningValue};
use super::super::{PtBr, plural, rendered_entity};

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) struct WarningArgs<'a>(pub(super) &'a [(&'static str, WarningValue)]);

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
impl WarningArgs<'_> {
    fn get(&self, name: &str) -> Option<&WarningValue> {
        self.0
            .iter()
            .find(|(arg, _)| *arg == name)
            .map(|(_, value)| value)
    }

    fn count(&self, name: &str) -> Option<u64> {
        match self.get(name)? {
            WarningValue::UInt(v) => Some(*v),
            WarningValue::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "a numeric argument beyond 2^53 is never a count or measure printed here"
    )]
    fn float(&self, name: &str) -> Option<f64> {
        match self.get(name)? {
            WarningValue::Float(v) => Some(*v),
            WarningValue::Int(v) => Some(*v as f64),
            WarningValue::UInt(v) => Some(*v as f64),
            _ => None,
        }
    }
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
impl PtBr {
    pub(super) fn sddp_warning(&self, code: &str, args: &WarningArgs<'_>) -> Option<String> {
        Some(match code {
            "sddp.training.fused_terminal_slice_missing" => format!(
                "fatia terminal fundida ausente para uma folha terminal External que atende ao \
                 predicado (nó {node}); resolvendo diretamente o PL deste nó filho (preserva a \
                 correção — a captura da simulação forward deveria tê-la preenchido)",
                node = args.get("node")?,
            ),
            "sddp.lp.inert_plant_floor_override" => format!(
                "usina hidrelétrica {id} ({name}): hydro_bounds reduz {field} abaixo da soma de \
                 {field} dos seus grupos de unidades geradoras em {n_stages} {stage_word}, a \
                 começar pelo estágio {first_stage_id}; os mínimos dos grupos de unidades \
                 geradoras continuam valendo, então a sobrescrita não tem efeito — reduza-os em \
                 hydro_unit_group_bounds",
                id = args.get("hydro_id")?,
                name = args.get("hydro_name")?,
                field = args.get("field")?,
                n_stages = args.get("n_stages")?,
                stage_word = plural(args.count("n_stages")?, "estágio", "estágios"),
                first_stage_id = args.get("first_stage_id")?,
            ),
            "sddp.convergence.lower_bound_above_upper_bound" => format!(
                "iteração {iteration}: o limite inferior ({lower_bound}) está acima do limite \
                 superior ({upper_bound}) por uma diferença maior que o ruído numérico, então o \
                 critério de parada `gap` não encerra o treinamento neste cruzamento; os \
                 cruzamentos posteriores não são informados",
                iteration = args.get("iteration")?,
                lower_bound = args.get("lower_bound")?,
                upper_bound = args.get("upper_bound")?,
            ),
            "sddp.setup.inflow_lag_resolution_step" => format!(
                "estágio {stage_id}: as defasagens de afluência passam de meses para trimestres \
                 aqui; os cortes neste estágio avaliam as defasagens de afluência como em um \
                 estágio de resolução única",
                stage_id = args.get("stage_id")?,
            ),
            "sddp.setup.max_active_below_forward_passes" => format!(
                "max_active_per_stage ({max_active}) é menor que forward_passes \
                 ({forward_passes}): em um estágio cujo conjunto de linhas recebe \
                 {forward_passes} {row_word} por iteração, o limite elimina a cada iteração todas \
                 as linhas que esta execução adicionou em uma iteração anterior; as linhas \
                 carregadas de uma política não são afetadas",
                max_active = args.get("max_active")?,
                forward_passes = args.get("forward_passes")?,
                row_word = plural(args.count("forward_passes")?, "linha", "linhas"),
            ),
            "sddp.setup.cost_scale_factor_outside_advisory_range" => format!(
                "modeling.cost_scale_factor ({cost_scale_factor}) está fora da faixa recomendada \
                 [{advisory_min}, {advisory_max}]; isso afeta apenas o condicionamento do PL, não \
                 os resultados em aritmética exata, mas um valor extremo pode alterar quantos \
                 pivôs sem significado econômico são executados antes da otimalidade",
                cost_scale_factor = args.get("cost_scale_factor")?,
                advisory_min = args.get("advisory_min")?,
                advisory_max = args.get("advisory_max")?,
            ),
            "sddp.setup.anticipated_thermal_sub_stage_lead" => format!(
                "usina termelétrica com despacho antecipado {id} ({name}): o estágio {stage} \
                 resulta em uma antecedência de subestágio K=0 (lead_stages == 0 neste \
                 estágio); nenhuma antecipação se aplica e a geração desta usina é despachada \
                 como geração térmica comum, sem restrições",
                id = args.get("thermal_id")?,
                name = args.get("thermal_name")?,
                stage = args.get("stage")?,
            ),
            "sddp.setup.post_study_delivery_without_boundary" => format!(
                "{count} {thermals_resolve} uma entrega destinada ao pós-estudo sem \
                 config.policy.boundary declarado: {thermals} — a entrega é precificada com valor \
                 terminal zero até que uma política de fronteira seja carregada",
                count = args.get("count")?,
                thermals_resolve = plural(
                    args.count("count")?,
                    "usina termelétrica com despacho antecipado resolve",
                    "usinas termelétricas com despacho antecipado resolvem",
                ),
                thermals = args.get("thermals")?,
            ),
            "sddp.setup.training_enumerated_simulation_sampled" => "o treinamento declara seleção \
                 de cenários enumerada, mas a simulação declara amostrada: o limite inferior \
                 exato da enumeração exaustiva do treinamento está disponível, mas as estatísticas \
                 ponderadas da simulação censitária não estão, pois a simulação amostra seus \
                 cenários"
                .to_owned(),
            "sddp.setup.simulation_enumerated_training_sampled" => "a simulação declara seleção \
                 de cenários enumerada, mas o treinamento declara amostrada: as estatísticas \
                 ponderadas da simulação censitária estão disponíveis, mas o limite inferior \
                 exato não está, pois o treinamento amostra seus cenários"
                .to_owned(),
            "sddp.production.fpha_no_turbine_capacity" => format!(
                "a usina hidrelétrica {name} (id={id}) solicita FPHA, mas não tem capacidade de \
                 turbinamento (max_turbined_m3s = {max_turbined_m3s}, max_generation_mw = \
                 {max_generation_mw}); modelando-a com produtibilidade zero",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
                max_turbined_m3s = args.get("max_turbined_m3s")?,
                max_generation_mw = args.get("max_generation_mw")?,
            ),
            "sddp.production.fpha_fit_deviation" => format!(
                "o ajuste da FPHA da usina hidrelétrica {name} (id={id}) (estágio {stage_id}) desvia \
                 {deviation}% da função de produção exata (|Δ| médio {mean} MW, máx {max} MW); a \
                 aproximação por envoltória convexa é ruim aqui — tipicamente uma superfície de \
                 produção fortemente não côncava que nenhuma correção α única consegue acompanhar",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
                stage_id = args.get("stage_id")?,
                deviation = self.num_fixed(args.float("deviation_percent")?, 1),
                mean = self.num_fixed(args.float("mean_abs_mw")?, 1),
                max = self.num_fixed(args.float("max_abs_mw")?, 1),
            ),
            "sddp.production.evaporation_without_geometry" => format!(
                "a usina hidrelétrica {name} (id={id}) tem evaporation_coefficients_mm, mas não \
                 tem dados de geometria em hydro_geometry.parquet; desabilitando a evaporação \
                 para esta usina hidrelétrica",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
            ),
            "sddp.production.evaporation_zero_area" => format!(
                "a usina hidrelétrica {name} (id={id}) tem evaporation_coefficients_mm, mas todos \
                 os valores de area_km2 em hydro_geometry.parquet são zero; desabilitando a \
                 evaporação para esta usina hidrelétrica (área de superfície zero produz \
                 evaporação zero)",
                name = args.get("hydro_name")?,
                id = args.get("hydro_id")?,
            ),
            "sddp.solve.stage_lp_hard_generic_constraints" => format!(
                "o PL inviável do estágio {stage} (cenário {scenario}, iteração {iteration}) \
                 contém restrições genéricas sem folga: {constraints}",
                stage = args.get("stage")?,
                scenario = args.get("scenario")?,
                iteration = args.get("iteration")?,
                constraints = args.get("constraints")?,
            ),
            _ => return None,
        })
    }

    pub(super) fn stochastic_warning(code: &str, args: &WarningArgs<'_>) -> Option<String> {
        Some(match code {
            "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes" => format!(
                "a biblioteca externa de {class} tem menos cenários ({n_scenarios}) do que \
                 simulações forward ({forward_passes}); os cenários serão reutilizados entre as \
                 simulações forward",
                class = args.get("entity_class")?,
                n_scenarios = args.get("n_scenarios")?,
                forward_passes = args.get("forward_passes")?,
            ),
            "stochastic.sampling.fewer_windows_than_forward_passes" => format!(
                "menos janelas ({n_windows}) do que simulações forward ({forward_passes}): a \
                 amostragem histórica repetirá janelas entre as simulações forward",
                n_windows = args.get("n_windows")?,
                forward_passes = args.get("forward_passes")?,
            ),
            "stochastic.sampling.historical_library_fewer_windows_than_forward_passes" => format!(
                "a biblioteca histórica tem menos janelas ({n_windows}) do que simulações forward \
                 ({forward_passes}); as janelas serão reutilizadas entre as simulações forward",
                n_windows = args.get("n_windows")?,
                forward_passes = args.get("forward_passes")?,
            ),
            "stochastic.sampling.out_of_sample_noise_method_not_implemented" => {
                let count = args.count("count")?;
                format!(
                    "a classe '{class}' tem {count} {stages} ruído {methods}, não implementado na \
                     simulação forward; recorrendo ao método de aproximação por média amostral \
                     (SAA) {ids_prefix} {stage_ids}",
                    class = args.get("class")?,
                    stages = plural(
                        count,
                        "estágio forward fora da amostra que seleciona",
                        "estágios forward fora da amostra que selecionam",
                    ),
                    methods = args
                        .get("methods")?
                        .to_string()
                        .split(',')
                        .collect::<Vec<_>>()
                        .join(" ou "),
                    ids_prefix = plural(count, "para o id de estágio", "para os ids de estágio"),
                    stage_ids = args.get("stage_ids")?,
                )
            }
            "stochastic.correlation.jacobi_not_converged" => format!(
                "a decomposição espectral de Jacobi de uma matriz de dimensão {dim} não \
                 convergiu dentro do número máximo de varreduras ({max_sweeps}); norma das \
                 entradas fora da diagonal: {off_diagonal_norm}",
                max_sweeps = args.get("max_sweeps")?,
                dim = args.get("dim")?,
                off_diagonal_norm = args.get("off_diagonal_norm")?,
            ),
            "stochastic.correlation.groups_partially_resolved" => {
                let count = args.count("count")?;
                let groups = decode_partial_groups(&args.get("groups")?.to_string())?;
                if groups.len() as u64 != count {
                    return None;
                }
                format!(
                    "{subject} {list} {verb} apenas parte de suas entidades; somente suas \
                     entidades resolvidas são correlacionadas",
                    subject = plural(count, "o grupo de correlação", "os grupos de correlação"),
                    list = groups
                        .iter()
                        .map(Self::partial_group)
                        .collect::<Vec<_>>()
                        .join(", "),
                    verb = plural(count, "resolve", "resolvem"),
                )
            }
            "stochastic.tree.moment_matching_untouched_coordinates" => {
                let coordinates = args.count("coordinates")?;
                let stages = args.count("stages")?;
                format!(
                    "a correspondência de momentos deixou {coordinates} {coordinate_words} em \
                     {stages} {stage_word}: todas as aberturas são iguais ali",
                    coordinate_words = plural(
                        coordinates,
                        "coordenada de vazão afluente como sorteada",
                        "coordenadas de vazão afluente como sorteadas",
                    ),
                    stage_word = plural(stages, "estágio", "estágios"),
                )
            }
            "stochastic.tree.moment_matching_copy_opening_count_mismatch" => {
                let stages = args.count("stages")?;
                format!(
                    "{stages} {copy_phrase} um estágio de grupo de ruído com número de aberturas \
                     diferente; as aberturas copiadas não têm correspondência de momentos",
                    copy_phrase = plural(stages, "estágio copia", "estágios copiam"),
                )
            }
            "stochastic.tree.external_scenarios_below_branching_factor" => {
                let raw = args.count("raw_scenarios")?;
                format!(
                    "Cenários externos no estágio {stage_id}: {raw} {scenario_word} < \
                     branching_factor {branching_factor}; árvore de aberturas limitada a {raw} \
                     {opening_word}",
                    stage_id = args.get("stage_id")?,
                    scenario_word = plural(raw, "cenário bruto", "cenários brutos"),
                    branching_factor = args.get("branching_factor")?,
                    opening_word = plural(raw, "abertura", "aberturas"),
                )
            }
            "stochastic.tree.historical_windows_below_branching_factor" => {
                let n_windows = args.count("n_windows")?;
                format!(
                    "HistoricalResiduals no estágio {stage_id}: {n_windows} {window_word} < \
                     branching_factor {branching_factor}; árvore de aberturas limitada a \
                     {n_windows} {opening_word}",
                    stage_id = args.get("stage_id")?,
                    window_word = plural(n_windows, "janela histórica", "janelas históricas"),
                    branching_factor = args.get("branching_factor")?,
                    opening_word = plural(n_windows, "abertura", "aberturas"),
                )
            }
            "stochastic.estimation.majority_negative_observations" => format!(
                "a usina hidrelétrica {hydro_id} tem maioria de observações negativas (fração \
                 {negative_fraction}) no período sazonal {season} (incluída na correlação; a \
                 decomposição espectral lida com isso)",
                hydro_id = args.get("hydro_id")?,
                negative_fraction = args.get("negative_fraction")?,
                season = args.get("season")?,
            ),
            "stochastic.estimation.constant_series" => format!(
                "a usina hidrelétrica {hydro_id} tem série constante (valor {value}) no período \
                 sazonal {season} (incluída na correlação; autovalor próximo de zero esperado)",
                hydro_id = args.get("hydro_id")?,
                value = args.get("value")?,
                season = args.get("season")?,
            ),
            "stochastic.estimation.near_zero_standardized_variance" => format!(
                "a usina hidrelétrica {hydro_id} tem variância padronizada de vazão afluente \
                 próxima de zero (desvio padrão {series_std}) no período sazonal {season} \
                 (incluída na correlação; autovalor próximo de zero esperado)",
                hydro_id = args.get("hydro_id")?,
                series_std = args.get("series_std")?,
                season = args.get("season")?,
            ),
            _ => return None,
        })
    }

    fn partial_group(group: &PartialGroup) -> String {
        format!(
            "'{name}' do perfil '{profile}' ({ids} {missing:?} de {class} {verb} ruído)",
            name = group.name,
            profile = group.profile,
            ids = plural(group.missing.len(), "o id", "os ids"),
            missing = group.missing,
            class = group.class.as_str(),
            verb = plural(group.missing.len(), "não tem", "não têm"),
        )
    }

    pub(super) fn io_warning(&self, code: &str, args: &WarningArgs<'_>) -> Option<String> {
        Some(match code {
            "io.estimation.std_ratio_diverges" => format!(
                "{hydro} período sazonal {season_a}->{season_b}: a razão de desvio padrão diverge \
                 {divergence}x entre o valor do usuário ({user_ratio}) e o estimado ({estimated_ratio})",
                hydro = rendered_entity(&args.get("hydro")?.to_string()),
                season_a = args.get("season_a")?,
                season_b = args.get("season_b")?,
                divergence = self.num_fixed(args.float("divergence")?, 1),
                user_ratio = self.num_fixed(args.float("user_ratio")?, 2),
                estimated_ratio = self.num_fixed(args.float("estimated_ratio")?, 2),
            ),
            _ => return None,
        })
    }
}
