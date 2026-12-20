//! Brazilian Portuguese text of the library payloads; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

use novomodelo_core::entity_label::EntityKind;
use novomodelo_core::{EntityLabel, ValidationError};
use novomodelo_io::config::{InflowResidualDistribution, RawSamplingScheme};
use novomodelo_io::deficit_curve::DeficitCurveDefect;
use novomodelo_io::schema_reason::boundary::BoundaryReason;
use novomodelo_io::schema_reason::column::{ColumnReason, RetiredColumnInstruction};
use novomodelo_io::schema_reason::common::{CommonReason, CycleKind};
use novomodelo_io::schema_reason::config::{ClearedDirRelation, ConfigReason};
use novomodelo_io::schema_reason::constraints::ConstraintsReason;
use novomodelo_io::schema_reason::expression::{
    DataRead, ExpressionFinding, ExpressionReason, TokenDescription,
};
use novomodelo_io::schema_reason::hydro_physics::HydroPhysicsReason;
use novomodelo_io::schema_reason::hydros::HydrosReason;
use novomodelo_io::schema_reason::legacy::LegacyReason;
use novomodelo_io::schema_reason::penalties::{PenaltiesReason, PenaltyDefect};
use novomodelo_io::schema_reason::production::ProductionReason;
use novomodelo_io::schema_reason::scalar_parameters::ScalarParametersReason;
use novomodelo_io::schema_reason::scenarios::{OrphanKind, ScenariosReason};
use novomodelo_io::schema_reason::scenarios_external::ScenariosExternalReason;
use novomodelo_io::schema_reason::stages::{StagesReason, WeightSumDefect};
use novomodelo_io::schema_reason::system::SystemReason;
use novomodelo_io::stage_resolve::StageResolveError;
use novomodelo_io::{
    AvailabilityError, ConstraintReason, JsonErrorCategory, JsonSyntaxError, ParseDetail,
    ResidualDerivationReason, SOFTWARE_NAME, SOFTWARE_VERSION, SchemaReason, StateFamily,
    StatisticsWarning,
};
use novomodelo_sddp::cut_selection::CutSelectionConfigError;
use novomodelo_sddp::energy_conversion::EnergyConversionError;
use novomodelo_sddp::policy::{NonFiniteLocation, ResolvedGenericCoefficientsError};
use novomodelo_sddp::production::{FphaCoefficient, FphaFittingError};
use novomodelo_sddp::resolved_parameters::{PerStageBlockCoverageIssue, ResolvedParametersError};
use novomodelo_sddp::validation_reason::{
    BackwardLpSetupReason, BackwardPassReason, BasisPayload, BoundaryDifference,
    ComputedPrerequisite, CutPoolReason, EnumeratedAxis, EvaporationReason, FcfReason,
    FullFcfLoadReason, HorizonReason, InflowResidualWarning, LognormalConflict, LowerBoundReason,
    NodeGraphReason, ParamsReason, PolicyLoadReason, PolicyLoadWarning, ProductionModelReason,
    ReconcileReason, SeasonCycleLabel, SetupReason, SimulatedPool, SolverProfileReason,
    TrainingReason, TrainingSessionReason,
};
use novomodelo_sddp::{
    DroppedSourceDetail, ParOrderDetail, Phase, StoredBasisMisfit, SupersetSummary,
    ValidationReason,
};
use novomodelo_stochastic::{
    CorrelationResolveReason, EstimationReason, ExternalLibraryReason, HistoricalLibraryReason,
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason,
    OpeningTreeDataReason, OpeningTreeMethodReason, ParValidationReason, SeasonAggregationReason,
    UnsupportedNoiseMethodReason,
};

use super::super::super::{DiagnosticText, ErrorText, PayloadText};
use super::super::{PtBr, plural};
use super::{cite, cite_all, entity_type_label, join_ids};

impl PayloadText for PtBr {
    fn parse_detail(&self, detail: &ParseDetail) -> String {
        match detail {
            ParseDetail::Json(error) => json_syntax(error),
            ParseDetail::Parquet(message) => message.clone(),
            ParseDetail::ReportSerialization(error) => {
                format!("falha ao serializar o JSON: {}", error.detail())
            }
        }
    }

    fn schema_reason(&self, reason: &SchemaReason) -> String {
        match reason {
            SchemaReason::Common(reason) => common_reason(reason),
            SchemaReason::Boundary(reason) => boundary_reason(reason),
            SchemaReason::Column(reason) => column_reason(reason),
            SchemaReason::Config(reason) => config_reason(reason),
            SchemaReason::Constraints(reason) => constraints_reason(reason),
            SchemaReason::Expression(finding) => expression_finding(finding),
            SchemaReason::HydroPhysics(reason) => hydro_physics_reason(reason),
            SchemaReason::Hydros(reason) => hydros_reason(reason),
            SchemaReason::Legacy(reason) => legacy_reason(reason),
            SchemaReason::Penalties(reason) => penalties_reason(reason),
            SchemaReason::Production(reason) => production_reason(reason),
            SchemaReason::ScalarParameters(reason) => scalar_parameters_reason(reason),
            SchemaReason::Scenarios(reason) => scenarios_reason(reason),
            SchemaReason::ScenariosExternal(reason) => scenarios_external_reason(reason),
            SchemaReason::Stages(reason) => stages_reason(reason),
            SchemaReason::System(reason) => system_reason(reason),
            SchemaReason::Cited { entity, reason } => {
                format!(
                    "{entity}: {}",
                    self.schema_reason(reason),
                    entity = cite(entity)
                )
            }
            SchemaReason::StageResolve(error) => stage_resolve_error(error),
            SchemaReason::Deserializer(error) => json_syntax(error),
        }
    }

    fn core_validation_error(&self, err: &ValidationError) -> String {
        match err {
            ValidationError::InvalidReference {
                source_entity_type,
                source_id,
                source_name,
                field_name,
                referenced_id,
                expected_type,
            } => {
                let source = EntityKind::ALL
                    .into_iter()
                    .find(|kind| kind.word() == *source_entity_type)
                    .map_or_else(
                        || format!("{} {source_id}", entity_type_label(source_entity_type)),
                        |kind| cite(&EntityLabel::new(kind, source_name.as_deref(), *source_id)),
                    );
                format!(
                    "{source} tem referência inválida no campo '{field_name}': não existe {} com \
                     id {referenced_id}",
                    entity_type_label(expected_type)
                )
            }
            ValidationError::DuplicateId { entity_type, id } => {
                format!("id de {} duplicado: {id}", entity_type_label(entity_type))
            }
            ValidationError::CascadeCycle { cycle_ids } => {
                let ids = join_ids(cycle_ids);
                format!("a cascata de usinas hidrelétricas contém um ciclo: [{ids}]")
            }
            ValidationError::InvalidFillingConfig {
                hydro_id,
                hydro_name,
                reason,
            } => format!(
                "{} tem configuração de filling inválida: {reason}",
                cite(&EntityLabel::hydro(hydro_name, *hydro_id))
            ),
            ValidationError::MissingUnitGroups {
                hydro_id,
                hydro_name,
            } => format!(
                "{} não declara grupos de unidades geradoras: é exigido ao menos um grupo de \
                 unidades geradoras",
                cite(&EntityLabel::hydro(hydro_name, *hydro_id))
            ),
            ValidationError::UnsortedModelTable { table, position } => format!(
                "a tabela {table} não está ordenada pela chave documentada (id, stage_id): a \
                 linha {position} está fora de ordem"
            ),
        }
    }

    fn constraint_reason(&self, reason: &ConstraintReason) -> String {
        match reason {
            ConstraintReason::Findings(entries) => entries
                .iter()
                .map(|entry| {
                    entry.line_at(
                        self.entity(entry.locator(), entry.entity.as_deref())
                            .as_deref(),
                        self.diagnostic(entry.diagnostic()),
                    )
                })
                .collect::<Vec<_>>()
                .join("\n"),
            ConstraintReason::SchemaPhaseIncomplete => reason.to_string(),
            ConstraintReason::SystemBuild(errors) => errors
                .iter()
                .map(|error| self.core_validation_error(error))
                .collect::<Vec<_>>()
                .join("\n"),
            ConstraintReason::EstimationStatsMissing => "o manifesto indica que \
                 inflow_seasonal_stats.parquet está presente, mas system.inflow_models() está \
                 vazio; não há estatísticas fornecidas pelo usuário para a estimação parcial"
                .to_owned(),
            ConstraintReason::EstimationStatsUncovered { hydro_ids } => {
                let ids = join_ids(hydro_ids);
                let (hydros, pronoun) =
                    plural(hydro_ids.len(), ("a UHE", "ela"), ("as UHEs", "elas"));
                format!(
                    "estimação parcial: os coeficientes AR foram estimados para {hydros} \
                     [{ids}], mas inflow_seasonal_stats.parquet não tem linha para {pronoun}; \
                     todas as UHEs com AR estimado devem ter estatísticas fornecidas pelo usuário"
                )
            }
            ConstraintReason::ResidualDerivation(reason) => residual_derivation_reason(reason),
        }
    }

    fn validation_reason(&self, reason: &ValidationReason) -> String {
        validation_reason(reason)
    }

    fn policy_load_warning(&self, warning: &PolicyLoadWarning) -> String {
        policy_load_warning(warning)
    }

    fn statistics_warning(&self, warning: &StatisticsWarning) -> String {
        statistics_warning(warning)
    }

    fn inflow_residual_warning(&self, warning: &InflowResidualWarning) -> String {
        inflow_residual_warning(warning)
    }

    fn boundary_dropped_detail(&self, detail: &DroppedSourceDetail) -> String {
        let mut text = superset_summary(&detail.summary);
        if !detail.groups.is_empty() {
            let groups = detail
                .groups
                .iter()
                .map(|group| {
                    let name = state_family(group.family);
                    let ids = join_ids(&group.ids);
                    match group.span {
                        Some((start, end)) => format!("{name} {ids} @ [{start}, {end})"),
                        None => format!("{name} {ids}"),
                    }
                })
                .collect::<Vec<_>>()
                .join("; ");
            text.push_str("; ids do estudo de origem: ");
            text.push_str(&groups);
        }
        text
    }

    fn par_order_detail(&self, detail: &ParOrderDetail) -> Vec<String> {
        let scheme = match detail.scheme {
            Some(RawSamplingScheme::InSample) => "in_sample",
            Some(RawSamplingScheme::OutOfSample) => "out_of_sample",
            Some(RawSamplingScheme::External) => "external",
            Some(RawSamplingScheme::Historical) => "historical",
            None => "desconhecido",
        };
        let mut lines = Vec::with_capacity(detail.shown.len() + 2);
        lines.push(format!(
            "a ordem do modelo PAR difere da origem em {} {} UHE-período sazonal; cortes \
             carregados sem alteração (esquema de afluência do destino: {scheme})",
            detail.total,
            plural(detail.total, "par", "pares")
        ));
        lines.extend(detail.shown.iter().map(|(hydro, difference)| {
            format!(
                "  {hydro} período sazonal {}: ordem na origem {}, ordem no destino {}",
                difference.season,
                difference.source_order,
                difference.destination_order,
                hydro = cite(hydro)
            )
        }));
        if detail.more > 0 {
            lines.push(format!("... e mais {}", detail.more));
        }
        lines
    }

    fn invalid_correlation_reason(&self, reason: &InvalidCorrelationReason) -> String {
        match reason {
            InvalidCorrelationReason::Resolve(reason) => correlation_resolve_reason(reason),
            InvalidCorrelationReason::Internal(text) => text.clone(),
        }
    }

    fn invalid_par_parameters_reason(&self, reason: &InvalidParParametersReason) -> String {
        match reason {
            InvalidParParametersReason::Validation(reason) => par_validation_reason(reason),
            InvalidParParametersReason::Internal(text) => text.clone(),
        }
    }

    fn insufficient_data_reason(&self, reason: &InsufficientDataReason) -> String {
        match reason {
            InsufficientDataReason::HistoricalLibrary(reason) => historical_library_reason(reason),
            InsufficientDataReason::ExternalLibrary(reason) => external_library_reason(reason),
            InsufficientDataReason::SeasonAggregation(reason) => season_aggregation_reason(reason),
            InsufficientDataReason::Estimation(reason) => estimation_reason(reason),
            InsufficientDataReason::OpeningTree(reason) => opening_tree_data_reason(reason),
            InsufficientDataReason::Internal(text) => text.clone(),
        }
    }

    fn unsupported_noise_method_reason(&self, reason: &UnsupportedNoiseMethodReason) -> String {
        match reason {
            UnsupportedNoiseMethodReason::OpeningTree(reason) => opening_tree_method_reason(reason),
            UnsupportedNoiseMethodReason::Internal(text) => text.clone(),
        }
    }
}

fn correlation_resolve_reason(reason: &CorrelationResolveReason) -> String {
    match reason {
        CorrelationResolveReason::AmbiguousDefaultProfile { profile_count } => format!(
            "nenhum perfil 'default' encontrado e existem {profile_count} perfis; adicione um \
             perfil chamado 'default' ou reduza a um único perfil"
        ),
        CorrelationResolveReason::EntityInSeveralGroups {
            entity_id,
            profile_name,
        } => format!(
            "a entidade com id {entity_id} aparece em mais de um grupo de correlação no perfil \
             '{profile_name}'; os grupos devem ser disjuntos"
        ),
        CorrelationResolveReason::GroupWithoutEntities { group_name } => {
            format!("o grupo de correlação '{group_name}' não tem entidades")
        }
    }
}

fn par_validation_reason(reason: &ParValidationReason) -> String {
    match reason {
        ParValidationReason::ZeroStdWithArOrder { ar_order } => format!(
            "desvio padrão zero com ar_order={ar_order}: o modelo AR exige variância não nula \
             para normalizar os coeficientes"
        ),
    }
}

fn historical_library_reason(reason: &HistoricalLibraryReason) -> String {
    match reason {
        HistoricalLibraryReason::StageWithoutSeason {
            stage_id,
            stage_index,
        } => format!(
            "V2.1: o estágio {stage_id} (índice {stage_index}) tem season_id: None; todos os \
             estágios do estudo devem ter um season_id atribuído"
        ),
        HistoricalLibraryReason::NoCompleteWindow => "nenhuma janela histórica válida \
             encontrada: garanta que o histórico de vazões cubra os períodos sazonais \
             exigidos para pelo menos um ano de início"
            .to_owned(),
        HistoricalLibraryReason::NonFiniteEta {
            value,
            year,
            stage_id,
            hydro_id,
        } => format!(
            "V2.3: a biblioteca histórica contém eta não finito {value} na janela do ano \
             {year}, estágio com id {stage_id}, usina hidrelétrica com id {hydro_id}"
        ),
    }
}

fn external_library_reason(reason: &ExternalLibraryReason) -> String {
    match reason {
        ExternalLibraryReason::EntityWithoutRows { class, entity_id } => format!(
            "V3.2: a biblioteca externa de {class} não tem dados para {class} {entity_id}; a \
             entidade tem zero linhas no arquivo externo"
        ),
        ExternalLibraryReason::StageWithoutRows { class, stage_index } => format!(
            "V3.3: a biblioteca externa de {class} não tem linhas para o estágio \
             {stage_index}; todo estágio do estudo deve ter pelo menos uma linha"
        ),
        ExternalLibraryReason::StageRowsNotMultipleOfEntities {
            class,
            row_count,
            stage_index,
            entity_count,
        } => format!(
            "V3.4: a biblioteca externa de {class} tem {row_count} {rows} para o estágio \
             {stage_index}, o que não é exatamente divisível por {entity_count} {entities}; \
             cada estágio deve ter um número inteiro de cenários",
            rows = plural(*row_count, "linha", "linhas"),
            entities = plural(*entity_count, "entidade", "entidades")
        ),
        ExternalLibraryReason::NonFiniteEta {
            class,
            stage_index,
            scenario,
            entity_index,
            value,
        } => format!(
            "V3.7: a biblioteca externa de {class} contém eta não finito no estágio \
             {stage_index}, cenário {scenario}, entidade {entity_index} (valor = {value})"
        ),
    }
}

fn season_aggregation_reason(reason: &SeasonAggregationReason) -> String {
    match reason {
        SeasonAggregationReason::DateWithoutSeason { date, entity_id } => format!(
            "a data de observação {date} da entidade {entity_id} não corresponde a nenhum \
             intervalo de datas de estágio nem a nenhuma definição de período sazonal"
        ),
    }
}

fn estimation_reason(reason: &EstimationReason) -> String {
    match reason {
        EstimationReason::TooFewSeasonObservations {
            entity_id,
            stage_id,
            observation_count,
        } => format!(
            "o período sazonal da entidade {entity_id} mapeado para o estágio {stage_id} tem \
             {observation_count} observação(ões); são necessárias pelo menos 2 para estimar o \
             desvio padrão"
        ),
        EstimationReason::TooFewObservationsForAnnualAverage {
            entity_id,
            observation_count,
        } => format!(
            "a entidade {entity_id} tem {observation_count} observação(ões); são necessárias \
             pelo menos 13 para formar uma média móvel de 12 meses"
        ),
        EstimationReason::NoSeasonalStatsForCorrelation => "seasonal_stats está vazio, mas \
             hydro_ids não está; não é possível estimar a correlação sem estatísticas sazonais"
            .to_owned(),
    }
}

fn opening_tree_data_reason(reason: &OpeningTreeDataReason) -> String {
    match reason {
        OpeningTreeDataReason::GroupStageExceedsFirstStageOpenings {
            stage_id,
            openings,
            first_stage_id,
            first_stage_openings,
        } => format!(
            "o estágio {stage_id} tem {openings} {noun}, mas compartilha um grupo de ruído \
             com o estágio {first_stage_id}, que tem {first_stage_openings}; um estágio não \
             pode ter mais aberturas do que o primeiro estágio do seu grupo de ruído: reduza \
             num_openings do estágio {stage_id} em stages.json para {first_stage_openings}",
            noun = plural(*openings, "abertura", "aberturas")
        ),
    }
}

fn opening_tree_method_reason(reason: &OpeningTreeMethodReason) -> String {
    match reason {
        OpeningTreeMethodReason::SelectiveNotGenerated => "a amostragem seletiva/representativa \
             não é suportada pelo gerador da árvore de aberturas; forneça uma árvore \
             pré-construída"
            .to_owned(),
    }
}

fn state_family(family: Option<StateFamily>) -> &'static str {
    match family {
        Some(StateFamily::HydroStorage) => "storage",
        Some(StateFamily::HydroInflowLag) => "inflow-lag",
        Some(StateFamily::HydroTransitBucket) => "transit-bucket",
        Some(StateFamily::AnticipatedThermalState) => "anticipated",
        None => "other-identity",
    }
}

fn superset_summary(summary: &SupersetSummary) -> String {
    let per_family = summary
        .per_family
        .iter()
        .map(|(family, count)| format!("{}: {count}", state_family(*family)))
        .collect::<Vec<_>>()
        .join(", ");
    let (slots, verb) = plural(
        summary.total,
        ("slot", "precifica"),
        ("slots", "precificam"),
    );
    format!(
        "{} {slots} da origem {verb} entidades que este estudo não modela ({per_family})",
        summary.total
    )
}

fn policy_load_warning(warning: &PolicyLoadWarning) -> String {
    match warning {
        PolicyLoadWarning::ManifestUnverifiable {
            source_slots,
            current_slots,
        } => format!(
            "manifesto de entidades ausente (slots da origem: {source_slots}, slots atuais: \
             {current_slots}); não foi possível verificar a identidade dos slots, e a \
             verificação usa apenas state_dimension"
        ),
        PolicyLoadWarning::DormantSlotActivated {
            index,
            slot: (entity_type, entity_id, subindex),
        } => format!(
            "o slot {index} (entity_type={entity_type}, entity_id={entity_id}, \
             subindex={subindex}) estava inativo na política de origem, mas está ativo no estudo \
             atual; o seu corte é carregado"
        ),
        PolicyLoadWarning::UnusedStoredBases(unused) => {
            let misfit = match unused.first_reason {
                StoredBasisMisfit::Columns { expected, found } => {
                    format!(
                        "{found} {}, o PL tem {expected}",
                        plural(found, "coluna", "colunas")
                    )
                }
                StoredBasisMisfit::Rows { expected, found } => {
                    format!(
                        "{found} {}, o PL espera {expected}",
                        plural(found, "linha", "linhas")
                    )
                }
                StoredBasisMisfit::BasicCount { expected, found } => {
                    format!(
                        "{found} {} para {expected} {}",
                        plural(found, "entrada básica", "entradas básicas"),
                        plural(expected, "linha", "linhas")
                    )
                }
                StoredBasisMisfit::UnmappedSlot { slot } => {
                    format!("uma linha de corte no slot {slot}, que não contém corte carregado")
                }
            };
            format!(
                "bases armazenadas não usadas: {} de {} não são compatíveis com o PL atual \
                 (primeira: nó {}, {misfit}); uma base armazenada só é usada quando o seu número \
                 de colunas é igual ao do PL, o seu número de linhas é igual ao número de linhas \
                 do modelo do PL mais o das suas linhas de corte registradas, o seu número de \
                 entradas básicas é igual ao seu número de linhas e todo slot registrado de \
                 linha de corte contém um corte carregado; a política foi treinada com um PL \
                 diferente",
                unused.count, unused.total, unused.first_node
            )
        }
    }
}

fn statistics_warning(warning: &StatisticsWarning) -> String {
    match warning {
        StatisticsWarning::ExcludedScenarios {
            iteration: None,
            scenario_ids,
        } => {
            let n = scenario_ids.len();
            format!(
                "as estatísticas excluem {} {}, {} falta um arquivo de saída que outros cenários têm",
                plural(n, "o cenário", "os cenários"),
                join_ids(scenario_ids),
                plural(n, "no qual", "nos quais"),
            )
        }
        StatisticsWarning::ExcludedScenarios {
            iteration: Some(i),
            scenario_ids,
        } => {
            let n = scenario_ids.len();
            format!(
                "as estatísticas da iteração {i} excluem {} {}, {} falta um arquivo de saída que outras simulações forward têm",
                plural(n, "a simulação forward", "as simulações forward"),
                join_ids(scenario_ids),
                plural(n, "na qual", "nas quais"),
            )
        }
        StatisticsWarning::AbsentFamily {
            iteration: None,
            subpath,
        } => format!(
            "nenhum cenário tem arquivo de saída em {subpath}, então a sua tabela de estatísticas não é gravada"
        ),
        StatisticsWarning::AbsentFamily {
            iteration: Some(i),
            subpath,
        } => format!(
            "nenhuma simulação forward da iteração {i} tem arquivo de saída em {subpath}, então a sua tabela de estatísticas não é gravada"
        ),
    }
}

fn inflow_residual_warning(warning: &InflowResidualWarning) -> String {
    let key = format!(
        "modeling.inflow_residual.distribution = \"{}\"",
        InflowResidualDistribution::Lognormal3p.as_str()
    );
    match warning {
        InflowResidualWarning::NonpositiveSeasonalMeans { named, unnamed } => {
            let mut items: Vec<String> = named
                .iter()
                .map(|item| {
                    let periods: Vec<String> = [
                        ("período sazonal", "períodos sazonais", &item.seasons),
                        ("estágio", "estágios", &item.stages),
                    ]
                    .into_iter()
                    .filter(|(_, _, list)| !list.is_empty())
                    .map(|(singular, plural, list)| {
                        let kind = if matches!(list.as_slice(), [(start, end)] if start == end) {
                            singular
                        } else {
                            plural
                        };
                        format!("{kind} {}", ranges(list))
                    })
                    .collect();
                    format!("{} ({})", cite(&item.hydro), periods.join("; "))
                })
                .collect();
            if *unnamed > 0 {
                items.push(format!("e mais {unnamed}"));
            }
            format!(
                "{key}: a afluência média sazonal é <= 0 em {}; nesses pontos a afluência usa o \
                 resíduo normal sempre que a sua média condicional não é positiva",
                items.join(", ")
            )
        }
        InflowResidualWarning::NegativeInflowPossible => format!(
            "{key} com modeling.inflow_non_negativity.method = \"none\": uma afluência que usa o \
             resíduo normal pode ser negativa"
        ),
    }
}

fn ranges(ranges: &[(usize, usize)]) -> String {
    ranges
        .iter()
        .map(|&(start, end)| {
            if start == end {
                start.to_string()
            } else {
                format!("{start}-{end}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn validation_reason(reason: &ValidationReason) -> String {
    match reason {
        ValidationReason::Internal(text) => text.clone(),
        ValidationReason::Setup(reason) => setup_reason(reason),
        ValidationReason::Params(reason) => params_reason(reason),
        ValidationReason::NodeGraph(reason) => node_graph_reason(reason),
        ValidationReason::Horizon(reason) => horizon_reason(reason),
        ValidationReason::ProductionModel(reason) => production_model_reason(reason),
        ValidationReason::Evaporation(reason) => evaporation_reason(reason),
        ValidationReason::PolicyLoad(reason) => policy_load_reason(reason),
        ValidationReason::FullFcfLoad(reason) => full_fcf_load_reason(reason),
        ValidationReason::SolverProfile(reason) => solver_profile_reason(reason),
        ValidationReason::Reconcile(reason) => reconcile_reason(reason),
        ValidationReason::BackwardPass(reason) => backward_pass_reason(reason),
        ValidationReason::BackwardLpSetup(reason) => backward_lp_setup_reason(reason),
        ValidationReason::Training(reason) => training_reason(reason),
        ValidationReason::TrainingSession(reason) => training_session_reason(reason),
        ValidationReason::LowerBound(reason) => lower_bound_reason(reason),
        ValidationReason::CutPool(reason) => cut_pool_reason(reason),
        ValidationReason::Fcf(reason) => fcf_reason(reason),
    }
}

fn policy_checkpoint_remedy_pt_br() -> String {
    format!(
        "execute novamente o programa que o produziu com {SOFTWARE_NAME} {SOFTWARE_VERSION}; \
         para uma política de fronteira convertida, converta-a novamente"
    )
}

fn season_cycle_label(label: SeasonCycleLabel) -> &'static str {
    match label {
        SeasonCycleLabel::Monthly => "mensal",
        SeasonCycleLabel::Weekly => "semanal",
        SeasonCycleLabel::Custom => "personalizado",
        SeasonCycleLabel::Absent => "ausente",
        SeasonCycleLabel::Unknown => "desconhecido",
    }
}

fn boundary_difference(difference: &BoundaryDifference) -> String {
    match difference {
        BoundaryDifference::StateDimension {
            checkpoint,
            boundary,
        } => {
            format!("dimensão do estado ({checkpoint:?} no checkpoint, {boundary:?} na fronteira)")
        }
        BoundaryDifference::SlotCount {
            checkpoint,
            boundary,
        } => format!("número de slots ({checkpoint:?} no checkpoint, {boundary:?} na fronteira)"),
        BoundaryDifference::Role {
            slot,
            checkpoint,
            boundary,
        } => format!(
            "papel do slot {slot} ({checkpoint:?} no checkpoint, {boundary:?} na fronteira)"
        ),
        BoundaryDifference::ActiveFlag {
            slot,
            checkpoint,
            boundary,
        } => format!(
            "indicador de atividade do slot {slot} ({checkpoint:?} no checkpoint, {boundary:?} na \
             fronteira)"
        ),
        BoundaryDifference::Intercept {
            slot,
            checkpoint,
            boundary,
        } => format!(
            "termo independente do slot {slot} ({checkpoint:?} no checkpoint, {boundary:?} na \
             fronteira)"
        ),
        BoundaryDifference::Coefficient {
            slot,
            index,
            checkpoint,
            boundary,
        } => format!(
            "coeficiente {index} do slot {slot} ({checkpoint:?} no checkpoint, {boundary:?} na \
             fronteira)"
        ),
    }
}

// RATIONALE: one arm per policy-load-reason variant, so a new variant fails to compile here.
#[allow(clippy::too_many_lines)]
fn policy_load_reason(reason: &PolicyLoadReason) -> String {
    match reason {
        PolicyLoadReason::CheckpointPredatesSelfDescribingCuts { pool } => format!(
            "o checkpoint da política é anterior aos cortes autodescritivos (o cuts/<pool>.bin do \
             conjunto {pool} não traz cost_scale_factor); {}",
            policy_checkpoint_remedy_pt_br()
        ),
        PolicyLoadReason::CostScaleFactorInvalid { pool, factor } => format!(
            "o conjunto {pool} do checkpoint da política registra cost_scale_factor {factor}, que \
             não é um número finito positivo; {}",
            policy_checkpoint_remedy_pt_br()
        ),
        PolicyLoadReason::StateDimensionMismatch { policy, current } => format!(
            "incompatibilidade de state_dimension da política: a política tem {policy}, o sistema \
             atual tem {current} (uma causa comum é uma incompatibilidade na profundidade do \
             estado de defasagem)"
        ),
        PolicyLoadReason::NumStagesMismatch { policy, current } => format!(
            "incompatibilidade de num_stages da política: a política tem {policy}, o sistema \
             atual tem {current}"
        ),
        PolicyLoadReason::PoolCountMismatch { policy, current } => format!(
            "incompatibilidade de n_pools da política: a política tem {policy}, o sistema atual \
             tem {current}"
        ),
        PolicyLoadReason::GraphNodeCountMismatch { source, current } => format!(
            "incompatibilidade na contagem de nós do manifesto do grafo: a origem tem {source} \
             {nodes}, o estudo atual tem {current}",
            nodes = plural(*source, "nó", "nós")
        ),
        PolicyLoadReason::GraphNodeMismatch {
            index,
            source: (source_id, source_stage_id, source_pool_id),
            current: (current_id, current_stage_id, current_pool_id),
        } => format!(
            "incompatibilidade no nó {index} do manifesto do grafo: origem (id={source_id}, \
             stage_id={source_stage_id}, pool_id={source_pool_id}) != atual (id={current_id}, \
             stage_id={current_stage_id}, pool_id={current_pool_id})"
        ),
        PolicyLoadReason::GraphEdgeCountMismatch { source, current } => format!(
            "incompatibilidade na contagem de arestas do manifesto do grafo: a origem tem \
             {source} {edges}, o estudo atual tem {current}",
            edges = plural(*source, "aresta", "arestas")
        ),
        PolicyLoadReason::GraphEdgeMismatch {
            index,
            source: (source_from, source_to),
            current: (current_from, current_to),
        } => format!(
            "incompatibilidade na aresta {index} do manifesto do grafo: origem ({source_from} -> \
             {source_to}) != atual ({current_from} -> {current_to})"
        ),
        PolicyLoadReason::ManifestLengthMismatch { source, current } => format!(
            "incompatibilidade no tamanho do manifesto de entidades: a origem tem {source} \
             {slots}, o estudo atual tem {current}",
            slots = plural(*source, "slot", "slots")
        ),
        PolicyLoadReason::SlotIdentityMismatch {
            index,
            source: (source_type, source_id, source_subindex),
            current: (current_type, current_id, current_subindex),
        } => format!(
            "incompatibilidade de identidade de entidade no slot {index}: origem \
             (entity_type={source_type}, entity_id={source_id}, subindex={source_subindex}) != \
             atual (entity_type={current_type}, entity_id={current_id}, \
             subindex={current_subindex}); o coeficiente do corte neste slot se associaria à \
             variável de estado errada"
        ),
        PolicyLoadReason::NoBoundaryDate { case } => format!(
            "caso {}: o estudo não declara nenhum estágio não negativo, portanto não tem uma \
             data de fronteira que sirva de referência para carregar uma política de fronteira",
            case.display()
        ),
        PolicyLoadReason::BoundaryPredatesSelfDescribingCuts { path } => format!(
            "o checkpoint da política de fronteira em {} é anterior aos cortes autodescritivos (o \
             cuts/<pool>.bin resolvido não traz cost_scale_factor); {}",
            path.display(),
            policy_checkpoint_remedy_pt_br()
        ),
        PolicyLoadReason::BoundaryCheckpointUndated { path } => format!(
            "o checkpoint da política de fronteira em {} não traz priced_state_date em nenhum \
             conjunto (um conjunto gravado antes de as datas de precificação serem registradas); \
             {}",
            path.display(),
            policy_checkpoint_remedy_pt_br()
        ),
        PolicyLoadReason::NoPoolAtBoundaryDate {
            path,
            boundary_date,
            available,
        } => {
            let available = if available.is_empty() {
                "nenhum".to_owned()
            } else {
                available
                    .iter()
                    .map(|(pool, priced)| format!("(conjunto {pool}, precificado em {priced})"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            format!(
                "política de fronteira em {}: nenhum conjunto está precificado na data de \
                 fronteira do estudo {boundary_date} (disponíveis: {available}); copie o arquivo \
                 cuts/ da execução de origem precificado em {boundary_date} para junto do seu \
                 manifest.bin, ou use uma origem cujo horizonte alcance essa data",
                path.display()
            )
        }
        PolicyLoadReason::SeveralPoolsAtBoundaryDate {
            path,
            boundary_date,
            pool_ids,
        } => format!(
            "política de fronteira em {}: mais de um conjunto está precificado na data de \
             fronteira do estudo {boundary_date} (conjuntos {pool_ids:?}); a injeção da fronteira \
             exige uma origem precificada única",
            path.display()
        ),
        PolicyLoadReason::BoundaryCheckpointUnreadable { path, source } => format!(
            "falha ao ler o checkpoint da política de fronteira em {}: {}",
            path.display(),
            PtBr.output_error(source)
        ),
        PolicyLoadReason::BoundaryManifestMissing {
            path,
            boundary_date,
        } => format!(
            "a política de fronteira em {} não tem manifest.bin; copie o diretório da política da \
             execução de origem, ou ao menos o seu manifest.bin e o arquivo cuts/ precificado em \
             {boundary_date}",
            path.display()
        ),
        PolicyLoadReason::BoundaryDirectoryMissing {
            path,
            boundary_date,
        } => format!(
            "a política de fronteira em {} não existe; aponte policy.boundary.path para o \
             diretório da política da execução de origem (o seu manifest.bin e o arquivo cuts/ \
             precificado em {boundary_date} bastam)",
            path.display()
        ),
        PolicyLoadReason::BoundaryPredatesSeasonDescriptor { path } => format!(
            "o checkpoint da política de fronteira em {} é anterior ao descritor sazonal (o seu \
             manifesto não traz ciclo sazonal nem ordens do modelo PAR); {}",
            path.display(),
            policy_checkpoint_remedy_pt_br()
        ),
        PolicyLoadReason::SeasonCycleMismatch {
            path,
            study,
            source,
        } => format!(
            "política de fronteira em {}: incompatibilidade no ciclo sazonal (ciclo do estudo: \
             {}, ciclo da origem: {})",
            path.display(),
            season_cycle_label(*study),
            season_cycle_label(*source)
        ),
        PolicyLoadReason::SeasonCountMismatch {
            path,
            study,
            source,
        } => format!(
            "política de fronteira em {}: incompatibilidade na contagem de períodos sazonais (o \
             estudo tem {study} {}, a origem tem {source})",
            path.display(),
            plural(*study, "período sazonal", "períodos sazonais")
        ),
        PolicyLoadReason::HydroMissingFromBoundarySeasons { path, hydro } => format!(
            "política de fronteira em {}: {hydro} tem, no estudo atual, um item de período \
             sazonal/ordem do modelo PAR para a afluência modelada, mas nenhum na origem da \
             fronteira (a fronteira foi ajustada com um conjunto diferente de processos de \
             afluência)",
            path.display(),
            hydro = cite(hydro)
        ),
        PolicyLoadReason::ParOrderCountMismatch {
            path,
            hydro,
            study,
            source,
        } => format!(
            "política de fronteira em {}: {hydro} traz {study} {} no estudo atual, mas \
             {source} na origem da fronteira",
            path.display(),
            plural(*study, "ordem do modelo PAR", "ordens do modelo PAR"),
            hydro = cite(hydro)
        ),
        PolicyLoadReason::BoundaryPlantsNotPriced { hydros } => {
            format!(
                "a política de fronteira não precifica {names}; ela foi treinada com um \
                 conjunto diferente de usinas",
                names = cite_all(hydros)
            )
        }
        PolicyLoadReason::BoundaryLagCoefficientsMissing { missing } => {
            let names = missing
                .iter()
                .map(|(hydro, depth)| {
                    format!(
                        "{hydro} na profundidade de defasagem {depth}",
                        hydro = cite(hydro)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "a política de fronteira não tem coeficiente de defasagem de afluência para \
                 {names}: a fronteira é incompatível com a profundidade de defasagem do estudo \
                 atual"
            )
        }
        PolicyLoadReason::BoundaryPoolSharedByNodes { path } => format!(
            "política de fronteira em {}: uma origem de fronteira deve ser um conjunto final de \
             um único nó; o conjunto resolvido é compartilhado por vários nós",
            path.display()
        ),
        PolicyLoadReason::BoundaryStateDimensionMismatch { policy, current } => format!(
            "incompatibilidade de state_dimension da política de fronteira: a política tem \
             {policy}, o sistema atual tem {current} (uma causa comum é uma incompatibilidade na \
             profundidade do estado de defasagem); um manifesto de entidades ausente não pode ser \
             reconciliado por slot, portanto uma dimensão do estado diferente não pode ser \
             resolvida"
        ),
        PolicyLoadReason::BoundarySuperset { path, summary } => format!(
            "a política de fronteira em {} é um superconjunto: {}; consulte o relatório de \
             reconciliação ou defina policy.boundary.strict = false",
            path.display(),
            superset_summary(summary)
        ),
        PolicyLoadReason::ResumeBoundaryChanged {
            terminal_idx,
            difference,
        } => format!(
            "a retomada exige a policy.boundary e o modeling.cost_scale_factor usados pela \
             execução interrompida: o conjunto de fronteira (conjunto {terminal_idx}) difere do \
             conjunto do checkpoint em {}; retome com essa policy.boundary e essa escala de custo \
             ou continue com policy.mode = warm_start",
            boundary_difference(difference)
        ),
    }
}

fn simulated_pool(pool: SimulatedPool) -> String {
    match pool {
        SimulatedPool::Pool(id) => format!("o conjunto {id}"),
        SimulatedPool::Boundary => "o conjunto da policy.boundary".to_owned(),
    }
}

fn iteration_window<N: Copy + PartialEq + From<u8> + std::fmt::Display>(count: N) -> String {
    plural(
        count,
        "da última iteração".to_owned(),
        format!("das últimas {count} iterações"),
    )
}

fn full_fcf_load_reason(reason: &FullFcfLoadReason) -> String {
    match reason {
        FullFcfLoadReason::TrialStatesForUnknownPool { pool } => format!(
            "conjunto {pool}: estados visitados armazenados para um conjunto que o estudo não tem"
        ),
        FullFcfLoadReason::TrialStateDimensionMismatch {
            pool,
            stored,
            dimension,
        } => format!(
            "conjunto {pool}: os estados visitados armazenados têm {stored} valores; o conjunto \
             do estudo tem {dimension}"
        ),
        FullFcfLoadReason::ResumeForwardPassesDiffer {
            run_passes,
            stored_passes,
        } => format!(
            "a retomada exige o número de simulações forward com que o checkpoint foi gravado: \
             training.selection.forward_passes é {run_passes} nesta execução e {stored_passes} no \
             checkpoint; defina-o como {stored_passes} ou continue com policy.mode = warm_start"
        ),
        FullFcfLoadReason::ResumeWithoutStateHistory => "a retomada exige o histórico de estados \
             visitados de training.cut_selection.selection.method = level1; o checkpoint não traz \
             nenhum (foi gravado por uma execução sem level1 nem exports.states); continue com \
             policy.mode = warm_start ou treine novamente"
            .to_owned(),
        FullFcfLoadReason::ResumeNeedsWholeStateHistory { stored } => format!(
            "a retomada exige todos os estados visitados da execução sob \
             training.cut_selection.selection.method = level1 sem lookback_iterations; o \
             checkpoint contém somente os {stored_phrase}; defina \
             lookback_iterations como no máximo {stored} ou continue com policy.mode = warm_start",
            stored_phrase = iteration_window(*stored)
        ),
        FullFcfLoadReason::ResumeStateWindowTooShort { window, stored } => format!(
            "a retomada exige os estados visitados {window_phrase} \
             (training.cut_selection.selection.lookback_iterations = {window}); o checkpoint \
             contém somente os {stored_phrase}; defina lookback_iterations como no \
             máximo {stored} ou continue com policy.mode = warm_start",
            window_phrase = iteration_window(window.get()),
            stored_phrase = iteration_window(*stored)
        ),
        FullFcfLoadReason::ResumeWithoutBindingCounters { reader } => format!(
            "a retomada exige os contadores de atividade na solução lidos por {reader}; o \
             checkpoint não traz nenhum (foi gravado por uma execução sem max_active_per_stage nem \
             o método dynamic); continue com policy.mode = warm_start ou treine novamente"
        ),
        FullFcfLoadReason::ResumeBasisStoreIncomplete => "a retomada exige um checkpoint \
             completo; as bases por cenário do checkpoint não estão completas (foi gravado quando \
             uma execução falhou); retome a partir do último checkpoint completo ou continue com \
             policy.mode = warm_start"
            .to_owned(),
        FullFcfLoadReason::DynamicCutSetAllOverInactiveCuts { pool, held, active } => format!(
            "training.cut_selection.selection.method = dynamic não pode simular \
             simulation.cut_set = all sobre esta política: {} contém {held} cortes, dos quais \
             {active} estão ativos (a política foi gravada por uma execução que desativa cortes), \
             e uma resolução preguiçosa (lazy) com o método dynamic lê somente os cortes ativos; \
             defina simulation.cut_set = active ou use o método level1",
            simulated_pool(*pool)
        ),
    }
}

fn reconcile_reason(reason: &ReconcileReason) -> String {
    match reason {
        ReconcileReason::SourceIntervalStartUndecodable {
            entity_id,
            subindex,
            interval_start,
        } => format!(
            "o slot de origem da família forward da política de fronteira (entity_id={entity_id}, \
             subindex={subindex}) tem interval_start {interval_start} não decodificável"
        ),
        ReconcileReason::SourceIntervalEndUndecodable {
            entity_id,
            subindex,
            interval_end,
        } => format!(
            "o slot de origem da família forward da política de fronteira (entity_id={entity_id}, \
             subindex={subindex}) tem interval_end {interval_end} não decodificável"
        ),
        ReconcileReason::SourceIntervalNonPositive {
            entity_id,
            subindex,
            interval_start,
            interval_end,
        } => format!(
            "o slot de origem da família forward da política de fronteira (entity_id={entity_id}, \
             subindex={subindex}) tem um intervalo de entrega não positivo: \
             interval_start={interval_start}, interval_end={interval_end}"
        ),
        ReconcileReason::StoragePlantNotPriced { hydro } => format!(
            "a política de fronteira não precifica a {hydro}; ela foi treinada com um conjunto \
             diferente de usinas",
            hydro = cite(hydro)
        ),
        ReconcileReason::LagCoefficientMissing { hydro, depth } => {
            format!(
                "a política de fronteira não tem coeficiente de defasagem de afluência para a {hydro} \
             na profundidade de defasagem {depth}: a fronteira é incompatível com a profundidade \
             de defasagem do estudo atual",
                hydro = cite(hydro)
            )
        }
        ReconcileReason::LagReferenceDateDiffers {
            hydro,
            depth,
            boundary,
            current,
        } => format!(
            "o coeficiente de defasagem de afluência da política de fronteira para a {hydro} na \
             profundidade de defasagem {depth} referencia um passado diferente daquele do \
             estudo atual: fronteira {boundary}, atual {current}",
            hydro = cite(hydro)
        ),
        ReconcileReason::TargetIntervalStartUndecodable {
            entity_id,
            subindex,
            interval_start,
        } => format!(
            "o slot de destino da família forward da política de fronteira (entity_id={entity_id}, \
             subindex={subindex}) tem interval_start {interval_start} não decodificável"
        ),
        ReconcileReason::TargetIntervalEndUndecodable {
            entity_id,
            subindex,
            interval_end,
        } => format!(
            "o slot de destino da família forward da política de fronteira (entity_id={entity_id}, \
             subindex={subindex}) tem interval_end {interval_end} não decodificável"
        ),
    }
}

fn backward_pass_reason(reason: &BackwardPassReason) -> String {
    match reason {
        BackwardPassReason::NonUniformWorkerCount {
            local_workers,
            min,
            max,
        } => format!(
            "n_workers_local não uniforme entre os processos (ranks MPI): local={local_workers}, \
             mínimo={min}, máximo={max}; todos os processos devem ser executados com o mesmo \
             valor de --threads"
        ),
        BackwardPassReason::VisitBoundOverflow {
            pool_id,
            routed,
            iteration,
            stride,
        } => format!(
            "estouro do limite de visitas: o conjunto {pool_id} recebeu {routed} estados \
             visitados na iteração {iteration}, excedendo seu passo de recebimento de cortes de \
             {stride}. O passo é um piso estatístico sob a ramificação amostrada \
             (pool_cut_stride), não uma garantia; um corte com forward_pass_index >= passo \
             endereçaria o bloco de slots da iteração seguinte, corrompendo a identidade do \
             slot. A ramificação realizada nesta iteração excedeu a margem configurada — a \
             rejeição é reproduzível (determinística para uma mesma semente); aumentar \
             forward_passes altera a margem de uma execução futura, mas os cortes desta execução \
             não podem ser admitidos silenciosamente."
        ),
    }
}

fn backward_lp_setup_reason(reason: &BackwardLpSetupReason) -> String {
    match reason {
        BackwardLpSetupReason::ExternalNodeClassWithoutLibrary {
            node_id,
            stage,
            column,
            class,
        } => {
            let class = class.as_str();
            format!(
                "o nó externo enumerado {node_id} no estágio {stage} realiza a coluna de \
                 cenários {column} para a classe {class}, mas nenhuma biblioteca externa de \
                 cenários da classe {class} está presente"
            )
        }
    }
}

fn training_reason(reason: &TrainingReason) -> String {
    match reason {
        TrainingReason::BasisPayloadExceedsMpiCount { operation, payload } => match payload {
            BasisPayload::RootBroadcast => {
                format!(
                    "{operation}: a carga útil do processo (rank) 0 não cabe em uma contagem i32"
                )
            }
            BasisPayload::Gathered { rank, node } => format!(
                "{operation}: a carga útil da base do processo (rank) {rank} no nó {node} não cabe \
                 em uma contagem i32"
            ),
        },
    }
}

fn training_session_reason(reason: &TrainingSessionReason) -> String {
    match reason {
        TrainingSessionReason::EnumeratedInteriorBranchingAcrossRanks { node_id } => format!(
            "o treinamento enumerado com dois ou mais processos (ranks) exige um grafo sem \
             ramificação interior (um tronco determinístico + leque terminal): o nó {node_id} é \
             um nó não folha que não é compartilhado por todos os caminhos da raiz à folha — o \
             intercâmbio de estados por processo do forward enumerado é omitido para ele, de modo \
             que o backward replicado geraria cortes sobre um estado de entrada zerado em qualquer \
             processo que nunca o visite, enquanto a correção do intercâmbio de estados dos nós \
             interiores não for feita"
        ),
    }
}

fn lower_bound_reason(reason: &LowerBoundReason) -> String {
    match reason {
        LowerBoundReason::SeveralRootNodes => "limite inferior: o estágio 0 contém mais de um nó; \
             avaliar a raiz exige uma fonte de raiz reservada para P(root→n) entre nós irmãos, \
             ainda não construída"
            .to_owned(),
    }
}

fn cut_pool_reason(reason: &CutPoolReason) -> String {
    match reason {
        CutPoolReason::ResumedPrefixSlotEmpty { slot, prefix } => format!(
            "o slot {slot} está dentro do prefixo protegido de {prefix}, mas não contém nenhum \
             registro"
        ),
    }
}

fn fcf_reason(reason: &FcfReason) -> String {
    match reason {
        FcfReason::PoolRecordsRefused { pool, reason } => {
            format!("conjunto {pool}: {}", cut_pool_reason(reason))
        }
        FcfReason::NoPoolCuts { context } => format!("{context}: stage_results está vazio"),
        FcfReason::InconsistentStateDimension {
            context,
            stage,
            found,
            expected,
            first_stage,
        } => format!(
            "{context}: state_dimension inconsistente: o estágio {stage} tem {found}, esperado \
             {expected} (do estágio {first_stage})"
        ),
    }
}

fn production_model_reason(reason: &ProductionModelReason) -> String {
    match reason {
        ProductionModelReason::ComputedStageUncovered { hydro, stage } => format!(
            "{hydro} tem source: \"computed\", mas nenhum \
             FphaColumnLayout cobre o estágio {stage} em hydro_production_models.json",
            hydro = cite(hydro)
        ),
        ProductionModelReason::ComputedPrerequisiteMissing { hydro, missing } => {
            let missing = match missing {
                ComputedPrerequisite::GeometryData => "dados de geometria do reservatório",
                ComputedPrerequisite::Tailrace
                | ComputedPrerequisite::HydraulicLosses
                | ComputedPrerequisite::Efficiency => missing.as_str(),
            };
            format!(
                "{hydro} tem source: \"computed\", mas não tem \
                 {missing}. O ajuste da FPHA com source: \"computed\" exige tailrace, \
                 hydraulic_losses, efficiency e dados de geometria do reservatório.",
                hydro = cite(hydro)
            )
        }
        ProductionModelReason::FphaWithoutConfigEntry { hydro } => format!(
            "{hydro} tem generation_model: \"fpha\" em hydros.json, \
             mas não tem nenhum item em hydro_production_models.json. Adicione um item com \
             source: \"precomputed\" para especificar a origem dos hiperplanos.",
            hydro = cite(hydro)
        ),
        ProductionModelReason::NoHyperplaneRowsForStage { hydro, stage } => format!(
            "{hydro} está configurada como FPHA, mas não tem linhas \
             de hiperplanos em fpha_hyperplanes.parquet para o estágio {stage} (nem linhas \
             globais para todos os estágios).",
            hydro = cite(hydro)
        ),
        ProductionModelReason::NoPositiveTurbinedCoefficient { hydro, stage } => format!(
            "{hydro}, estágio {stage}: nenhum hiperplano tem \
             gamma_q > 0, então a geração não dependeria da vazão turbinada",
            hydro = cite(hydro)
        ),
        ProductionModelReason::TurbinedCoefficientNegative {
            hydro,
            plane,
            stage,
            gamma_q,
        } => format!(
            "{hydro}, plano {plane}, estágio {stage}: gamma_q deve \
             ser >= 0 (mais vazão turbinada não pode diminuir a geração); recebido gamma_q = \
             {gamma_q}",
            hydro = cite(hydro)
        ),
        ProductionModelReason::CorrectionFactorOutOfRange {
            hydro,
            plane,
            stage,
            kappa,
        } => format!(
            "{hydro}, plano {plane}, estágio {stage}: kappa deve \
             estar em (0, 1] (faixa do fator de correção); recebido kappa = {kappa}",
            hydro = cite(hydro)
        ),
        ProductionModelReason::ProductivityOverride(source) => PtBr.load_error(source),
        ProductionModelReason::FphaFitting(source) => fpha_fitting_error(source),
        ProductionModelReason::DownstreamForebayUnreadable { hydro, source } => format!(
            "{hydro} não consegue ler a tabela de nível de montante \
             da UHE a jusante: {}",
            fpha_fitting_error(source),
            hydro = cite(hydro)
        ),
    }
}

fn fpha_fitting_error(err: &FphaFittingError) -> String {
    match err {
        FphaFittingError::InsufficientPoints { .. }
        | FphaFittingError::NonMonotonicVolume { .. }
        | FphaFittingError::NonMonotonicHeight { .. }
        | FphaFittingError::UncoveredFittingWindow { .. } => err.to_string(),
        FphaFittingError::EmptyFittingWindow {
            hydro,
            v_min,
            v_max,
        } => format!(
            "{hydro}: a janela de ajuste fica vazia depois de resolvida: \
             v_min={v_min} >= v_max={v_max}",
            hydro = cite(hydro)
        ),
        FphaFittingError::InsufficientDiscretization {
            hydro,
            dimension,
            value,
        } => format!(
            "{hydro}: o número de pontos de discretização de '{dimension}' é {value}, \
             abaixo do mínimo exigido",
            hydro = cite(hydro)
        ),
        FphaFittingError::NonPositiveAlpha { hydro, alpha } => format!(
            "{hydro}: o alpha_FPHA de mínimos quadrados {alpha} não é estritamente \
             positivo; alpha_FPHA deve ser > 0",
            hydro = cite(hydro)
        ),
        FphaFittingError::NoHyperplanesProduced { hydro } => format!(
            "{hydro}: o ajuste da FPHA não produziu nenhum hiperplano válido; \
             verifique se a queda líquida é positiva em toda a grade de ajuste",
            hydro = cite(hydro)
        ),
        FphaFittingError::DegenerateProductionCloud { hydro } => format!(
            "{hydro}: a nuvem de produção é degenerada (colinear ou coplanar); uma \
             envoltória convexa 3-D exige pelo menos 4 pontos afinamente independentes",
            hydro = cite(hydro)
        ),
        FphaFittingError::InvalidCoefficient {
            hydro,
            plane_index,
            coefficient,
            value,
        } => {
            let name = coefficient.as_str();
            let rule = match coefficient {
                FphaCoefficient::GammaV => format!(
                    "{name}={value:.6e} deve ser >= 0 (mais armazenamento deve aumentar a produção)"
                ),
                FphaCoefficient::GammaQ => format!(
                    "{name}={value:.6e} deve ser >= 0 (a vazão turbinada deve produzir potência)"
                ),
                FphaCoefficient::GammaS => format!(
                    "{name}={value:.6e} deve ser <= 0 (o vertimento não deve aumentar a produção)"
                ),
            };
            format!(
                "{hydro}: o hiperplano {plane_index} tem um coeficiente inválido: \
                 {rule}",
                hydro = cite(hydro)
            )
        }
        FphaFittingError::TailraceGap {
            hydro,
            outflow_max_prev,
            outflow_min_curr,
        } => format!(
            "{hydro}: os segmentos do canal de fuga deixam uma lacuna ou sobreposição \
             na junção entre segmentos: o outflow_max={outflow_max_prev} anterior não coincide \
             com o outflow_min={outflow_min_curr} seguinte",
            hydro = cite(hydro)
        ),
        FphaFittingError::TailraceDiscontinuity {
            hydro,
            boundary,
            h_left,
            h_right,
        } => format!(
            "{hydro}: os segmentos do canal de fuga são descontínuos em q={boundary}: \
             tailrace_level={h_left} à esquerda != tailrace_level={h_right} à direita",
            hydro = cite(hydro)
        ),
        FphaFittingError::TailraceFamilyKeyMissing {
            hydro,
            family_count,
        } => format!(
            "{hydro}: a tabela do canal de fuga tem {family_count} famílias, mas pelo \
             menos uma não informa nível de referência de jusante \
             (downstream_reference_level_m); uma família sem chave só é válida para uma usina \
             com uma única família",
            hydro = cite(hydro)
        ),
    }
}

fn solver_profile_reason(reason: &SolverProfileReason) -> String {
    match reason {
        SolverProfileReason::PrimalFeasibilityToleranceNotFinite {
            tolerance,
            phase_key,
        } => format!(
            "valor não suportado para primal_feasibility_tolerance no backend \"highs\" na fase \
             \"{phase_key}\": deve ser finito; recebido {tolerance}"
        ),
        SolverProfileReason::DualFeasibilityToleranceOutOfRange {
            tolerance,
            phase_key,
            minimum,
        } => format!(
            "valor não suportado para dual_feasibility_tolerance no backend \"highs\" na fase \
             \"{phase_key}\": deve ser finito e >= {minimum}; recebido {tolerance}"
        ),
        SolverProfileReason::SimplexUpdateLimitTooLarge {
            limit,
            phase_key,
            maximum,
        } => format!(
            "valor não suportado para simplex_update_limit no backend \"highs\" na fase \
             \"{phase_key}\": deve ser <= {maximum}; recebido {limit}"
        ),
        SolverProfileReason::CostPerturbationOutOfRange { value, phase_key } => format!(
            "valor não suportado para cost_perturbation no backend \"highs\" na fase \
             \"{phase_key}\": deve ser finito e >= 0; recebido {value}"
        ),
        SolverProfileReason::FactorPivotThresholdOutOfRange {
            value,
            phase_key,
            minimum,
            maximum,
        } => format!(
            "valor não suportado para factor_pivot_threshold no backend \"highs\" na fase \
             \"{phase_key}\": deve estar em [{minimum}, {maximum}]; recebido {value}"
        ),
        SolverProfileReason::DevexFallbackThresholdOutOfRange { value, phase_key } => format!(
            "valor não suportado para steepest_edge_devex_fallback_threshold no backend \
             \"highs\" na fase \"{phase_key}\": deve ser finito e >= 1.0; recebido {value}"
        ),
        SolverProfileReason::ClpOverrideUnsupported {
            field,
            value,
            phase_key,
        } => {
            let value = value.map(|value| format!(" ({value})")).unwrap_or_default();
            format!(
                "o campo \"{field}\"{value} do perfil do solver da fase \"{phase_key}\" não é \
                 suportado no backend \"clp\": rejeitado até que o CLP seja medido novamente"
            )
        }
    }
}

fn evaporation_reason(reason: &EvaporationReason) -> String {
    match reason {
        EvaporationReason::SlopeNotFinite {
            hydro,
            stage,
            volume_slope_m3s_per_hm3,
        } => format!(
            "{hydro}, estágio {stage}: o \
             volume_slope_m3s_per_hm3 calculado ({volume_slope_m3s_per_hm3}) não é finito. \
             Verifique se os dados de geometria do reservatório têm pontos degenerados na curva \
             área-volume.",
            hydro = cite(hydro)
        ),
        EvaporationReason::InterceptNotFinite {
            hydro,
            stage,
            intercept_m3s,
        } => format!(
            "{hydro}, estágio {stage}: o intercept_m3s calculado \
             ({intercept_m3s}) não é finito. Verifique se os dados de geometria do reservatório \
             têm pontos degenerados na curva área-volume.",
            hydro = cite(hydro)
        ),
    }
}

fn node_graph_reason(reason: &NodeGraphReason) -> String {
    match reason {
        NodeGraphReason::EnumeratedScenarioCountOverflow => "a contagem de cenários enumerados \
             excede u64: a soma dos produtos dos caminhos da raiz à folha do grafo da política \
             (Π |Ω| por caminho, somada sobre os caminhos) causa estouro numérico"
            .to_owned(),
    }
}

fn params_reason(reason: &ParamsReason) -> String {
    match reason {
        ParamsReason::BoundStallingIterationsZero { iterations } => {
            format!(
                "o critério de parada bound_stalling exige iterations >= 1; recebido {iterations}"
            )
        }
        ParamsReason::BoundStallingToleranceInvalid { tolerance } => format!(
            "o critério de parada bound_stalling exige que tolerance seja finito e >= 0; \
             recebido {tolerance}"
        ),
        ParamsReason::GapToleranceMissing => "o critério de parada gap exige que pelo menos um \
             dos campos tolerance / relative_tolerance esteja presente"
            .to_owned(),
        ParamsReason::CostScaleFactorInvalid { cost_scale_factor } => format!(
            "modeling.cost_scale_factor deve ser finito e > 0; recebido {cost_scale_factor}"
        ),
        ParamsReason::CutSelection(source) => format!(
            "erro na configuração de cut_selection: {}",
            cut_selection_config_error(source)
        ),
    }
}

fn cut_selection_config_error(err: &CutSelectionConfigError) -> String {
    match err {
        CutSelectionConfigError::ToleranceNotNonNegative { name, value } => {
            format!("cut_selection.{name} deve ser finito e >= 0; recebido {value}")
        }
        CutSelectionConfigError::ToleranceNotPositive { name, value } => {
            format!("cut_selection.{name} deve ser finito e > 0; recebido {value}")
        }
        CutSelectionConfigError::LookbackBelowCheckFrequency {
            window,
            check_frequency,
        } => format!(
            "cut_selection.lookback_iterations ({window}) deve ser >= \
             cut_selection.check_frequency ({check_frequency})"
        ),
        CutSelectionConfigError::ViolationToleranceNotBelowOne { value } => {
            format!("cut_selection.violation_tolerance deve ser < 1; recebido {value}")
        }
    }
}

fn horizon_reason(reason: &HorizonReason) -> String {
    match reason {
        HorizonReason::TooFewStages { num_stages } => {
            format!("HorizonMode::Finite exige pelo menos 2 estágios; recebido {num_stages}")
        }
    }
}

// RATIONALE: one arm per setup-reason variant, so a new variant fails to compile here.
#[allow(clippy::too_many_lines)]
fn setup_reason(reason: &SetupReason) -> String {
    match reason {
        SetupReason::NoStudyStages => "o sistema não tem estágios do estudo".to_owned(),
        SetupReason::ViolationToleranceBelowSolverTolerance {
            value,
            phase,
            tolerance,
        } => {
            let phase = match phase {
                Phase::Backward => "backward",
                Phase::Forward => "forward",
                Phase::Simulation => "simulação",
            };
            format!(
                "training.cut_selection.selection.violation_tolerance ({value}) é um fator \
                 relativo e deve ser no mínimo igual à tolerância de viabilidade primal do perfil \
                 do solver da fase {phase} ({tolerance}); aumente-o, ou omita-o para usar a \
                 tolerância do solver de cada fase"
            )
        }
        SetupReason::AnticipatedLeadTimeFanOut { thermal } => format!(
            "{thermal} com despacho antecipado: fan-out de LeadTime (um \
             estágio de decisão grosseiro que ancora vários estágios de entrega) — a saída de \
             simulação com fan-out por estágio de entrega ainda não é suportada",
            thermal = cite(thermal)
        ),
        SetupReason::ExternalLibraryWidthMismatch {
            class,
            n_entities,
            block_width,
        } => format!(
            "incompatibilidade de largura da biblioteca externa {class}: n_entities() = \
             {n_entities}, mas a largura do bloco de noise_entity_order é {block_width}"
        ),
        SetupReason::GapUnderRiskAversion { stage, measure } => format!(
            "o critério de parada gap é inadmissível sob a medida de risco efetiva diferente \
             de expectation no estágio {stage} ({measure:?}) com seleção forward amostrada; a \
             seleção forward enumerada admite um critério gap sob uma medida de risco uniforme"
        ),
        SetupReason::GapUnderNonuniformRisk {
            stage,
            measure,
            stage0_measure,
        } => format!(
            "o critério de parada gap sob a seleção forward enumerada exige uma medida de risco \
             uniforme em todos os estágios; o estágio {stage} ({measure:?}) difere do estágio 0 \
             ({stage0_measure:?}). O limite superior ajustado ao risco aplica uma única medida \
             CVaR estática aos custos dos caminhos enumerados, o que é indefinido quando os \
             estágios diferem"
        ),
        SetupReason::GapUnderSampledSelection => "o critério de parada gap é inadmissível sob \
             a seleção forward amostrada; o limite superior é então uma estimativa estatística, \
             não o limite exato que um critério gap exige — um critério gap admite apenas a \
             seleção forward enumerada"
            .to_owned(),
        SetupReason::DynamicCutSelectionUnderEnumerated => "a seleção de cortes dynamic é \
             inadmissível sob a travessia forward enumerada; o backward enumerado nunca resolve \
             de forma preguiçosa (lazy) e não registra a atividade na solução dos cortes, então a \
             janela de semeadura da resolução preguiçosa do forward enumerado nunca avançaria além \
             da iteração geradora de um corte — combine a seleção forward enumerada com o método \
             `level1` ou com nenhum método de seleção"
            .to_owned(),
        SetupReason::BudgetUnderDynamicCutSelection => {
            "training.cut_selection.max_active_per_stage \
             é inadmissível com o método de seleção de cortes dynamic; uma resolução preguiçosa \
             (lazy) obtém seus candidatos das linhas ativas e o dynamic não executa a seleção, \
             então uma linha removida nunca retorna — remova o limite ou use o método `level1`"
                .to_owned()
        }
        SetupReason::BudgetUnderEnumerated => "training.cut_selection.max_active_per_stage é \
             inadmissível sob a travessia forward enumerada; a travessia enumerada não registra a \
             atividade na solução dos cortes, então o limite removeria apenas pela ordem de \
             geração — remova o limite ou use a seleção forward amostrada"
            .to_owned(),
        SetupReason::EnumeratedCountExceedsU32 { axis, derived } => {
            let (axis, count_noun) = match axis {
                EnumeratedAxis::Training => ("do treinamento", "simulações forward"),
                EnumeratedAxis::Simulation => ("da simulação", "cenários"),
            };
            format!(
                "a seleção enumerada de cenários {axis} derivou {derived} caminhos do grafo da \
                 política, excedendo o número de {count_noun} que o motor endereça em u32"
            )
        }
        SetupReason::ReplayWithoutLibrary => "simulation.selection.method = \"replay\" exige que \
             alguma classe da simulação use o esquema de amostragem `historical` ou `external`, e \
             nenhuma classe o usa"
            .to_owned(),
        SetupReason::ReplayLibrarySizesDiffer { sizes } => {
            let found: Vec<String> = sizes
                .iter()
                .map(|(library, size)| format!("{library} = {size}"))
                .collect();
            format!(
                "simulation.selection.method = \"replay\" exige que toda classe com biblioteca \
                 tenha o mesmo número de cenários; encontrado: {}",
                found.join(", ")
            )
        }
        SetupReason::ReplayCountExceedsU32 { count } => format!(
            "simulation.selection.method = \"replay\" resolveu {count} cenários, excedendo o \
             número de cenários que o motor endereça em u32"
        ),
        SetupReason::ScenarioIdUnderSampledSelection { node, stage } => format!(
            "o nó {node} (estágio {stage}) declara scenario_id, mas o treinamento usa seleção \
             forward amostrada; scenario_id exige seleção enumerada"
        ),
        SetupReason::LognormalUnsupportedCombinations {
            distribution,
            conflicts,
        } => {
            let conflicts: Vec<String> = conflicts.iter().map(lognormal_conflict).collect();
            format!(
                "modeling.inflow_residual.distribution = \"{}\" não suporta {}",
                distribution.as_str(),
                conflicts.join("; ")
            )
        }
        SetupReason::InSampleClassUnderExternalNodes {
            node,
            stage,
            class,
            count,
        } => {
            let class = class.as_str();
            format!(
                "o nó {node} (estágio {stage}) fixa uma coluna de cenários externa, mas a classe \
                 {class} sorteia {count} {entities} sob seleção dentro da amostra (in-sample); um \
                 grafo de nós com coluna externa admite apenas classes não vazias totalmente \
                 externas (uma classe sem entidades é isenta) — configure a classe {class} com \
                 seleção externa",
                entities = plural(*count, "entidade", "entidades")
            )
        }
        SetupReason::WithinNodeOpeningsUnderEnumeration {
            node,
            stage,
            openings,
        } => format!(
            "a seleção de cenários enumerada exige que todo nó tenha um conjunto de aberturas com \
             um único elemento, mas o nó de id {node} (estágio {stage}) tem {openings} aberturas; \
             a enumeração ponderada de aberturas dentro do nó ainda não está implementada — \
             declare a ramificação estruturalmente (uma realização por nó) ou use a seleção \
             amostrada"
        ),
        SetupReason::RecombiningGraphUnderEnumeration {
            node,
            stage,
            predecessors,
        } => format!(
            "a seleção de cenários enumerada exige um grafo da política com um único predecessor \
             por nó (árvore), mas o nó de id {node} (estágio {stage}) é alcançado a partir de \
             {predecessors} nós predecessores (uma junção de recombinação); a reconstrução do \
             estado por prefixo para um nó com múltiplos pais ainda não está implementada — use a \
             seleção amostrada, que trata a recombinação, ou declare um grafo sem recombinação \
             (requisito complementar: um conjunto de aberturas com um único elemento em todos os \
             nós)"
        ),
        SetupReason::EnergyConversion(source) => energy_conversion_error(source),
        SetupReason::ResolvedParameters(source) => resolved_parameters_error(source),
        SetupReason::GenericCoefficients(source) => resolved_generic_coefficients_error(source),
    }
}

fn resolved_generic_coefficients_error(err: &ResolvedGenericCoefficientsError) -> String {
    match err {
        ResolvedGenericCoefficientsError::Availability(source) => match source {
            AvailabilityError::NoUnitGroups {
                hydro_id,
                hydro_name,
                stage_id,
            } => format!(
                "{} não tem grupo de unidades geradoras, portanto sua disponibilidade no \
                 estágio {stage_id} não tem capacidade a somar",
                cite(&EntityLabel::new(
                    EntityKind::Hydro,
                    hydro_name.as_deref(),
                    *hydro_id
                ))
            ),
            AvailabilityError::NonFinite {
                hydro_id,
                hydro_name,
                stage_id,
                block,
                value,
            } => format!(
                "{} tem a disponibilidade não finita {value} no estágio {stage_id}, patamar \
                 {block}",
                cite(&EntityLabel::hydro(hydro_name, *hydro_id))
            ),
        },
        ResolvedGenericCoefficientsError::AvailabilityBlockOutOfRange {
            hydro_id,
            hydro_name,
            block,
            stage_id,
        } => format!(
            "a capacidade da {} lê o patamar {block}, que o estágio {stage_id} não tem",
            cite(&EntityLabel::new(
                EntityKind::Hydro,
                hydro_name.as_deref(),
                *hydro_id
            ))
        ),
        ResolvedGenericCoefficientsError::UnresolvedParameter {
            constraint_id,
            constraint_name,
            parameter_id,
        } => format!(
            "a restrição genérica {constraint_id} '{constraint_name}' referencia o parâmetro \
             escalar id={parameter_id}, ausente da tabela de parâmetros resolvidos"
        ),
        ResolvedGenericCoefficientsError::ScenarioCoefficient {
            constraint_id,
            constraint_name,
            variable,
        } => format!(
            "restrição genérica {constraint_id} '{constraint_name}': o coeficiente de \
             {variable} lê dados de cenário, que uma linha de estrutura fixa não pode conter"
        ),
        ResolvedGenericCoefficientsError::UnknownLoadBus {
            constraint_id,
            constraint_name,
            bus_id,
            bus_name,
        } => {
            format!(
                "a restrição genérica {constraint_id} '{constraint_name}' lê a carga do {}, que não \
             tem carga",
                cite(&EntityLabel::new(
                    EntityKind::Bus,
                    bus_name.as_deref(),
                    *bus_id
                ))
            )
        }
        ResolvedGenericCoefficientsError::LoadBlockOutOfRange {
            constraint_id,
            constraint_name,
            block,
            stage_id,
        } => format!(
            "a restrição genérica {constraint_id} '{constraint_name}' lê a carga no patamar \
             {block}, que o estágio {stage_id} não tem"
        ),
        ResolvedGenericCoefficientsError::NonFinite {
            constraint_id,
            constraint_name,
            location,
            value,
            stage_id,
            block,
        } => {
            let location = match location {
                NonFiniteLocation::LowerBound => "o limite inferior".to_owned(),
                NonFiniteLocation::UpperBound => "o limite superior".to_owned(),
                NonFiniteLocation::EndpointShift => "o deslocamento do extremo".to_owned(),
                NonFiniteLocation::Coefficient { variable } => {
                    format!("o coeficiente de {variable}")
                }
            };
            format!(
                "restrição genérica {constraint_id} '{constraint_name}': {location} resulta no \
                 valor não finito {value} no estágio {stage_id}, patamar {block}"
            )
        }
        ResolvedGenericCoefficientsError::SelectorOrder { selector, reads } => format!(
            "o seletor de cenário {selector} lê o seletor {reads}, que não está abaixo dele: uma \
             resolução de PL define os seletores em ordem crescente de id"
        ),
    }
}

fn resolved_parameters_error(err: &ResolvedParametersError) -> String {
    match err {
        ResolvedParametersError::PerStageLengthMismatch {
            name,
            expected,
            got,
        } => format!(
            "parâmetro '{name}': o vetor PerStage tem {got} valores, mas n_stages = {expected}"
        ),
        ResolvedParametersError::MissingSeason {
            name,
            season_id,
            stage_idx,
        } => format!(
            "parâmetro '{name}': não há valor sazonal para season_id={season_id} (exigido pelo \
             estágio {stage_idx})"
        ),
        ResolvedParametersError::UnknownHydro { name, hydro_id } => format!(
            "parâmetro '{name}': a variante computed referencia uma UHE desconhecida \
             (id={hydro_id})"
        ),
        ResolvedParametersError::MissingSpecificProductivity {
            name,
            hydro_id,
            hydro_name,
        } => format!(
            "parâmetro '{name}': nenhuma produtibilidade específica (`ρ_esp`) disponível para a {}",
            cite(&EntityLabel::hydro(hydro_name, *hydro_id))
        ),
        ResolvedParametersError::PerStageBlockCoverage {
            name,
            stage,
            block,
            issue,
        } => {
            let issue = match issue {
                PerStageBlockCoverageIssue::Missing => "não é coberta por nenhuma tripla",
                PerStageBlockCoverageIssue::Duplicated => "é coberta por mais de uma tripla",
                PerStageBlockCoverageIssue::OutOfRange => {
                    "fica fora da grade (estágio, patamar) do estudo"
                }
            };
            format!(
                "parâmetro '{name}': a célula PerStageBlock (stage={stage}, block={block}) {issue}"
            )
        }
        ResolvedParametersError::UnknownExpressionLeaf { name, id } => {
            format!("parâmetro '{name}': a expressão lê o parâmetro não declarado id={id}")
        }
        ResolvedParametersError::NonFiniteExpression {
            name,
            stage,
            block,
            value,
        } => format!(
            "parâmetro '{name}': a expressão resulta no valor não finito {value} no estágio \
             {stage}, patamar {block}"
        ),
        ResolvedParametersError::ExpressionCycle { names } => {
            let names = names
                .iter()
                .map(|name| format!("'{name}'"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "os parâmetros de expressão formam um ciclo de referências ou dependem de um: {names}"
            )
        }
    }
}

fn energy_conversion_error(err: &EnergyConversionError) -> String {
    match err {
        EnergyConversionError::DimensionMismatch { expected, got } => format!(
            "incompatibilidade de dimensão na conversão de energia: esperado {expected}, \
             recebido {got}"
        ),
        EnergyConversionError::InvalidStorageRange {
            hydro_id,
            hydro_name,
            v_min,
            v_max,
        } => format!(
            "{} tem faixa de armazenamento inválida: max_storage_hm3={v_max} < \
             min_storage_hm3={v_min}",
            cite(&EntityLabel::hydro(hydro_name, *hydro_id))
        ),
        EnergyConversionError::NegativeMaxTurbined {
            hydro_id,
            hydro_name,
            q_max,
        } => format!(
            "{}: max_turbined_m3s deve ser >= 0; recebido {q_max}",
            cite(&EntityLabel::hydro(hydro_name, *hydro_id))
        ),
        EnergyConversionError::NonPositiveEquivalentHead {
            hydro_id,
            hydro_name,
            h_eq,
        } => format!(
            "{} tem queda equivalente não positiva h_eq={h_eq}",
            cite(&EntityLabel::hydro(hydro_name, *hydro_id))
        ),
        EnergyConversionError::NonPositiveMeanEquivalentHead {
            hydro_id,
            hydro_name,
            h_mean,
        } => format!(
            "{} tem queda equivalente média não positiva na faixa útil, h_mean={h_mean}; \
             corrija sua geometria ou o canal de fuga, ou forneça \
             integrated_equivalent_productivity_mw_per_m3s em \
             system/hydro_energy_productivity.parquet",
            cite(&EntityLabel::hydro(hydro_name, *hydro_id))
        ),
        EnergyConversionError::ForebayTableInvalid { message, .. } => {
            format!("falha ao construir a tabela de nível de montante: {message}")
        }
        EnergyConversionError::CascadeIndexMismatch { expected, got } => format!(
            "o tamanho da ordem topológica da cascata ({got}) não corresponde ao tamanho da \
             lista de UHEs ({expected})"
        ),
        EnergyConversionError::DanglingDownstream {
            hydro_id,
            downstream_id,
        } => format!(
            "a cascata referencia uma UHE a jusante inexistente: a UHE {hydro_id} aponta \
             para a UHE {downstream_id}, que não está na lista de UHEs"
        ),
        EnergyConversionError::FphaMissingEquivalentProductivity {
            hydro_id,
            hydro_name,
            stage,
        } => format!(
            "não é possível derivar ρ_eq da {}, com modelo FPHA, para o estágio {stage}: não há \
             um par de geometria VHA + ρ_esp e não existe linha de substituição. Correção: (1) \
             forneça linhas de geometria do reservatório (VHA) e specific_productivity (ρ_esp) \
             para esta UHE, (2) adicione uma linha em system/hydro_energy_productivity.parquet \
             ou (3) altere o generation_model da UHE para outro modelo que não seja FPHA.",
            cite(&EntityLabel::hydro(hydro_name, *hydro_id))
        ),
    }
}

fn lognormal_conflict(conflict: &LognormalConflict) -> String {
    match conflict {
        LognormalConflict::ScenarioId { node, stage } => {
            format!("policy_graph.nodes[].scenario_id (nó {node}, estágio {stage})")
        }
        LognormalConflict::TrainingInflowScheme { scheme } => {
            format!("training.scenario_source.inflow.scheme = \"{scheme}\"")
        }
        LognormalConflict::SimulationInflowScheme { scheme } => {
            format!("simulation.scenario_source.inflow.scheme = \"{scheme}\"")
        }
        LognormalConflict::HistoricalResiduals { stage } => {
            format!("stages[].sampling_method = \"historical_residuals\" (estágio {stage})")
        }
        LognormalConflict::TrainingEnumerated => {
            "training.selection.method = \"enumerated\"".to_owned()
        }
        LognormalConflict::SimulationEnumerated => {
            "simulation.selection.method = \"enumerated\"".to_owned()
        }
    }
}

fn residual_derivation_reason(reason: &ResidualDerivationReason) -> String {
    match reason {
        ResidualDerivationReason::NoResolvableSeason { hydro, stage_id } => format!(
            "{hydro} stage_id={stage_id} tem ordem do modelo AR > 0 ou componente anual, mas \
             nenhum período sazonal resolvível; não é possível derivar residual_std_ratio",
            hydro = cite(hydro)
        ),
        ResidualDerivationReason::SingularClosure { hydro } => {
            format!(
                "o fechamento de residual_std_ratio é singular para a {hydro}",
                hydro = cite(hydro)
            )
        }
        ResidualDerivationReason::NonFiniteResidualRatio { hydro, season } => format!(
            "o residual_std_ratio derivado não é finito para a {hydro} season={season}: os \
             coeficientes implicam um processo não estacionário (a variância residual implícita \
             1 - sum(psi*rho) é negativa)",
            hydro = cite(hydro)
        ),
    }
}

fn common_reason(reason: &CommonReason) -> String {
    match reason {
        CommonReason::InvalidIsoDate { raw } => {
            format!("'{raw}' não é uma data ISO 8601 válida (YYYY-MM-DD)")
        }
        CommonReason::DuplicateId { id, array } => format!("id {id} duplicado no array {array}"),
        CommonReason::MustBeNonNegative { name, value } => {
            format!("{name} deve ser >= 0.0; recebido {value}")
        }
        CommonReason::UpperBelowLower {
            upper,
            upper_value,
            lower,
            lower_value,
        } => format!("{upper} ({upper_value}) deve ser >= {lower} ({lower_value})"),
        CommonReason::MustBeFinitePositive { name, value } => {
            format!("{name} deve ser finito e > 0.0; recebido {value}")
        }
        CommonReason::ValueNotFinite { value } => {
            format!("o valor deve ser finito; recebido {value}")
        }
        CommonReason::WindowEndNotAfterStart {
            surface,
            index,
            entity_label,
            entity_id,
            start_date,
            end_date,
        } => format!(
            "{surface}[{index}]: end_date deve ser posterior a start_date para {entity_label} \
             {entity_id} (start_date={start_date}, end_date={end_date})"
        ),
        CommonReason::WindowValueNotFinite {
            surface,
            index,
            value_label,
            value,
        } => {
            format!("{surface}[{index}].{value_label} deve ser um número finito; recebido {value}")
        }
        CommonReason::OverlappingWindows {
            surface,
            entity_label,
            entity_id,
            previous_index,
            previous_end,
            current_index,
            current_start,
        } => format!(
            "{surface}: janelas sobrepostas para {entity_label} {entity_id}: o item \
             [{previous_index}] termina em {previous_end}, mas o item [{current_index}] começa \
             em {current_start}"
        ),
        CommonReason::ValueNotNonNegativeFinite { value } => {
            format!("o valor deve ser não negativo e finito; recebido {value}")
        }
        CommonReason::ValueNull => "o valor não pode ser nulo".to_owned(),
        CommonReason::DuplicateStartDate { start_date, key } => {
            format!("start_date {start_date} duplicado em {key}")
        }
        CommonReason::ReferenceCycle { kind, path } => format!(
            "ciclo de referências entre {} detectado: {}",
            cycle_kind(*kind),
            path.join(" -> ")
        ),
    }
}

fn boundary_reason(reason: &BoundaryReason) -> String {
    match reason {
        BoundaryReason::DuplicateWindowStart {
            entity_label,
            entity_id,
            start_date,
            surface,
        } => {
            format!("({entity_label} {entity_id}, start_date {start_date}) duplicado em {surface}")
        }
        BoundaryReason::BoundValueNotFinite { name, value } => {
            format!("{name} deve ser um número finito; recebido {value}")
        }
        BoundaryReason::MaxBelowMinForCell {
            max_mw,
            min_mw,
            cell,
        } => format!("max_mw ({max_mw}) deve ser >= min_mw ({min_mw}) para {cell}"),
        BoundaryReason::DuplicateListId { id_label, id, list } => {
            format!("{id_label} {id} duplicado em {list}")
        }
        BoundaryReason::UnknownPostStudyStage { stage_id, declared } => format!(
            "stage_id {stage_id} não é um id de post_study_thermal_stages em stages.json \
             (declarados: {declared:?})"
        ),
    }
}

fn column_reason(reason: &ColumnReason) -> String {
    match reason {
        ColumnReason::RetiredColumn { name, instruction } => format!(
            "a coluna \"{name}\" não é mais lida; {}",
            retired_column_instruction(*instruction)
        ),
        ColumnReason::UnknownColumnSuggestion { name, closest } => {
            format!("coluna desconhecida \"{name}\"; você quis dizer \"{closest}\"?")
        }
        ColumnReason::UnknownColumn { name, known } => format!(
            "coluna desconhecida \"{name}\"; as colunas que este arquivo pode conter são {}",
            known.join(", ")
        ),
        ColumnReason::MissingColumn { name } => {
            format!("coluna obrigatória \"{name}\" ausente")
        }
        ColumnReason::WrongColumnType {
            name,
            actual,
            expected,
        } => format!("a coluna \"{name}\" tem tipo {actual}, mas {expected} é exigido"),
    }
}

fn config_reason(reason: &ConfigReason) -> String {
    match reason {
        ConfigReason::ForwardPassCountMissing => {
            "o número de simulações forward é obrigatório via training.selection".to_owned()
        }
        ConfigReason::RequiredFieldMissing => "campo obrigatório ausente".to_owned(),
        ConfigReason::IterationLimitRuleMissing => {
            "deve conter um critério de parada iteration_limit".to_owned()
        }
        ConfigReason::ForwardPassExportWithoutTraining => {
            "as simulações forward só são exportadas por uma execução que treina, mas \
             training.enabled é false; defina training.enabled como true ou remova \
             exports.forward_passes"
                .to_owned()
        }
        ConfigReason::StatisticsForwardPassesWithoutExport => {
            "as estatísticas das simulações forward exigem simulações forward exportadas, mas \
             exports.forward_passes não está definido; defina exports.forward_passes ou defina \
             exports.statistics.forward_passes como false"
                .to_owned()
        }
        ConfigReason::StatisticsSimulationWithoutSimulation => {
            "as estatísticas da simulação exigem uma simulação, mas simulation.enabled é false; \
             defina simulation.enabled como true ou defina exports.statistics.simulation como \
             false"
                .to_owned()
        }
        ConfigReason::IterationCountZero => "count deve ser pelo menos 1".to_owned(),
        ConfigReason::IterationIntervalZero => {
            "interval_iterations deve ser pelo menos 1".to_owned()
        }
        ConfigReason::IterationListEmpty => {
            "values está vazio; liste ao menos uma iteração".to_owned()
        }
        ConfigReason::IterationListHoldsZero => {
            "as iterações começam em 1; remova 0 de values".to_owned()
        }
        ConfigReason::IterationListedTwice { iteration } => format!(
            "a iteração {iteration} está listada mais de uma vez; liste cada iteração uma única vez"
        ),
        ConfigReason::IterationListNotIncreasing { earlier, later } => format!(
            "values deve estar em ordem crescente, mas {later} vem depois de {earlier}; ordene a lista"
        ),
        ConfigReason::IterationAboveLimit { iteration, limit } => format!(
            "a iteração {iteration} está acima do maior iteration_limit ({limit}) em \
             training.stopping_rules, de modo que a execução nunca a alcança; remova-a ou aumente \
             o limite"
        ),
        ConfigReason::DualsExportWithoutOutput => {
            "as variáveis duais só são exportadas por uma execução que simula ou exporta \
             simulações forward, mas simulation.enabled é false e exports.forward_passes não está \
             definido; defina simulation.enabled como true, defina exports.forward_passes ou \
             remova exports.duals"
                .to_owned()
        }
        ConfigReason::DualFamilyListEmpty => {
            "families está vazio; liste ao menos uma família ou use o method default".to_owned()
        }
        ConfigReason::DualFamilyListedTwice { family } => format!(
            "a família {family} está listada mais de uma vez; liste cada família uma única vez"
        ),
        ConfigReason::OpeningsOutsideTraining { section } => format!(
            "openings só é válido em training.scenario_source, não em {section}.scenario_source"
        ),
        ConfigReason::HistoricalYearsUnused => {
            "historical_years foi especificado, mas nenhuma classe usa o esquema 'historical'"
                .to_owned()
        }
        ConfigReason::HistoricalSchemeNotInflow => {
            "o esquema historical só é válido para a classe inflow".to_owned()
        }
        ConfigReason::SeedRequired => {
            "o campo seed é obrigatório quando alguma classe usa o esquema out_of_sample ou \
             external"
                .to_owned()
        }
        ConfigReason::RangeFromAfterTo { from, to } => {
            format!("no intervalo, 'from' ({from}) deve ser <= 'to' ({to})")
        }
        ConfigReason::CheckpointIntervalZero { found } => {
            let received = found.map_or_else(
                || "nenhum valor recebido".to_owned(),
                |n| format!("recebido {n}"),
            );
            format!("deve ser pelo menos 1 quando policy.checkpointing.enabled é true; {received}")
        }
        ConfigReason::OverrideBaseNotObject => {
            "a configuração base deve ser um objeto JSON".to_owned()
        }
        ConfigReason::OverrideKeyEmptySegment { key } => {
            format!("a chave de sobrescrita tem um segmento de caminho vazio: `{key}`")
        }
        ConfigReason::CheckpointForeignEntry { dir, entry } => format!(
            "gravação do checkpoint recusada: {}, encontrado em {}, não faz parte de um \
             checkpoint (manifest.bin, metadata.json, cuts/, basis/, states/); mova-o para outro \
             local ou grave o checkpoint em outro diretório",
            entry.display(),
            dir.display()
        ),
        ConfigReason::PolicyPathCoversOutputDir { value } => format!(
            "{value:?} indica o diretório de saída ou um de seus ancestrais, que a gravação de um \
             checkpoint substituiria; escolha outro diretório, como \"./policy\""
        ),
        ConfigReason::PolicyPathInRemovedDir {
            value,
            relation,
            cleared_dir,
        } => format!(
            "{value:?} {} {cleared_dir}, que uma execução remove por inteiro antes de gravar suas \
             saídas; escolha um diretório que não o contenha nem fique dentro dele, como \
             \"./policy\"",
            cleared_dir_relation(*relation)
        ),
        ConfigReason::PolicyPathInWrittenDir {
            value,
            relation,
            cleared_dir,
        } => format!(
            "{value:?} {} {cleared_dir}, que contém arquivos que uma execução grava e que a \
             gravação de um checkpoint substituiria; escolha um diretório que não o indique nem o \
             contenha, como \"./policy\"",
            cleared_dir_relation(*relation)
        ),
    }
}

fn constraints_reason(reason: &ConstraintsReason) -> String {
    match reason {
        ConstraintsReason::NoRoomForDataIds => "os ids de parâmetros escalares não deixam espaço \
             para os termos de dados e os seletores das restrições"
            .to_owned(),
        ConstraintsReason::NoRoomForSelectors => "os ids de parâmetros escalares não deixam \
             espaço para os seletores das restrições"
            .to_owned(),
        ConstraintsReason::SlackSetWhileDisabled { key } => {
            format!("slack.{key} está definido, mas slack.enabled é false")
        }
        ConstraintsReason::SlackPenaltyMissing => {
            "slack.enabled é true, mas slack.penalty está ausente".to_owned()
        }
        ConstraintsReason::SlackPenaltyNotPositive { value } => {
            format!("slack.penalty deve ser > 0.0 quando a folga está habilitada; recebido {value}")
        }
        ConstraintsReason::SlackPenaltyBasisMissing => "slack.enabled é true, mas \
             slack.penalty_basis está ausente: use \"per_hour\" para uma restrição em MW ou \
             m³/s, \"per_unit\" para uma restrição em MWh ou hm³"
            .to_owned(),
        ConstraintsReason::DuplicateNamedExpression { name } => {
            format!("expressão nomeada \"{name}\" duplicada no array expressions")
        }
        ConstraintsReason::NameSharedWithParameter { name } => format!(
            "o nome \"{name}\" é declarado como parâmetro escalar e como expressão nomeada; o \
             espaço de nomes \"@name\" é compartilhado"
        ),
        ConstraintsReason::ValueBelowZero { allow_zero, value } => {
            let bound = if *allow_zero { ">=" } else { ">" };
            format!("o valor deve ser {bound} 0.0; recebido {value}")
        }
        ConstraintsReason::ValueNotFiniteNonNegative { value } => {
            format!("o valor deve ser finito e >= 0.0; recebido {value}")
        }
    }
}

fn expression_finding(finding: &ExpressionFinding) -> String {
    let reason = expression_reason(&finding.reason);
    match &finding.fragment {
        Some(fragment) => format!("`{fragment}`: {reason}"),
        None => format!("{reason} (no fim da expressão)"),
    }
}

// RATIONALE: one arm per expression-reason variant, so a new variant fails to compile here.
#[allow(clippy::too_many_lines)]
fn expression_reason(reason: &ExpressionReason) -> String {
    match reason {
        ExpressionReason::UnexpectedJoinCharacter {
            ch,
            position,
            keyword,
        } => format!(
            "caractere inesperado '{ch}' na posição {position}; condições unem comparações com \
             '{keyword}'"
        ),
        ExpressionReason::AtWithoutIdentifier { position } => {
            format!("@ deve ser seguido de um identificador na posição {position}")
        }
        ExpressionReason::InvalidNumberLiteral { text, position } => {
            format!("literal numérico inválido \"{text}\" na posição {position}")
        }
        ExpressionReason::NonFiniteLiteral { text } => {
            format!("o literal numérico {text} não é finito")
        }
        ExpressionReason::UnexpectedCharacter { ch, position } => {
            format!("caractere inesperado '{ch}' na posição {position}")
        }
        ExpressionReason::ChainedComparison => "uma comparação relaciona exatamente duas \
             expressões; una comparações com 'and' ou 'or'"
            .to_owned(),
        ExpressionReason::EmptyExpression => "a expressão não pode ser vazia".to_owned(),
        ExpressionReason::UnexpectedAfterCondition { token } => {
            format!(
                "{} inesperado após uma condição completa",
                token_description(token)
            )
        }
        ExpressionReason::UnexpectedInsteadOfComparison { token } => format!(
            "{} inesperado; esperado um operador de comparação (<, <=, >, >=, ==)",
            token_description(token)
        ),
        ExpressionReason::ExpectedComparison => {
            "esperado um operador de comparação (<, <=, >, >=, ==)".to_owned()
        }
        ExpressionReason::SecondRelationalOperator => "uma expressão de restrição genérica admite \
             no máximo um operador relacional (<=, >=, ==); um intervalo com dois operadores \
             relacionais na mesma expressão não é suportado — divida em duas restrições"
            .to_owned(),
        ExpressionReason::BareComparison { op } => format!(
            "'{op}' isolado não é um operador válido em uma expressão de restrição; use '{op}=' \
             para um limite relacional"
        ),
        ExpressionReason::UnexpectedAfterExpression { token } => {
            format!(
                "{} inesperado após uma expressão completa",
                token_description(token)
            )
        }
        ExpressionReason::ExpectedOperand => "esperado um operando".to_owned(),
        ExpressionReason::ExpectedOpenParenthesis { name } => {
            format!("esperado '(' após o nome de variável \"{name}\"")
        }
        ExpressionReason::MissingClosingParenthesis => "parêntese de fechamento ausente".to_owned(),
        ExpressionReason::NestingTooDeep { max } => {
            format!("a expressão tem mais de {max} níveis de aninhamento")
        }
        ExpressionReason::RelationalNotAtTopLevel => {
            "um operador relacional só é permitido no nível mais externo".to_owned()
        }
        ExpressionReason::UnexpectedToken { token } => {
            format!("{} inesperado", token_description(token))
        }
        ExpressionReason::IfArity => {
            "if() recebe exatamente três argumentos: uma condição e duas expressões".to_owned()
        }
        ExpressionReason::PairSharedByLines {
            source_bus,
            target_bus,
        } => format!(
            "os barramentos {source_bus} e {target_bus} são conectados por mais de uma linha, \
             então (source_bus={source_bus}, target_bus={target_bus}) não identifica uma única \
             linha; referencie a linha desejada pelo seu id ou some as linhas com uma expressão \
             nomeada"
        ),
        ExpressionReason::NoLineForPair {
            source_bus,
            target_bus,
        } => format!(
            "nenhuma linha conecta os barramentos source_bus={source_bus} e \
             target_bus={target_bus}"
        ),
        ExpressionReason::AnticipatedDecisionBlock { entity_id } => format!(
            "a variável \"anticipated_decision\" é um escalar no nível do estágio e não aceita \
             block_id — escreva \"anticipated_decision({entity_id})\", não \
             \"anticipated_decision({entity_id}, ...)\""
        ),
        ExpressionReason::UnknownVariable { name } => format!(
            "nome de variável \"{name}\" desconhecido: não é um nome de variável do PL reconhecido"
        ),
        ExpressionReason::BlockArgumentRejected { name } => {
            format!("a variável \"{name}\" não aceita argumento de patamar")
        }
        ExpressionReason::BusSelectorRejected { name } => format!(
            "a variável \"{name}\" não aceita seletor de barramento; apenas \"hydro_turbined\" e \
             \"hydro_generation\" aceitam o argumento \"bus=\""
        ),
        ExpressionReason::ArgumentNotNonNegativeInteger {
            argument,
            value,
            name,
        } => format!(
            "{argument} deve ser um inteiro não negativo; recebido {value} na variável \"{name}\""
        ),
        ExpressionReason::EmptyArgumentList { name } => {
            format!("a variável \"{name}\" tem uma lista de argumentos vazia")
        }
        ExpressionReason::EntityIdExpected { name } => {
            format!("esperado entity_id inteiro na variável \"{name}\"")
        }
        ExpressionReason::BlockAfterBus { name } => format!(
            "o argumento posicional de patamar deve preceder o argumento nomeado \"bus=\" na \
             variável \"{name}\""
        ),
        ExpressionReason::RepeatedBlockArgument { name } => {
            format!("argumento de patamar repetido na variável \"{name}\"")
        }
        ExpressionReason::RepeatedBusArgument { name } => {
            format!("argumento \"bus=\" repetido na variável \"{name}\"")
        }
        ExpressionReason::PairFormAfterPositional { name } => format!(
            "a forma de par (source_bus=, target_bus=) só é aceita em \"line_exchange\" ou \
             \"line_flow\" como seu único argumento, por exemplo \
             \"line_exchange(source_bus=3, target_bus=7)\"; ela não pode seguir um argumento \
             posicional em \"{name}\""
        ),
        ExpressionReason::UnknownNamedArgument { key, name } => format!(
            "argumento nomeado \"{key}\" desconhecido na variável \"{name}\": apenas \"bus\" é \
             suportado"
        ),
        ExpressionReason::DataTermNotVariable { name } => {
            format!("\"{name}\" é um termo de dados, não uma variável do PL")
        }
        ExpressionReason::NotADataTerm { name } => {
            format!("\"{name}\" não é um termo de dados")
        }
        ExpressionReason::ScalarParameterCannotRead { name, read } => format!(
            "\"{name}\" lê {}, que um parâmetro escalar não pode ler",
            data_read(*read)
        ),
        ExpressionReason::DataTermWithoutId { name } => {
            format!("o termo de dados \"{name}\" não tem id de parâmetro")
        }
        ExpressionReason::PairFormNotAccepted { name } => format!(
            "a forma de par (source_bus=, target_bus=) identifica uma linha pelos seus barramentos \
             de extremidade e só é aceita em \"line_exchange\" ou \"line_flow\", não em \"{name}\""
        ),
        ExpressionReason::PairFormKeyExpected { name } => format!(
            "esperado \"source_bus\" ou \"target_bus\" na forma de par de \"{name}\"; escreva \
             \"{name}(source_bus=X, target_bus=Y)\""
        ),
        ExpressionReason::PairBusNotNonNegativeInteger { key, value, name } => {
            format!("{key} deve ser um inteiro não negativo; recebido {value} em \"{name}\"")
        }
        ExpressionReason::RepeatedPairArgument { key, name } => {
            format!("argumento \"{key}=\" repetido em \"{name}\"")
        }
        ExpressionReason::PairFormIncomplete { name } => format!(
            "a forma de par de \"{name}\" exige \"source_bus=\" e \"target_bus=\"; escreva \
             \"{name}(source_bus=X, target_bus=Y)\""
        ),
        ExpressionReason::RelationalInNamedExpression => {
            "uma expressão nomeada não pode conter um operador relacional".to_owned()
        }
        ExpressionReason::RelationalInScalarExpression => {
            "uma expressão de parâmetro escalar não pode conter um operador relacional".to_owned()
        }
        ExpressionReason::IfInActivationCondition => {
            "uma condição de ativação não pode usar if()".to_owned()
        }
        ExpressionReason::NoRoomForIfSelectors => "os ids de parâmetros escalares não deixam \
             espaço para os seletores de if() desta restrição"
            .to_owned(),
        ExpressionReason::IfConditionReadsVariable => {
            "uma condição de if() só pode ler dados, não uma variável do PL".to_owned()
        }
        ExpressionReason::UnknownName { name } => format!(
            "nome \"@{name}\" desconhecido: nenhum parâmetro escalar ou expressão nomeada com \
             este nome foi declarado"
        ),
        ExpressionReason::NotLinearThroughNamed { inner, name, index } => format!(
            "{} (\"@{name}\" é a expressão nomeada em expressions[{index}], que contém variáveis \
             do PL)",
            expression_reason(inner)
        ),
        ExpressionReason::IfNotSupportedHere => {
            "`if()` não é suportado neste contexto de expressão".to_owned()
        }
        ExpressionReason::ConditionReadsVariable => {
            "uma condição só pode ler dados, não uma variável do PL".to_owned()
        }
        ExpressionReason::BranchesDiffer => {
            "os ramos de if() só podem diferir em constantes e dados".to_owned()
        }
        ExpressionReason::CapacityScalesVariable => "hydro_availability não pode multiplicar nem \
             dividir uma variável do PL: a capacidade de uma usina entra apenas nos limites"
            .to_owned(),
        ExpressionReason::CapacityInCondition => "uma condição não pode ler hydro_availability: é \
             a capacidade de uma usina, resolvida por estágio e patamar, não um valor de cenário"
            .to_owned(),
        ExpressionReason::UnknownScalarParameter { name } => format!(
            "parâmetro escalar \"@{name}\" desconhecido; uma expressão nomeada não pode aparecer \
             em uma expressão de parâmetro escalar"
        ),
        ExpressionReason::VariableInScalarExpression => {
            "uma variável do PL não pode aparecer em uma expressão de parâmetro escalar".to_owned()
        }
        ExpressionReason::ProductOfVariables => {
            "o produto de variáveis do PL não é linear".to_owned()
        }
        ExpressionReason::DivisionByVariable => {
            "divisão por uma expressão que contém variáveis do PL".to_owned()
        }
        ExpressionReason::ComposingNamed { inner, name, index } => format!(
            "{} (ao compor \"@{name}\", a expressão nomeada em expressions[{index}])",
            expression_reason(inner)
        ),
        ExpressionReason::NamedReferenceTooLarge { name, max } => format!(
            "a referência à expressão nomeada \"@{name}\" se expande em mais de {max} operações \
             de coeficiente; isso indica um padrão de referência exponencial (por exemplo, uma \
             cadeia de duplicação \"@e = @prev + @prev\")"
        ),
        ExpressionReason::ExpressionTooLarge { max } => {
            format!("a expressão se expande em mais de {max} operações de coeficiente")
        }
        ExpressionReason::NamedExpressionCycle => {
            "ciclo de referências entre expressões nomeadas detectado".to_owned()
        }
        ExpressionReason::NonFiniteValue { value } => {
            format!("resulta em um valor não finito ({value})")
        }
        ExpressionReason::DivisionByZero => "divisão por zero".to_owned(),
    }
}

fn data_read(read: DataRead) -> &'static str {
    match read {
        DataRead::PlantCapacity => "a capacidade de uma usina",
        DataRead::ScenarioData => "dados de cenário",
    }
}

fn token_description(token: &TokenDescription) -> String {
    match token {
        TokenDescription::Number(text) => format!("número {text}"),
        TokenDescription::Name(name) => format!("nome \"{name}\""),
        TokenDescription::Parameter(name) => format!("parâmetro \"@{name}\""),
        TokenDescription::Symbol(text) => format!("'{text}'"),
    }
}

fn hydro_physics_reason(reason: &HydroPhysicsReason) -> String {
    match reason {
        HydroPhysicsReason::TailraceOutflowBoundsInverted { max, min } => format!(
            "o limite superior deve ser >= o limite inferior; recebido \
             outflow_max_m3s={max} < outflow_min_m3s={min}"
        ),
        HydroPhysicsReason::CoefficientNotFinite { value } => {
            format!("o coeficiente deve ser finito; recebido {value}")
        }
    }
}

fn hydros_reason(reason: &HydrosReason) -> String {
    match reason {
        HydrosReason::UnitGroupsRequired => "unit_groups é obrigatório: declare ao menos um grupo \
             com id, name, bus_id, min/max_generation_mw e min/max_turbined_m3s"
            .to_owned(),
        HydrosReason::MustBeAtLeastZero { name, value } => {
            format!("{name} deve ser >= 0; recebido {value}")
        }
        HydrosReason::StorageBoundsInverted { min, max } => {
            format!("min_storage_hm3 ({min}) deve ser <= max_storage_hm3 ({max})")
        }
        HydrosReason::MustBeFiniteAtLeastZero { name, value } => {
            format!("{name} deve ser finito e >= 0; recebido {value}")
        }
        HydrosReason::InfluenceListedTwice { hydro, list } => {
            format!("{hydro} está listada mais de uma vez em {list}", hydro = cite(hydro))
        }
        HydrosReason::InfluenceListsItself => "a UHE lista a si mesma em outflow_influences; a vazão \
             defluente da própria UHE é definida por own_outflow_factor, e não por ela listar a si mesma"
            .to_owned(),
        HydrosReason::EvaporationArrayLength { array, len } => format!(
            "evaporation.{array} deve ter exatamente 12 elementos (um por mês do calendário); \
             recebido {len}"
        ),
        HydrosReason::ReferenceVolumeNotFinite { month, value } => {
            format!("evaporation.reference_volumes_hm3[{month}] deve ser finito; recebido {value}")
        }
        HydrosReason::ReferenceVolumeBelowMin {
            month,
            value,
            min_storage,
        } => format!(
            "evaporation.reference_volumes_hm3[{month}] ({value}) deve ser >= min_storage_hm3 \
             ({min_storage})"
        ),
        HydrosReason::ReferenceVolumeAboveMax {
            month,
            value,
            max_storage,
        } => format!(
            "evaporation.reference_volumes_hm3[{month}] ({value}) deve ser <= max_storage_hm3 \
             ({max_storage})"
        ),
    }
}

fn legacy_reason(reason: &LegacyReason) -> String {
    match reason {
        LegacyReason::InvalidWindowDate { field, raw } => {
            format!("{field} '{raw}' não é uma data ISO 8601 válida (esperado YYYY-MM-DD)")
        }
        LegacyReason::DurationNotPositive { value } => {
            format!("duration_hours deve ser um número finito > 0.0; recebido {value}")
        }
        LegacyReason::StageIndexOutOfRange { index, num_stages } => format!(
            "post_study_stage_index {index} está fora do intervalo para {num_stages} \
             {stage_word}",
            stage_word = plural(*num_stages, "estágio pós-estudo", "estágios pós-estudo")
        ),
        LegacyReason::DuplicateThermalBound { thermal_id, index } => format!(
            "(thermal_id {thermal_id}, post_study_stage_index {index}) duplicado em thermal_bounds"
        ),
        LegacyReason::DuplicateHydroId { hydro_id, array } => {
            format!("hydro_id {hydro_id} duplicado em {array}")
        }
        LegacyReason::HydroInBothArrays { hydro_id } => format!(
            "hydro_id {hydro_id} aparece em ambos os arrays, storage e filling_storage; uma UHE \
             deve aparecer em exatamente um dos dois arrays"
        ),
    }
}

fn penalties_reason(reason: &PenaltiesReason) -> String {
    match reason {
        PenaltiesReason::Penalty { defect } => penalty_defect(*defect),
        PenaltiesReason::LinePenalty {
            line_id,
            stage_id,
            defect,
        } => penalty_of_owner(*defect, "linha", *line_id, *stage_id),
        PenaltiesReason::NcsPenalty {
            source_id,
            stage_id,
            defect,
        } => penalty_of_owner(*defect, "NCS", *source_id, *stage_id),
        PenaltiesReason::StagePenalty {
            kind,
            id,
            stage_id,
            defect,
        } => format!(
            "{}, estágio {stage_id}: {}",
            cite(&EntityLabel::new(*kind, None, *id)),
            penalty_defect(*defect)
        ),
        PenaltiesReason::DeficitCurve { defect } => deficit_curve_defect(defect),
    }
}

fn penalty_of_owner(defect: PenaltyDefect, owner: &str, id: i32, stage_id: Option<i32>) -> String {
    match stage_id {
        None => format!("{} ({owner} {id})", penalty_defect(defect)),
        Some(stage) => format!("{} ({owner} {id}, estágio {stage})", penalty_defect(defect)),
    }
}

fn penalty_defect(defect: PenaltyDefect) -> String {
    match defect {
        PenaltyDefect::NotFinite { value } => {
            format!("o valor da penalidade deve ser finito; recebido {value}")
        }
        PenaltyDefect::Negative { value } => {
            format!("o valor da penalidade deve ser >= 0.0; recebido {value}")
        }
        PenaltyDefect::NotPositive { value } => {
            format!("o valor da penalidade deve ser > 0.0; recebido {value}")
        }
    }
}

fn production_reason(reason: &ProductionReason) -> String {
    match reason {
        ProductionReason::DuplicateHydro { hydro_id } => {
            format!("hydro_id {hydro_id} duplicado: cada UHE pode aparecer no máximo uma vez")
        }
        ProductionReason::StageRangeInverted { start, end } => format!(
            "o item de stage_ranges tem start_stage_id ({start}) > end_stage_id ({end}); \
             start_stage_id deve ser <= end_stage_id"
        ),
        ProductionReason::ProductivityWithFpha => {
            "productivity_mw_per_m3s não pode ser definido quando o modelo é 'fpha'".to_owned()
        }
        ProductionReason::ProductivityInvalid { value } => {
            format!("productivity_mw_per_m3s deve ser finito e não negativo; recebido {value}")
        }
        ProductionReason::FphaCountNegative {
            name,
            count,
            hydro_id,
        } => format!("{name} deve ser não negativo; recebido {count} para hydro_id {hydro_id}"),
        ProductionReason::FphaValueNotPositive {
            name,
            value,
            hydro_id,
        } => format!("{name} deve ser finito e > 0.0; recebido {value} para hydro_id {hydro_id}"),
        ProductionReason::VolumeBoundAndPercentile {
            absolute,
            percentile,
        } => format!(
            "limites mutuamente exclusivos: {absolute} e {percentile} não podem ser definidos ao \
             mesmo tempo; use limites absolutos OU percentis, não ambos"
        ),
        ProductionReason::ReferenceVolumeBoth => "campos mutuamente exclusivos: volume_hm3 e \
             percentile não podem ser definidos ao mesmo tempo; use um volume absoluto OU um \
             percentil, não ambos"
            .to_owned(),
        ProductionReason::ReferenceVolumeNeither => {
            "reference_volume deve definir exatamente um entre volume_hm3 e percentile".to_owned()
        }
        ProductionReason::PercentileOutOfRange { value } => {
            format!("percentile deve ser finito e estar em [0.0, 1.0]; recebido {value}")
        }
        ProductionReason::AngleToleranceOutOfRange { value } => format!(
            "tolerance_deg do método \"angle\" deve ser finito e estar em [0, 90]; \
             recebido {value}"
        ),
        ProductionReason::DistanceToleranceInvalid { value } => {
            format!("tolerance_pct do método \"distance\" deve ser finito e >= 0; recebido {value}")
        }
        ProductionReason::DistanceSamplesZero { n_samples } => {
            format!("n_samples do método \"distance\" deve ser >= 1; recebido {n_samples}")
        }
        ProductionReason::ProductivityValueInvalid { value } => {
            format!("o valor deve ser finito e não negativo (>= 0.0); recebido {value}")
        }
        ProductionReason::DuplicateProductivityKey { hydro_id, stage_id } => {
            let stage = stage_id.map_or_else(|| "NULL".to_owned(), |id| id.to_string());
            format!("chave (hydro_id={hydro_id}, stage_id={stage}) duplicada")
        }
    }
}

fn scalar_parameters_reason(reason: &ScalarParametersReason) -> String {
    match reason {
        ScalarParametersReason::DuplicateParameterId { id } => format!("id {id} duplicado"),
        ScalarParametersReason::EmptyName => "o nome não pode ser vazio".to_owned(),
        ScalarParametersReason::NameHasOuterWhitespace { name } => {
            format!("o nome não pode ter espaços em branco no início ou no fim; recebido {name:?}")
        }
        ScalarParametersReason::DuplicateName { name } => format!("nome {name:?} duplicado"),
        ScalarParametersReason::PayloadFieldForOtherKind {
            field,
            owners,
            kind,
        } => {
            let owners = owners
                .iter()
                .map(|owner| format!("\"{owner}\""))
                .collect::<Vec<_>>()
                .join(" ou ");
            format!("\"{field}\" só é válido para o tipo {owners}, não para \"{kind}\"")
        }
        ScalarParametersReason::KindRequiresField { kind, field } => {
            format!("o tipo \"{kind}\" exige o campo \"{field}\"")
        }
        ScalarParametersReason::KindRequiresEntry { kind } => {
            format!("o tipo \"{kind}\" exige pelo menos um item")
        }
        ScalarParametersReason::DuplicateStageValue { stage_id } => {
            format!("stage_id {stage_id} duplicado nos valores de per_stage")
        }
        ScalarParametersReason::StageValuesNotContiguous { expected, actual } => format!(
            "os valores de per_stage devem ter stage_ids contíguos começando em 0; esperado \
             stage_id {expected}, mas recebido {actual}"
        ),
        ScalarParametersReason::StageValueNotFinite { stage_id, value } => {
            format!("o valor do stage_id {stage_id} deve ser finito; recebido {value}")
        }
        ScalarParametersReason::DuplicateSeasonValue { season_id } => {
            format!("season_id {season_id} duplicado nos valores de seasonal")
        }
        ScalarParametersReason::SeasonValueNotFinite { season_id, value } => {
            format!("o valor do season_id {season_id} deve ser finito; recebido {value}")
        }
        ScalarParametersReason::DuplicateStageBlockValue { stage_id, block_id } => format!(
            "par (stage_id, block_id) ({stage_id}, {block_id}) duplicado nos valores de \
             per_stage_block"
        ),
        ScalarParametersReason::StageBlockValueNotFinite {
            stage_id,
            block_id,
            value,
        } => format!(
            "o valor de (stage_id {stage_id}, block_id {block_id}) deve ser finito; recebido \
             {value}"
        ),
    }
}

fn scenarios_reason(reason: &ScenariosReason) -> String {
    match reason {
        ScenariosReason::MeanOutOfUnitRange { value } => {
            format!("o valor deve ser finito e estar em [0, 1]; recebido {value}")
        }
        ScenariosReason::WindowedColumnsRequired => {
            retired_column_instruction(RetiredColumnInstruction::InflowHistoryWindowed).to_owned()
        }
        ScenariosReason::InvalidDate32 { raw } => {
            format!(
                "não foi possível converter o valor date32 {raw} em uma data do calendário válida"
            )
        }
        ScenariosReason::DuplicateFactorEntry {
            entity_key,
            entity_id,
            stage_id,
            array,
        } => format!("({entity_key}={entity_id}, stage_id={stage_id}) duplicado em {array}"),
        ScenariosReason::BlockFactorInvalid { value } => {
            format!("o fator deve ser finito, >= 0.0 e diferente de -0.0; recebido {value}")
        }
        ScenariosReason::DuplicateAnnualRow { hydro_id, stage_id } => {
            format!("linha duplicada para (hydro_id={hydro_id}, stage_id={stage_id})")
        }
        ScenariosReason::OrphanedRows { kind, keys } => {
            let keys = keys
                .iter()
                .map(|(hydro_id, stage_id)| format!("(hydro_id={hydro_id}, stage_id={stage_id})"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "{} para {keys} não têm linha correspondente em inflow_seasonal_stats",
                orphaned_rows(*kind)
            )
        }
        ScenariosReason::NullInNonNullColumn { column } => {
            format!("valor nulo na coluna {column}, que não aceita nulos")
        }
        ScenariosReason::ValueNotFiniteStrict { value } => {
            format!("o valor deve ser finito (NaN e ±infinito são rejeitados); recebido {value}")
        }
        ScenariosReason::AnnualStdNotPositive { value } => format!(
            "o valor deve ser finito e > 0.0 (o desvio padrão amostral deve ser positivo); \
             recebido {value}"
        ),
        ScenariosReason::LagBelowOne { lag } => {
            format!("lag deve ser >= 1 (contado a partir de 1); recebido {lag}")
        }
        ScenariosReason::EntityCountMismatch { expected, actual } => format!(
            "incompatibilidade de dimensão: número de entidades esperado {expected}, \
             encontrado {actual}"
        ),
        ScenariosReason::StageCountMismatch { expected, actual } => format!(
            "incompatibilidade no número de estágios: esperado {expected}, encontrado {actual}"
        ),
        ScenariosReason::OpeningCountMismatch {
            stage_id,
            declared,
            found,
        } => format!(
            "incompatibilidade no número de aberturas do estágio {stage_id}: declarado \
             {declared}, encontrado {found}"
        ),
        ScenariosReason::OpeningCountOverflow { count } => {
            format!("o número de aberturas ({count}) excede u32::MAX")
        }
        ScenariosReason::MissingOpeningIndices { stage_id } => {
            format!("índices de abertura ausentes no estágio {stage_id}")
        }
    }
}

fn orphaned_rows(kind: OrphanKind) -> &'static str {
    match kind {
        OrphanKind::ArCoefficients => "coeficientes AR órfãos",
        OrphanKind::AnnualComponentRows => "linhas de annual_component órfãs",
    }
}

fn scenarios_external_reason(reason: &ScenariosExternalReason) -> String {
    match reason {
        ScenariosExternalReason::NegativeStageId { stage_id } => {
            format!("stage_id deve ser >= 0; recebido {stage_id}")
        }
        ScenariosExternalReason::NegativeScenarioId { scenario_id } => {
            format!("scenario_id deve ser >= 0 (contado a partir de 0); recebido {scenario_id}")
        }
        ScenariosExternalReason::FieldNotFinite { name, value } => {
            format!("{name} deve ser finito; recebido {value}")
        }
        ScenariosExternalReason::DuplicateRow {
            stage_id,
            scenario_id,
            entity_key,
            entity_id,
        } => format!(
            "linha duplicada: stage_id={stage_id}, scenario_id={scenario_id}, \
             {entity_key}={entity_id}"
        ),
        ScenariosExternalReason::NoProfiles => {
            "ao menos um perfil de correlação deve ser definido".to_owned()
        }
        ScenariosExternalReason::UnknownProfile { name } => {
            format!("profile_name \"{name}\" não encontrado em profiles")
        }
        ScenariosExternalReason::RowCountMismatch { rows, entities } => format!(
            "o número de linhas da matriz ({rows}) deve ser igual ao número de entidades \
             ({entities})"
        ),
        ScenariosExternalReason::MatrixNotSquare {
            row,
            columns,
            expected,
        } => format!(
            "a matriz não é quadrada: a linha {row} tem {columns} {column_word}, mas o \
             esperado é {expected}",
            column_word = plural(*columns, "coluna", "colunas")
        ),
        ScenariosExternalReason::CorrelationOutOfRange { value } => {
            format!("o valor de correlação {value} está fora do intervalo [-1.0, 1.0]")
        }
        ScenariosExternalReason::DiagonalNotOne { index, value } => {
            format!("o elemento da diagonal em [{index}][{index}] deve ser 1.0; recebido {value}")
        }
        ScenariosExternalReason::MatrixNotSymmetric {
            row,
            col,
            value,
            mirror,
        } => format!(
            "a matriz não é simétrica: m[{row}][{col}]={value}, mas m[{col}][{row}]={mirror}"
        ),
    }
}

fn stages_reason(reason: &StagesReason) -> String {
    match reason {
        StagesReason::ScenarioSourceMoved => "o campo 'scenario_source' foi movido de stages.json \
             para config.json (training.scenario_source / simulation.scenario_source). Remova-o \
             de stages.json."
            .to_owned(),
        StagesReason::PreStudyIdCollides { id } => {
            format!("o id {id} de pre_study_stages coincide com o id de um estágio do estudo")
        }
        StagesReason::StageIdCollides { key, id } => {
            format!("o id {id} de {key} coincide com o id de outro estágio")
        }
        StagesReason::StageIdNotAboveStudy {
            key,
            id,
            max_study_id,
        } => format!(
            "o id {id} de {key} deve ser maior que o maior id de estágio do estudo \
             ({max_study_id})"
        ),
        StagesReason::NumOpeningsZero => "num_openings deve ser > 0".to_owned(),
        StagesReason::NumOpeningsMissing => "num_openings é obrigatório".to_owned(),
        StagesReason::BlockHoursNotPositive { hours } => {
            format!("as horas do patamar devem ser > 0.0; recebido {hours}")
        }
        StagesReason::BlockIdsNotContiguous { count, ids } => {
            format!("os ids de patamar devem ser contíguos (0..{count}); recebido {ids:?}")
        }
        StagesReason::UnknownRiskMeasure { value } => format!(
            "medida de risco '{value}' não reconhecida; esperado \"expectation\" ou um \
             objeto CVaR"
        ),
        StagesReason::CvarAlphaOutOfRange { alpha } => {
            format!("o alpha do CVaR deve estar em (0.0, 1.0]; recebido {alpha}")
        }
        StagesReason::CvarLambdaOutOfRange { lambda } => {
            format!("o lambda do CVaR deve estar em [0.0, 1.0]; recebido {lambda}")
        }
        StagesReason::PostStudyIdOutOfOrder {
            start_date,
            id,
            expected,
        } => {
            let expected = expected.map_or_else(
                || "um id além do limite de i32".to_owned(),
                |n| n.to_string(),
            );
            format!(
                "o estágio que começa em {start_date} tem id {id}, mas o esperado é {expected} \
                 (o maior id de estágio do estudo + 1 + sua posição na ordem de start_date)"
            )
        }
        StagesReason::TransitionWeightsInvalid { source_id, defect } => format!(
            "as probabilidades de transição de saída da origem {source_id} {}; um vetor de pesos \
             deve ter soma positiva e finita para ser normalizado a 1.0",
            weight_sum_defect(*defect)
        ),
        StagesReason::CyclicGraphReserved => "o tipo 'cyclic' de policy_graph é reservado e \
             ainda não suportado; esperado 'finite_horizon'"
            .to_owned(),
        StagesReason::UnknownCycleType { value } => {
            format!("cycle_type '{value}' desconhecido; esperado 'monthly', 'weekly' ou 'custom'")
        }
        StagesReason::InvalidDate { raw } => {
            format!("data inválida '{raw}'; formato esperado YYYY-MM-DD")
        }
        StagesReason::EndNotAfterStart {
            start_date,
            end_date,
        } => format!("end_date ({end_date}) deve ser posterior a start_date ({start_date})"),
        StagesReason::SeasonsOverlap {
            a,
            b,
            tolerance_days,
        } => format!(
            "os períodos sazonais {a} e {b} se sobrepõem dentro de um mesmo nível de resolução; \
             períodos sazonais cujas durações diferem em no máximo {tolerance_days} dias formam \
             um só nível e não podem compartilhar um dia do calendário"
        ),
        StagesReason::SeasonIdRequired { stage_id } => format!(
            "estágio {stage_id}: declare um season_id explícito; um season_map com vários níveis \
             de resolução não pode ser resolvido automaticamente"
        ),
        StagesReason::SeasonIdMismatch {
            stage_id,
            declared,
            start_date,
            derived_id,
        } => format!(
            "o estágio {stage_id} declara season_id {declared}, mas start_date {start_date} \
             corresponde ao season_id {derived_id}; declare {derived_id} ou omita season_id para \
             derivá-lo automaticamente"
        ),
    }
}

fn system_reason(reason: &SystemReason) -> String {
    match reason {
        SystemReason::LeadStagesZero => "lead_stages deve ser >= 1; recebido 0".to_owned(),
    }
}

pub(super) fn deficit_curve_defect(defect: &DeficitCurveDefect) -> String {
    match defect {
        DeficitCurveDefect::EmptyCurve => "deficit_segments não pode ser vazio".to_owned(),
        DeficitCurveDefect::SegmentCost { defect } => penalty_defect(*defect),
        DeficitCurveDefect::LastSegmentCapped => "o último segmento de déficit deve ter \
             depth_mw: null (segmento final sem limite)"
            .to_owned(),
        DeficitCurveDefect::CostsNotIncreasing {
            index,
            cost,
            previous_index,
            previous_cost,
        } => format!(
            "os custos dos segmentos de déficit devem ser monotonicamente crescentes: \
             segment[{index}].cost ({cost}) deve ser > segment[{previous_index}].cost \
             ({previous_cost})"
        ),
        DeficitCurveDefect::UncappedBeforeLast => {
            "apenas o último segmento de déficit pode ter depth_mw: null".to_owned()
        }
        DeficitCurveDefect::DepthNotFinite { depth } => {
            format!("depth_mw deve ser finito; recebido {depth}")
        }
        DeficitCurveDefect::DepthNegative { depth } => {
            format!("depth_mw deve ser >= 0.0; recebido {depth}")
        }
    }
}

pub(super) fn stage_resolve_error(error: &StageResolveError) -> String {
    format!(
        "stage_id {} não corresponde a nenhum estágio declarado do estudo; ids declarados de \
         estágio do estudo: {:?}",
        error.stage_id, error.declared
    )
}

fn weight_sum_defect(defect: WeightSumDefect) -> &'static str {
    match defect {
        WeightSumDefect::Zero => "têm soma zero",
        WeightSumDefect::NonFinite => "têm soma não finita",
    }
}

fn cleared_dir_relation(relation: ClearedDirRelation) -> &'static str {
    match relation {
        ClearedDirRelation::Names => "indica",
        ClearedDirRelation::Contains => "contém",
        ClearedDirRelation::LiesInside => "fica dentro de",
    }
}

fn retired_column_instruction(instruction: RetiredColumnInstruction) -> &'static str {
    match instruction {
        RetiredColumnInstruction::InflowHistoryWindowed => {
            "scenarios/inflow_history.parquet deve conter as colunas de janela \
             \"start_date\"/\"end_date\"; a coluna \"date\", de data pontual, não é lida"
        }
        RetiredColumnInstruction::DerivedResidualStdRatio => {
            "ela é derivada dos coeficientes AR na carga de dados; remova a coluna"
        }
        RetiredColumnInstruction::ReferenceVolumeMoved => {
            "em vez disso, declare reference_volume em system/hydro_production_models.json"
        }
    }
}

fn cycle_kind(kind: CycleKind) -> &'static str {
    match kind {
        CycleKind::NamedExpression => "expressões nomeadas",
        CycleKind::ExpressionParameter => "parâmetros escalares do tipo \"expression\"",
    }
}

fn json_syntax(error: &JsonSyntaxError) -> String {
    let category = match error.category() {
        JsonErrorCategory::Syntax => "erro de sintaxe",
        JsonErrorCategory::Data => "dado inválido",
        JsonErrorCategory::Eof => "fim inesperado do arquivo",
        JsonErrorCategory::Io => "erro de E/S",
    };
    match error.position() {
        Some(position) => format!(
            "{category} na linha {}, coluna {}: {}",
            position.line,
            position.column,
            error.detail()
        ),
        None => format!("{category}: {}", error.detail()),
    }
}
