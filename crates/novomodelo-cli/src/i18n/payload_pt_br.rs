//! Brazilian Portuguese text of the library payloads; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

use novomodelo_core::ValidationError;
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
use novomodelo_io::schema_reason::penalties::PenaltiesReason;
use novomodelo_io::schema_reason::production::ProductionReason;
use novomodelo_io::schema_reason::scalar_parameters::ScalarParametersReason;
use novomodelo_io::schema_reason::scenarios::{OrphanKind, ScenariosReason};
use novomodelo_io::schema_reason::scenarios_external::ScenariosExternalReason;
use novomodelo_io::schema_reason::stages::{StagesReason, WeightSumDefect};
use novomodelo_io::schema_reason::system::SystemReason;
use novomodelo_io::stage_resolve::StageResolveError;
use novomodelo_io::{
    ConstraintReason, JsonErrorCategory, JsonSyntaxError, ParseDetail, ResidualDerivationReason,
    SchemaReason,
};

use super::PayloadText;
use super::pt_br::PtBr;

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
            SchemaReason::StageResolve(error) => stage_resolve_error(error),
            SchemaReason::Deserializer(error) => json_syntax(error),
        }
    }

    fn core_validation_error(&self, err: &ValidationError) -> String {
        match err {
            ValidationError::InvalidReference {
                source_entity_type,
                source_id,
                field_name,
                referenced_id,
                expected_type,
            } => format!(
                "{source_entity_type} com id {source_id} tem referência inválida no campo \
                 '{field_name}': o id {referenced_id} de {expected_type} não existe"
            ),
            ValidationError::DuplicateId { entity_type, id } => {
                format!("id de {entity_type} duplicado: {id}")
            }
            ValidationError::CascadeCycle { cycle_ids } => {
                let ids = cycle_ids
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("a cascata de usinas hidrelétricas contém um ciclo: [{ids}]")
            }
            ValidationError::InvalidFillingConfig { hydro_id, reason } => {
                format!("a UHE {hydro_id} tem configuração de filling inválida: {reason}")
            }
            ValidationError::MissingUnitGroups { hydro_id } => format!(
                "a UHE {hydro_id} não declara grupos de unidades geradoras: é exigido ao menos \
                 um grupo de unidades geradoras"
            ),
            ValidationError::UnsortedModelTable { table, position } => format!(
                "a tabela {table} não está ordenada pela chave documentada (id, stage_id): a \
                 linha {position} está fora de ordem"
            ),
        }
    }

    fn constraint_reason(&self, reason: &ConstraintReason) -> String {
        match reason {
            ConstraintReason::Findings => String::new(),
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
                let ids = hydro_ids
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "estimação parcial: os coeficientes AR foram estimados para a(s) UHE(s) \
                     [{ids}], mas inflow_seasonal_stats.parquet não tem linha correspondente; \
                     todas as UHEs com AR estimado devem ter estatísticas fornecidas pelo usuário"
                )
            }
            ConstraintReason::ResidualDerivation(reason) => residual_derivation_reason(*reason),
        }
    }
}

fn residual_derivation_reason(reason: ResidualDerivationReason) -> String {
    match reason {
        ResidualDerivationReason::NoResolvableSeason { hydro_id, stage_id } => format!(
            "hydro_id={hydro_id} stage_id={stage_id} tem ordem do modelo AR > 0 ou componente \
             anual, mas nenhum período sazonal resolvível; não é possível derivar \
             residual_std_ratio"
        ),
        ResidualDerivationReason::SingularClosure { hydro_id } => {
            format!("o fechamento de residual_std_ratio é singular para hydro_id={hydro_id}")
        }
        ResidualDerivationReason::NonFiniteResidualRatio { hydro_id, season } => format!(
            "o residual_std_ratio derivado não é finito para hydro_id={hydro_id} \
             season={season}: os coeficientes implicam um processo não estacionário (a \
             variância residual implícita 1 - sum(psi*rho) é negativa)"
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
            "ciclo de referências de {} detectado: {}",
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
        BoundaryReason::UnknownPostStudyStage {
            stage_id,
            thermal_id,
            declared,
        } => format!(
            "stage_id {stage_id} de thermal_id {thermal_id} não é um id de \
             post_study_thermal_stages em stages.json (declarados: {declared:?})"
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
            format!("coluna obrigatória ausente \"{name}\"")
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
            let found = found.map_or_else(|| "nenhum valor".to_owned(), |n| n.to_string());
            format!(
                "deve ser pelo menos 1 quando policy.checkpointing.enabled é true; recebido \
                 {found}"
            )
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
            "{value:?} nomeia o diretório de saída ou um de seus ancestrais, que a gravação de um \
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
             gravação de um checkpoint substituiria; escolha um diretório que não o nomeie nem o \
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
             no máximo um operador relacional (<=, >=, ==); um intervalo relacional duplo na \
             mesma expressão não é suportado — divida em duas restrições"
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
            format!("a expressão aninha mais de {max} níveis")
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
            "a forma de par (source_bus=, target_bus=) endereça uma linha pelos barramentos de \
             extremidade e só é aceita em \"line_exchange\" ou \"line_flow\", não em \"{name}\""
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
            "a referência de expressão nomeada \"@{name}\" se expande em mais de {max} operações \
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
        DataRead::PlantCapacity => "a capacidade da usina",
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
            "o limite superior deve ser maior ou igual ao limite inferior; recebido \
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
        HydrosReason::InfluenceListedTwice { hydro_id, list } => {
            format!("UHE {hydro_id} listada mais de uma vez em {list}")
        }
        HydrosReason::InfluenceListsItself { hydro_id } => format!(
            "a UHE {hydro_id} lista a si mesma em outflow_influences; a vazão defluente própria de \
             uma UHE é definida por own_outflow_factor, e não por sua listagem"
        ),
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
        LegacyReason::StageIndexOutOfRange { index, num_stages } => {
            let stage_word = if *num_stages == 1 {
                "estágio pós-estudo"
            } else {
                "estágios pós-estudo"
            };
            format!(
                "post_study_stage_index {index} está fora do intervalo para {num_stages} \
                 {stage_word}"
            )
        }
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
        PenaltiesReason::PenaltyNotPositive { value } => {
            format!("o valor da penalidade deve ser > 0.0; recebido {value}")
        }
        PenaltiesReason::PenaltyNegative { value } => {
            format!("o valor da penalidade deve ser >= 0.0; recebido {value}")
        }
        PenaltiesReason::DeficitCurve { defect } => deficit_curve_defect(defect),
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
            "reference_volume deve definir exatamente um de volume_hm3 ou percentile".to_owned()
        }
        ProductionReason::PercentileOutOfRange { value } => {
            format!("percentile deve ser finito e estar em [0.0, 1.0]; recebido {value}")
        }
        ProductionReason::AngleToleranceOutOfRange { value } => format!(
            "a tolerância de ângulo (tolerance_deg) deve ser finita e estar em [0, 90]; \
             recebido {value}"
        ),
        ProductionReason::DistanceToleranceInvalid { value } => format!(
            "a tolerância de distância (tolerance_pct) deve ser finita e >= 0; recebido {value}"
        ),
        ProductionReason::DistanceSamplesZero { n_samples } => {
            format!("n_samples da tolerância de distância deve ser >= 1; recebido {n_samples}")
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
            format!("o nome não pode ter espaços no início ou no fim; recebido {name:?}")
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
            format!("lag deve ser >= 1 (base 1); recebido {lag}")
        }
        ScenariosReason::EntityCountMismatch { expected, actual } => format!(
            "incompatibilidade de dimensão: número de entidades esperado {expected}, \
             encontrado {actual}"
        ),
        ScenariosReason::StageCountMismatch { expected, actual } => format!(
            "incompatibilidade de contagem de estágios: esperado {expected}, encontrado {actual}"
        ),
        ScenariosReason::OpeningCountMismatch {
            stage_id,
            declared,
            found,
        } => format!(
            "incompatibilidade de contagem de aberturas no estágio {stage_id}: declarado \
             {declared}, encontrado {found}"
        ),
        ScenariosReason::OpeningCountOverflow { count } => {
            format!("a contagem de aberturas {count} excede u32::MAX")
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
            format!("scenario_id deve ser >= 0 (base 0); recebido {scenario_id}")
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
        } => {
            let column_word = if *columns == 1 { "coluna" } else { "colunas" };
            format!(
                "a matriz não é quadrada: a linha {row} tem {columns} {column_word}, mas o \
                 esperado é {expected}"
            )
        }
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
            "texto de medida de risco não reconhecido '{value}'; esperado \"expectation\" ou um \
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
            let expected =
                expected.map_or_else(|| "um id além de i32".to_owned(), |n| n.to_string());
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
            "os períodos sazonais {a} e {b} se sobrepõem dentro de um nível de resolução; \
             períodos sazonais cujas durações diferem em no máximo {tolerance_days} dias formam \
             um só nível e não podem compartilhar um dia do calendário"
        ),
        StagesReason::SeasonIdRequired { stage_id } => format!(
            "estágio {stage_id}: declare um season_id explícito; um season_map de multirresolução \
             não pode ser resolvido automaticamente"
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
        SystemReason::MustBeFiniteNonNegative { name, value } => {
            format!("{name} deve ser finito e >= 0.0; recebido {value}")
        }
    }
}

pub(super) fn deficit_curve_defect(defect: &DeficitCurveDefect) -> String {
    match defect {
        DeficitCurveDefect::EmptyCurve => "deficit_segments não pode ser vazio".to_owned(),
        DeficitCurveDefect::SegmentCostNotPositive { cost } => {
            format!("o valor da penalidade deve ser > 0.0; recebido {cost}")
        }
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
        "stage_id {} não corresponde a nenhum estágio do estudo declarado; ids de estágio \
         declarados: {:?}",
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
        ClearedDirRelation::Names => "nomeia",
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
            "ela é derivada dos coeficientes AR no carregamento; remova a coluna"
        }
        RetiredColumnInstruction::ReferenceVolumeMoved => {
            "declare reference_volume em system/hydro_production_models.json em seu lugar"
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
