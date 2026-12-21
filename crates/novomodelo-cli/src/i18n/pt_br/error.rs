use std::fmt::Display;
use std::num::IntErrorKind;

use novomodelo_comm::{BackendError, CommError};
use novomodelo_io::{LoadError, OutputError, SOFTWARE_NAME, SOFTWARE_VERSION, StatisticsError};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};
use novomodelo_sddp::{ForwardPassExportError, SddpError, SimulationError};
use novomodelo_stochastic::StochasticError;

use super::super::{ErrorText, PayloadText};
use super::{PtBr, plural};

impl ErrorText for PtBr {
    const ERROR_LABEL: &'static str = "erro:";
    const WARNING_LABEL: &'static str = "aviso:";
    const VALIDATE_HINT: &'static str =
        "execute `novomodelo validate <CASE_DIR>` para um relatório de diagnóstico completo";
    const IO_HINT: &'static str =
        "verifique se o caminho existe e se há permissão de leitura e escrita";
    const SOLVER_HINT: &'static str = "verifique os limites das restrições (usinas hidrelétricas podem ter armazenamento mínimo e máximo conflitantes)";
    const INTERNAL_HINT: &'static str = "isto pode indicar um problema de software ou do ambiente";
    const REPORT_HINT: &'static str =
        "relate o problema em https://github.com/ons-ccee-epe/novomodelo/issues";
    const PEER_FAILURE_MESSAGE: &'static str = "o processo (rank) 0 falhou ao gravar os arquivos de saída da execução; falha em todos os processos em sincronia";
    const PEER_FAILURE_CONTEXT: &'static str = "processo (rank) 0";
    const TRACING_WARN_LABEL: &'static str = "AVISO";
    const TRACING_ERROR_LABEL: &'static str = " ERRO";

    fn io_error(&self, context: impl Display, source: impl Display) -> String {
        format!("erro de E/S em {context}: {source}")
    }

    fn backend_error(&self, err: &BackendError) -> String {
        let body = match err {
            BackendError::BackendNotAvailable {
                requested,
                available,
            } => format!(
                "o backend '{requested}' não está disponível nesta compilação (disponíveis: {})",
                available.join(", ")
            ),
            BackendError::InvalidBackend {
                requested,
                available,
            } => format!(
                "backend '{requested}' desconhecido (backends conhecidos: {})",
                available.join(", ")
            ),
            BackendError::InitializationFailed { backend, source } => {
                format!("falha na inicialização do backend '{backend}': {source}")
            }
            BackendError::MissingConfiguration {
                backend,
                missing_vars,
            } => format!(
                "o backend '{backend}' requer uma configuração que está ausente: {}",
                missing_vars.join(", ")
            ),
        };
        format!("erro do backend de comunicação: {body}")
    }

    fn comm_error(&self, err: &CommError) -> String {
        match err {
            CommError::CollectiveFailed {
                operation,
                mpi_error_code,
                message,
            } => format!(
                "falha na operação coletiva '{operation}' com código de erro MPI \
                 {mpi_error_code}: {message}"
            ),
            CommError::InvalidBufferSize {
                operation,
                expected,
                actual,
            } => format!(
                "tamanho de buffer inválido para '{operation}': esperava-se {expected} {}, \
                 recebeu-se {actual}",
                plural(*expected, "elemento", "elementos")
            ),
            CommError::InvalidRoot { root, size } => format!(
                "processo (rank) raiz {root} inválido: o comunicador tem apenas {size} {}",
                plural(*size, "processo", "processos")
            ),
            CommError::InvalidCommunicator => {
                "o comunicador está em um estado inválido (o MPI pode ter sido finalizado)"
                    .to_string()
            }
            CommError::AllocationFailed {
                requested_bytes,
                message,
            } => format!(
                "falha na alocação de {requested_bytes} {} de memória compartilhada: {message}",
                plural(*requested_bytes, "byte", "bytes")
            ),
        }
    }

    fn sddp_error(&self, err: &SddpError) -> String {
        match err {
            SddpError::Solver(source) => format!("erro do solver: {source}"),
            SddpError::Communication(source) => {
                format!("erro de comunicação: {}", self.comm_error(source))
            }
            SddpError::Stochastic(source) => {
                format!("erro estocástico: {}", self.stochastic_error(source))
            }
            SddpError::Io(source) => format!("erro de E/S: {}", self.load_error(source)),
            SddpError::Validation(reason) => {
                format!(
                    "erro de validação da configuração: {}",
                    self.validation_reason(reason)
                )
            }
            SddpError::PeerFailed { operation } => format!("outro rank falhou durante {operation}"),
            SddpError::LpIndexOverflow {
                stage_id,
                dimension,
                value,
            } => {
                let dimension = match *dimension {
                    "row index" => "índice de linha",
                    "nonzero count" => "contagem de não nulos",
                    other => other,
                };
                format!(
                    "{dimension} {value} do PL do estágio {stage_id} excede o limite de índices \
                     i32 do solver"
                )
            }
            SddpError::Infeasible {
                stage,
                iteration,
                scenario,
            } => format!(
                "subproblema inviável no estágio {stage}, iteração {iteration}, cenário {scenario}"
            ),
            SddpError::NonFiniteGenericConstraint {
                constraint_id,
                location,
                value,
                stage,
                block,
                iteration,
                scenario,
            } => format!(
                "restrição genérica {constraint_id}: {} resulta no valor não finito {value} no \
                 estágio {stage}, patamar {block}, iteração {iteration}, cenário {scenario}",
                Self::generic_constraint_location(location)
            ),
            SddpError::UnresolvedGenericCapacity {
                constraint_id,
                hydro_id,
                stage,
                block,
            } => format!(
                "a restrição genérica {constraint_id} lê a capacidade da usina hidrelétrica \
                 {hydro_id}, que não tem valor definido na preparação para o estágio {stage}, \
                 patamar {block}"
            ),
            SddpError::Simulation(source) => {
                format!("erro de simulação: {}", self.simulation_error(source))
            }
            SddpError::BasisShapeMismatch {
                num_row,
                total_basic,
                col_basic,
                row_basic,
            } => format!(
                "a base armazenada foi capturada para um PL de dimensões diferentes: \
                 num_row={num_row}, mas total_basic={total_basic} (col_basic={col_basic}, \
                 row_basic={row_basic}); um déficit na contagem de variáveis básicas não pode \
                 ocorrer em uma base armazenada compatível com o número de colunas e o número de \
                 linhas de base deste PL"
            ),
            SddpError::WireVersionMismatch { encoded, expected } => format!(
                "versão do formato de serialização incompatível: encoded={encoded}, \
                 expected={expected}; reinicie todos os processos (ranks) com o mesmo binário"
            ),
            SddpError::PolicySoftwareMismatch {
                policy_software,
                policy_version,
            } => format!(
                "a política foi gravada por {}, mas este é o {SOFTWARE_NAME} {SOFTWARE_VERSION}; \
                 uma política só pode ser carregada pelo software e pela versão que a gravaram: \
                 execute novamente o programa que a produziu com {SOFTWARE_NAME} \
                 {SOFTWARE_VERSION}; para uma política de fronteira convertida, converta-a \
                 novamente",
                Self::policy_writer(policy_software.as_deref(), policy_version)
            ),
            SddpError::CheckpointWrite { iteration, source } => format!(
                "a gravação do checkpoint na iteração {iteration} falhou: {}",
                self.output_error(source)
            ),
            SddpError::ForwardPassExport(ForwardPassExportError::ReceiverClosed {
                iteration,
                forward_pass,
            }) => format!(
                "erro na exportação das simulações forward: o receptor da exportação foi fechado \
                 na iteração {iteration}, simulação forward {forward_pass}"
            ),
            SddpError::ForwardPassExport(ForwardPassExportError::WriteFailed {
                iteration,
                source,
            }) => {
                format!(
                    "a {} falhou: {}",
                    self.forward_pass_export_write_prefix(*iteration),
                    self.output_error(source)
                )
            }
        }
    }

    fn simulation_error(&self, err: &SimulationError) -> String {
        match err {
            SimulationError::LpInfeasible {
                scenario_id,
                stage_id,
                solver_message,
            } => format!(
                "PL inviável no cenário {scenario_id}, estágio {stage_id}: {solver_message}"
            ),
            SimulationError::SolverError {
                scenario_id,
                stage_id,
                solver_message,
            } => format!(
                "erro do solver no cenário {scenario_id}, estágio {stage_id}: {solver_message}"
            ),
            SimulationError::NonFiniteGenericConstraint {
                scenario_id,
                stage_id,
                block,
                constraint_id,
                location,
                value,
            } => format!(
                "restrição genérica {constraint_id}: {} resulta no valor não finito {value} no \
                 cenário {scenario_id}, estágio {stage_id}, patamar {block}",
                Self::generic_constraint_location(location)
            ),
            SimulationError::Communication(source) => format!(
                "falha na troca coletiva entre processos (ranks) durante a agregação da simulação: {}",
                self.comm_error(source)
            ),
            SimulationError::ChannelClosed => {
                "o canal de saída da simulação foi fechado inesperadamente".to_string()
            }
            SimulationError::Stochastic(source) => {
                format!("erro estocástico: {}", self.stochastic_error(source))
            }
            SimulationError::InvalidConfiguration(message) => {
                format!("configuração de simulação inválida: {message}")
            }
        }
    }

    fn stochastic_error(&self, err: &StochasticError) -> String {
        match err {
            StochasticError::InvalidParParameters {
                hydro_id,
                stage_id,
                reason,
            } => format!(
                "parâmetros PAR inválidos para a usina hidrelétrica {hydro_id} no estágio \
                 {stage_id}: {}",
                self.invalid_par_parameters_reason(reason)
            ),
            StochasticError::InvalidCorrelation {
                profile_name,
                reason,
            } => format!(
                "perfil de correlação '{profile_name}' inválido: {}",
                self.invalid_correlation_reason(reason)
            ),
            StochasticError::InsufficientData { context } => {
                format!(
                    "dados insuficientes: {}",
                    self.insufficient_data_reason(context)
                )
            }
            StochasticError::UnsupportedNoiseMethod {
                method,
                stage_id,
                reason,
            } => format!(
                "método de ruído '{method}' não suportado no estágio {stage_id}: {}",
                self.unsupported_noise_method_reason(reason)
            ),
            StochasticError::DimensionExceedsCapacity {
                dim,
                max_dim,
                method,
            } => format!(
                "a dimensão de ruído {dim} excede a dimensão máxima suportada {max_dim} para \
                 {method}"
            ),
            StochasticError::MissingScenarioSource { scheme, reason } => {
                format!("origem de cenários ausente para o esquema '{scheme}': {reason}")
            }
        }
    }

    fn policy_load_error(&self, err: &FullFcfLoadError) -> String {
        match err {
            FullFcfLoadError::MissingPolicyDirectory { kind, path } => {
                let requirement = match kind {
                    FullFcfLoadKind::WarmStart => {
                        "Não é possível usar a partida a quente (warm-start) sem uma política \
                         anterior."
                    }
                    FullFcfLoadKind::Resume => "Não é possível retomar sem um checkpoint anterior.",
                    FullFcfLoadKind::SimulationOnly => {
                        "Não é possível executar o modo somente simulação sem uma política \
                         treinada."
                    }
                };
                format!(
                    "Diretório da política não encontrado: {}. {requirement}",
                    path.display()
                )
            }
            FullFcfLoadError::Read { source } => format!(
                "falha ao ler o checkpoint da política: {}",
                self.output_error(source)
            ),
            FullFcfLoadError::Refused(source)
            | FullFcfLoadError::FcfConstruction { source, .. } => self.sddp_error(source),
        }
    }

    fn checkpoint_write_prefix(&self, iteration: u64) -> String {
        format!("gravação do checkpoint na iteração {iteration}")
    }

    fn forward_pass_export_write_prefix(&self, iteration: u64) -> String {
        format!("gravação da exportação das simulações forward na iteração {iteration}")
    }

    fn lp_infeasible(&self, stage: usize, iteration: u64, scenario: usize) -> String {
        format!("PL inviável no estágio {stage}, iteração {iteration}, cenário {scenario}")
    }

    fn load_error(&self, err: &LoadError) -> String {
        match err {
            LoadError::IoError { path, source } => {
                format!("erro de E/S ao ler {}: {source}", path.display())
            }
            LoadError::ParseError { path, detail } => format!(
                "erro de análise sintática em {}: {}",
                path.display(),
                self.parse_detail(detail)
            ),
            LoadError::SchemaError {
                path,
                field,
                reason,
            } => format!(
                "erro de esquema em {}, campo {field}: {}",
                path.display(),
                self.schema_reason(reason)
            ),
            LoadError::ConstraintError { reason } => {
                format!("violação de restrição: {}", self.constraint_reason(reason))
            }
        }
    }

    fn output_error(&self, err: &OutputError) -> String {
        match err {
            OutputError::IoError { path, source } => {
                format!("erro de E/S ao acessar {}: {source}", path.display())
            }
            OutputError::SerializationError { entity, message } => {
                format!("erro de serialização da entidade {entity}: {message}")
            }
            OutputError::SchemaError {
                file,
                column,
                message,
            } => format!("erro de esquema em {file}, coluna {column}: {message}"),
            OutputError::ManifestError {
                manifest_type,
                message,
            } => format!("erro de manifesto para {manifest_type}: {message}"),
            OutputError::ForeignEntry { dir, entry } => format!(
                "gravação do checkpoint recusada: {}, encontrado em {}, não faz parte de um \
                 checkpoint (manifest.bin, metadata.json, cuts/, basis/, states/); mova-o para \
                 outro local ou grave o checkpoint em outro diretório",
                entry.display(),
                dir.display()
            ),
        }
    }

    fn statistics_error(&self, err: &StatisticsError) -> String {
        match err {
            StatisticsError::Io { path, source } => {
                format!("erro de E/S ao acessar {}: {source}", path.display())
            }
            StatisticsError::Parquet { path, message } => {
                format!("não foi possível decodificar {}: {message}", path.display())
            }
            StatisticsError::Write(inner) => self.output_error(inner),
            StatisticsError::NonFiniteValues {
                tree,
                iteration,
                columns,
            } => {
                let columns = columns
                    .iter()
                    .map(|c| {
                        let ids = c
                            .scenario_ids
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!(
                            "{}/{}: {} {} {} {ids}",
                            c.family,
                            c.column,
                            c.count,
                            plural(c.count, "valor", "valores"),
                            match iteration {
                                None => plural(c.scenario_ids.len(), "no cenário", "nos cenários"),
                                Some(_) => plural(
                                    c.scenario_ids.len(),
                                    "na simulação forward",
                                    "nas simulações forward"
                                ),
                            }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                let at = iteration.map_or_else(String::new, |i| format!(", iteração {i}"));
                format!(
                    "valores brutos não finitos em {}{at}: {columns}",
                    tree.display()
                )
            }
            StatisticsError::MixedWeights { path } => format!(
                "os pesos dos cenários estão presentes em alguns cenários e ausentes em outros em {}",
                path.display()
            ),
            StatisticsError::CensusWeightSum { path, sum } => {
                format!(
                    "os pesos do censo somam {sum}, não 1, em {}",
                    path.display()
                )
            }
            StatisticsError::MissingScenarioFile {
                iteration,
                family,
                scenario_ids,
            } => {
                let ids = scenario_ids
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let n = scenario_ids.len();
                let lacks = plural(n, "não tem", "não têm");
                match iteration {
                    None => format!(
                        "{} {ids} {lacks} um arquivo de saída {family} que outros cenários têm",
                        plural(n, "o cenário", "os cenários")
                    ),
                    Some(i) => format!(
                        "{} {ids} da iteração {i} {lacks} um arquivo de saída {family} que outras simulações forward têm",
                        plural(n, "a simulação forward", "as simulações forward")
                    ),
                }
            }
            StatisticsError::NoScenarioLeft { path } => {
                format!("nenhum cenário restou para agregar em {}", path.display())
            }
            StatisticsError::DuplicateScenarioId { path, scenario_id } => {
                format!(
                    "id de cenário {scenario_id} duplicado em {}",
                    path.display()
                )
            }
            StatisticsError::NegativeScenarioId { path, scenario_id } => {
                format!("id de cenário {scenario_id} negativo em {}", path.display())
            }
            StatisticsError::UnexpectedSchema { path, message } => {
                format!("esquema inesperado em {}: {message}", path.display())
            }
            StatisticsError::RowCountMismatch {
                path,
                expected,
                found,
            } => format!(
                "{} tem {found} linhas, eram esperadas {expected}",
                path.display()
            ),
            StatisticsError::ColumnMismatch { path, column, row } => format!(
                "a coluna {column} difere da do primeiro cenário na linha {row} em {}",
                path.display()
            ),
            StatisticsError::UnknownBlock { stage_id, block_id } => {
                format!("o patamar {block_id} do estágio {stage_id} não é declarado pelo estudo")
            }
            StatisticsError::UnknownOwningBus { family, entity_id } => format!(
                "a entidade {entity_id} de {family} pertence a um barramento que o estudo não declara"
            ),
        }
    }

    fn validation_header(&self, errors: usize, warnings: usize, path: impl Display) -> String {
        let error_word = plural(errors, "erro", "erros");
        let warning_word = plural(warnings, "aviso", "avisos");
        format!("Validação: {errors} {error_word}, {warnings} {warning_word} em {path}")
    }

    fn validate_serialize_error(&self, err: impl Display) -> String {
        format!("falha ao serializar a saída do comando validate: {err}")
    }

    fn case_dir_not_found(&self, path: impl Display) -> String {
        format!("diretório do caso não encontrado: {path}")
    }

    fn schema_generation_failed(&self, err: impl Display) -> String {
        format!("falha ao gerar o esquema: {err}")
    }

    fn schema_serialization_error(&self, filename: impl Display, source: impl Display) -> String {
        format!("erro de serialização do esquema {filename}: {source}")
    }

    const INIT_TEMPLATE_ARG_MISSING: &'static str =
        "argumento do modelo de caso ausente apesar do contrato do clap";
    const INIT_DIRECTORY_ARG_MISSING: &'static str =
        "argumento do diretório ausente apesar do contrato do clap";

    fn init_unknown_template(&self, name: impl Display, available: impl Display) -> String {
        format!("modelo de caso '{name}' desconhecido. Modelos de caso disponíveis: {available}")
    }

    fn init_directory_not_empty(&self, path: impl Display) -> String {
        format!("o diretório '{path}' já existe e não está vazio")
    }

    fn init_directory_not_empty_context(&self, path: impl Display) -> String {
        format!("use --force para sobrescrever os arquivos existentes em '{path}'")
    }

    fn init_creating_directory(&self, path: impl Display) -> String {
        format!("criação do diretório '{path}'")
    }

    const ROOT_CONFIG_MISSING: &'static str =
        "root_config era None no processo (rank) 0 \u{2014} invariante interna violada";

    fn rank_panicked(&self, rank: usize) -> String {
        format!("processo (rank) {rank}: ocorreu um panic; abortando a execução MPI")
    }

    fn rank_prefix(&self, rank: usize) -> String {
        format!("processo (rank) {rank}:")
    }

    fn solver_stats_counter_overflow(&self, label: impl Display, value: u64) -> String {
        format!(
            "o contador de estatísticas do solver '{label}' = {value} \
             excede 2^53 (limite de precisão inteira de f64). O empacotamento do \
             allreduce(Sum) do MPI perderia precisão. \
             Reduza o número de iterações ou divida a execução."
        )
    }

    fn training_failed_trace(&self, iterations: u64, error: impl Display) -> String {
        let iteration_word = plural(iterations, "iteração", "iterações");
        format!("treinamento falhou após {iterations} {iteration_word}: {error}")
    }

    const BOUNDARY_POLICY_MISSING: &'static str = "o processo (rank) 0 não tem policy.boundary embora boundary_requirements indique presença \u{2014} invariante interna violada";

    fn boundary_reconciliation_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar a reconciliação da fronteira: {err}")
    }

    fn solver_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        format!("falha ao inicializar {solver}: {err}")
    }

    fn post_training_barrier_error(&self, err: impl Display) -> String {
        format!("erro na barreira pós-treinamento: {err}")
    }

    fn training_stats_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce das estatísticas do solver do treinamento: {err}")
    }

    fn signal_handler_registration_failed(&self, err: impl Display) -> String {
        format!("falha ao registrar o manipulador de sinais: {err}")
    }

    fn signal_reraise_failed(&self, signal: usize, err: impl Display) -> String {
        format!("falha ao reenviar o sinal {signal}: {err}")
    }

    fn rank_agreement_error(&self, err: impl Display) -> String {
        format!("erro no acordo entre os processos (ranks): {err}")
    }

    fn output_dir_not_shared(&self, output_dir: impl Display) -> String {
        format!(
            "o rank 0 gravou em {output_dir} um arquivo que outro rank não consegue ler: \
             --output deve indicar um diretório compartilhado por todos os ranks"
        )
    }

    const SIMULATION_DRAIN_PANICKED: &'static str =
        "a thread de gravação da simulação sofreu um panic";
    const SIMULATION_PEER_FAILED: &'static str =
        "outro processo (rank) falhou na simulação; falha em todos os processos em sincronia";
    const SETUP_PEER_FAILED: &'static str = "outro processo (rank) falhou ao carregar o caso ou a política; falha em todos os processos em sincronia";
    const PEER_RANK_CONTEXT: &'static str = "outro processo (rank)";
    const SIMULATION_PATH_CONTEXT: &'static str = "caminho da simulação";
    const SIMULATION_SOLVER_STATS_CONTEXT: &'static str = "estatísticas do solver da simulação";

    fn simulation_pool_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        format!("falha ao inicializar {solver} para o pool da simulação: {err}")
    }

    fn post_simulation_barrier_error(&self, err: impl Display) -> String {
        format!("erro na barreira pós-simulação: {err}")
    }

    fn simulation_cost_aggregation_error(&self, err: impl Display) -> String {
        format!("erro de agregação de custos da simulação: {err}")
    }

    fn simulation_metadata_count_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce das contagens dos metadados da simulação: {err}")
    }

    fn simulation_metadata_time_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce dos tempos dos metadados da simulação: {err}")
    }

    fn length_exchange_error(&self, context: impl Display, err: impl Display) -> String {
        format!("erro na troca de comprimentos ({context}): {err}")
    }

    fn simulation_path_gather_error(&self, err: impl Display) -> String {
        format!("erro no gather do caminho da simulação: {err}")
    }

    fn simulation_solver_stats_allreduce_error(&self, err: impl Display) -> String {
        format!("erro no allreduce das estatísticas do solver da simulação: {err}")
    }

    fn simulation_solver_stats_gather_error(&self, err: impl Display) -> String {
        format!("erro no gather das estatísticas do solver da simulação: {err}")
    }

    const CASE_DIR_DOES_NOT_EXIST: &'static str = "diretório do caso não existe";
    const RAYON_ZERO_THREADS: &'static str =
        "o rayon informou zero threads ativas \u{2014} estado inesperado";
    const RAYON_POOL_INIT_FAILED: &'static str =
        "falha ao inicializar o pool global de threads do rayon; usando o pool existente";
    const STOCHASTIC_CONTEXT_MISSING_ON_ROOT: &'static str =
        "contexto estocástico ausente no processo (rank) 0 após o carregamento bem-sucedido";
    const HYDRO_MODELS_MISSING_ON_ROOT: &'static str =
        "modelos de UHE ausentes no processo (rank) 0 após o carregamento bem-sucedido";
    const PRE_TRAINING_EXPORT_FAILED: &'static str = "a exportação pré-treinamento do processo (rank) 0 falhou; falha em todos os processos em sincronia";
    const ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN: &'static str =
        "o processo (rank) 0 resolveu um caminho de estimação, mas nenhuma origem de correlação";
    const RANK_CHECKED_ARTIFACTS: [&'static str; 8] = [
        "árvore de aberturas",
        "modelo PAR",
        "conjunto de modelos de UHE",
        "modelo de carga",
        "modelo de fonte não despachável",
        "biblioteca histórica de vazões de treinamento",
        "biblioteca histórica de vazões de simulação",
        "conjunto de modelos de PL dos estágios",
    ];

    fn non_root_hydro_preprocessing_error(&self, err: impl Display) -> String {
        format!("erro de pré-processamento dos modelos de UHE em processo (rank) não raiz: {err}")
    }

    fn rank_fingerprint_exchange_failed(&self, err: impl Display) -> String {
        format!(
            "falha na troca de impressões digitais (fingerprints) entre processos (ranks): {err}"
        )
    }

    fn rank_fingerprint_mismatch(&self, what: impl Display, min: u64, max: u64) -> String {
        format!(
            "o artefato '{what}' difere entre os processos (ranks MPI): impressões digitais \
             (fingerprints) de {min:#018x} a {max:#018x}; \
             todos os processos devem construir o mesmo artefato a partir das mesmas entradas"
        )
    }

    fn post_export_barrier_error(&self, err: impl Display) -> String {
        format!("erro na barreira pós-exportação: {err}")
    }

    fn hydro_model_summary_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar o resumo dos modelos de UHE: {err}")
    }

    fn provenance_report_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar o relatório de proveniência: {err}")
    }

    fn scaling_report_write_failed(&self, err: impl Display) -> String {
        format!("falha ao gravar o relatório de escalonamento: {err}")
    }

    fn stochastic_export_failed(&self, msg: impl Display) -> String {
        format!("falha na exportação estocástica ({msg})")
    }

    const BROADCAST_ROOT_FAILED: &'static str =
        "o processo (rank) 0 sinalizou falha na difusão (broadcast): comprimento 0";
    const BROADCAST_ROOT_VALUE_LOST: &'static str =
        "broadcast_value: o valor do processo (rank) raiz desapareceu após a serialização";

    fn broadcast_serialization_error(&self, err: impl Display) -> String {
        format!("erro de serialização: {err}")
    }

    fn broadcast_length_error(&self, err: impl Display) -> String {
        format!("erro de difusão (broadcast) do comprimento: {err}")
    }

    fn broadcast_length_conversion_error(&self, err: impl Display) -> String {
        format!("erro de difusão (broadcast) na conversão do comprimento: {err}")
    }

    fn broadcast_data_error(&self, err: impl Display) -> String {
        format!("erro de difusão (broadcast) dos dados: {err}")
    }

    fn broadcast_deserialization_error(&self, err: impl Display) -> String {
        format!("erro de desserialização: {err}")
    }

    const PARSE_TIP_LABEL: &'static str = "dica:";

    fn parse_invalid_value(&self, value: impl Display, arg: impl Display) -> String {
        format!("valor {value} inválido para {arg}")
    }

    fn parse_missing_value(&self, arg: impl Display) -> String {
        format!("é necessário um valor para {arg}, mas nenhum foi informado")
    }

    fn parse_value_validation(
        &self,
        value: impl Display,
        arg: impl Display,
        detail: impl Display,
    ) -> String {
        format!("valor {value} inválido para {arg}: {detail}")
    }

    fn parse_possible_values(&self, list: impl Display) -> String {
        format!("[valores possíveis: {list}]")
    }

    fn parse_similar_values(&self, count: usize, list: impl Display) -> String {
        let text = plural(
            count,
            "existe um valor semelhante",
            "existem alguns valores semelhantes",
        );
        format!("{text}: {list}")
    }

    fn parse_try_help(&self, flag: impl Display) -> String {
        format!("Para mais informações, tente {flag}.")
    }

    const PARSE_MISSING_REQUIRED: &'static str =
        "os seguintes argumentos obrigatórios não foram informados:";

    fn parse_unknown_argument(&self, arg: impl Display) -> String {
        format!("argumento {arg} inesperado")
    }

    fn parse_unknown_subcommand(&self, name: impl Display) -> String {
        format!("subcomando {name} não reconhecido")
    }

    fn parse_argument_conflict(&self, arg: impl Display, prior: impl Display) -> String {
        format!("o argumento {arg} não pode ser usado com {prior}")
    }

    fn parse_argument_repeated(&self, arg: impl Display) -> String {
        format!("o argumento {arg} não pode ser usado mais de uma vez")
    }

    fn parse_similar_arguments(&self, count: usize, list: impl Display) -> String {
        let text = plural(
            count,
            "existe um argumento semelhante",
            "existem alguns argumentos semelhantes",
        );
        format!("{text}: {list}")
    }

    fn parse_similar_subcommands(&self, count: usize, list: impl Display) -> String {
        let text = plural(
            count,
            "existe um subcomando semelhante",
            "existem alguns subcomandos semelhantes",
        );
        format!("{text}: {list}")
    }

    fn parse_trailing_value_tip(&self, arg: impl Display, suggestion: impl Display) -> String {
        format!("para passar {arg} como valor, use {suggestion}")
    }

    fn parse_integer_error(&self, err: &std::num::ParseIntError) -> String {
        match err.kind() {
            IntErrorKind::Empty => "o valor está vazio".to_string(),
            IntErrorKind::InvalidDigit => "não é um número inteiro".to_string(),
            IntErrorKind::PosOverflow => "número grande demais".to_string(),
            IntErrorKind::NegOverflow => "número pequeno demais".to_string(),
            _ => err.to_string(),
        }
    }

    fn parse_out_of_range(&self, value: i64, min: i64, max: i64) -> String {
        if value < min {
            format!("{value} é menor que o mínimo, {min}")
        } else {
            format!("{value} é maior que o máximo, {max}")
        }
    }

    fn parse_subcommand_argument_tip(&self, usage: impl Display) -> String {
        format!("use {usage}")
    }

    fn parse_double_dash_tip(&self, subcommand: impl Display, dashes: impl Display) -> String {
        format!("o subcomando {subcommand} existe; para usá-lo, remova o {dashes} antes dele")
    }

    fn parse_missing_subcommand(&self, name: impl Display) -> String {
        format!("{name} requer um subcomando, mas nenhum foi informado")
    }

    fn parse_subcommand_values(&self, list: impl Display) -> String {
        format!("[subcomandos: {list}]")
    }

    fn parse_unexpected_value(&self, value: impl Display, arg: impl Display) -> String {
        format!("valor {value} inesperado para {arg}; nenhum outro era esperado")
    }

    fn parse_argument_conflicts(&self, arg: impl Display) -> String {
        format!("o argumento {arg} não pode ser usado com:")
    }

    const PARSE_INVALID_UTF8: &'static str =
        "foi detectado UTF-8 inválido em um ou mais argumentos";
}

impl PtBr {
    fn generic_constraint_location(location: &str) -> &str {
        match location {
            "the lower bound" => "o limite inferior",
            "the upper bound" => "o limite superior",
            "the active_when condition" => "a condição active_when",
            other => other,
        }
    }

    fn policy_writer(software: Option<&str>, version: &str) -> String {
        match (software.filter(|name| !name.is_empty()), version) {
            (Some(name), "") => format!("{name}, que não registrou versão"),
            (Some(name), version) => format!("{name} {version}"),
            (None, "") => "um software que não registrou nome nem versão".to_string(),
            (None, version) => {
                format!("um software que não registrou nome, versão {version}")
            }
        }
    }
}
