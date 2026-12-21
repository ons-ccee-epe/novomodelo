use std::fmt::Display;

use super::super::CommandText;
use super::{PtBr, plural};

impl CommandText for PtBr {
    fn validate_valid_case(
        &self,
        buses: usize,
        hydros: usize,
        thermals: usize,
        lines: usize,
    ) -> String {
        let bus_word = plural(buses, "barramento", "barramentos");
        let line_word = plural(lines, "linha", "linhas");
        format!(
            "Caso válido: {buses} {bus_word}, {hydros} UHE, {thermals} UTE, {lines} {line_word}"
        )
    }

    fn validate_boundary_priced(
        &self,
        boundary_date: impl Display,
        cuts: usize,
        active: usize,
    ) -> String {
        format!(
            "política de fronteira precificada em {boundary_date}: {cuts} {}, {active} {}",
            plural(cuts, "corte", "cortes"),
            plural(active, "ativo", "ativos")
        )
    }

    const VALIDATE_BOUNDARY_DIMENSION_ONLY: &'static str = "carregamento verificado apenas pelas dimensões (manifesto de entidades ausente); sem contagem por família";

    fn validate_boundary_reconciliation(&self, detail: impl Display) -> String {
        format!("reconciliação da política de fronteira: {detail}")
    }

    const BANNER_TAGLINE: &'static str = "Sistemas elétricos de potência em Rust";

    const VERSION_SOLVER_LABEL: &'static str = "solver:      ";
    const VERSION_COMM_LABEL: &'static str = "comunicação: ";
    const VERSION_CODECS_LABEL: &'static str = "codecs:      ";
    const VERSION_ARCH_LABEL: &'static str = "arquitetura: ";
    const VERSION_BUILD_LABEL: &'static str = "compilação:  ";

    fn version_solver(&self, name: impl Display, version: impl Display) -> String {
        format!("{}{name} {version}", Self::VERSION_SOLVER_LABEL)
    }

    fn version_comm(&self, backend: impl Display) -> String {
        format!("{}{backend}", Self::VERSION_COMM_LABEL)
    }

    fn version_codecs(&self, codecs: impl Display) -> String {
        format!("{}{codecs}", Self::VERSION_CODECS_LABEL)
    }

    fn version_arch(&self, arch: impl Display, os: impl Display) -> String {
        format!("{}{arch}-{os}", Self::VERSION_ARCH_LABEL)
    }

    fn version_build(&self, profile: impl Display) -> String {
        format!("{}{profile}", Self::VERSION_BUILD_LABEL)
    }

    fn schema_exported(&self, count: usize, output_dir: impl Display) -> String {
        let exported_word = plural(
            count,
            "arquivo de esquema exportado",
            "arquivos de esquema exportados",
        );
        format!("{count} {exported_word} para {output_dir}")
    }

    const INIT_1DTOY_DESCRIPTION: &'static str = "Sistema hidrotérmico de barramento único, com uma usina hidrelétrica e duas usinas termelétricas, em um horizonte finito de 4 estágios";
    const INIT_1DTOY_CONFIG_DESCRIPTION: &'static str = "Configuração do algoritmo: treinamento (simulações forward, critérios de parada) e parâmetros da simulação";
    const INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION: &'static str = "Condições de contorno: armazenamento inicial do reservatório de cada usina hidrelétrica no início do horizonte de estudo";
    const INIT_1DTOY_PENALTIES_DESCRIPTION: &'static str = "Custos globais de penalidade por violação de restrições (déficit, excesso, vertimento, limites de armazenamento etc.)";
    const INIT_1DTOY_STAGES_DESCRIPTION: &'static str = "Definição do horizonte de estudo: tipo de grafo da política, taxa de desconto, datas dos estágios, patamares de carga e número de cenários";
    const INIT_1DTOY_BUSES_DESCRIPTION: &'static str =
        "Definições dos barramentos elétricos com segmentos de custo de déficit";
    const INIT_1DTOY_HYDROS_DESCRIPTION: &'static str = "Definições das usinas hidrelétricas: limites do reservatório, limites de vazão defluente, modelo da turbina e limites de geração";
    const INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION: &'static str = "Configuração do modelo de produção por (UHE, estágio), com o coeficiente de produtibilidade";
    const INIT_1DTOY_LINES_DESCRIPTION: &'static str =
        "Definições das linhas de transmissão (vazias neste exemplo de barramento único)";
    const INIT_1DTOY_THERMALS_DESCRIPTION: &'static str = "Definições das usinas termelétricas com segmentos de custo por partes e limites de geração";
    const INIT_1DTOY_INFLOW_STATS_DESCRIPTION: &'static str = "Estatísticas sazonais do modelo PAR(p) para a geração de cenários de afluência das UHEs (média, desvio padrão, correlações por defasagem)";
    const INIT_1DTOY_LOAD_STATS_DESCRIPTION: &'static str = "Estatísticas sazonais do modelo PAR(p) para a geração de cenários de carga elétrica (média, desvio padrão, correlações por defasagem)";
    const INIT_NEXT_STEPS: &'static str = "Próximos passos:";

    fn init_created(&self, directory: impl Display, template: impl Display) -> String {
        format!("Diretório do caso {directory} criado a partir do modelo de caso '{template}':")
    }

    const RUN_NOTHING_TO_DO: &'static str =
        "Treinamento desabilitado, simulação desabilitada \u{2014} nada a fazer.";
    const WRITING_TRAINING_OUTPUTS: &'static str =
        "Gravando os arquivos de saída do treinamento...";
    const WRITING_SIMULATION_OUTPUTS: &'static str =
        "Gravando os arquivos de saída da simulação...";
    const WRITING_SIMULATION_STATISTICS: &'static str = "Gravando as estatísticas da simulação...";
    const WRITING_FORWARD_PASS_STATISTICS: &'static str =
        "Gravando as estatísticas das simulações forward...";

    fn training_failed_partial_outputs(
        &self,
        iterations: u64,
        output_dir: impl Display,
        policy_dir: impl Display,
    ) -> String {
        let iteration_word = plural(iterations, "iteração", "iterações");
        format!(
            "O treinamento falhou após {iterations} {iteration_word}. Arquivos de saída parciais \
             gravados em {output_dir}; a política parcial está em {policy_dir}."
        )
    }

    const POLICY_LOADING_WARM_START: &'static str =
        "Carregando a política anterior para o treinamento com partida a quente (warm-start)...";
    const POLICY_LOADING_RESUME: &'static str =
        "Carregando o checkpoint anterior para a retomada do treinamento...";
    const POLICY_LOADING_SIMULATION_ONLY: &'static str =
        "Treinamento desabilitado. Carregando a política para o modo somente simulação...";

    fn policy_warm_start_loaded(&self, cuts_per_stage: usize) -> String {
        let cut_word = plural(
            cuts_per_stage,
            "corte por estágio carregado",
            "cortes por estágio carregados",
        );
        format!("Partida a quente (warm-start): {cuts_per_stage} {cut_word} da política anterior.")
    }

    fn policy_resume_already_complete(&self, completed: u64, max_iterations: u64) -> String {
        let iteration_word = plural(completed, "iteração", "iterações");
        format!(
            "AVISO: o checkpoint já concluiu {completed} {iteration_word} \
             (max_iterations = {max_iterations}). Nenhum treinamento adicional será executado."
        )
    }

    fn policy_resume_loaded(&self, cuts_per_stage: usize, completed: u64) -> String {
        let cut_word = plural(cuts_per_stage, "corte carregado", "cortes carregados");
        format!(
            "Retomada: {cuts_per_stage} {cut_word} por estágio, \
             retomando a partir da iteração {completed}."
        )
    }

    const EXPORTING_STOCHASTIC_ARTIFACTS: &'static str = "Exportando artefatos estocásticos...";

    fn loading_case(&self, path: impl Display) -> String {
        format!("Carregando o caso: {path}")
    }

    fn no_statistics_source(&self, output_dir: impl Display) -> String {
        format!(
            "nenhuma simulação ou treinamento concluído com exportação das simulações forward em {output_dir}"
        )
    }

    fn statistics_source_skipped(&self, tree: impl Display) -> String {
        format!("{tree} não encontrado: ignorado")
    }

    fn boundary_inflow_lag_depth(&self, depth: u32) -> String {
        format!("Política de fronteira: profundidade de defasagem de afluência {depth}")
    }
}
