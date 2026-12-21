use super::super::HelpText;
use super::PtBr;

impl HelpText for PtBr {
    const WRITES_VALUE_LISTS: bool = true;
    const ABOUT: &'static str = "Otimização de sistemas elétricos de potência em Rust";
    const COLOR_HELP: &'static str = "Controla a saída colorida ANSI no stdout e no stderr [padrão: auto] [valores possíveis: auto, always, never]";
    const COLOR_LONG_HELP: &'static str = "Controla a saída colorida ANSI no stdout e no stderr.\n\n`always` força a ativação da cor (útil com `mpiexec`, que encaminha a saída por um canal que não é um TTY). `never` desativa toda a cor. `auto` deixa a detecção do terminal decidir.\n\nValores possíveis:\n- auto:   Ativa a cor no stdout e no stderr, em cada um que for um TTY (padrão)\n- always: Sempre emite sequências de escape de cor ANSI, mesmo quando a saída não é um TTY\n- never:  Nunca emite sequências de escape de cor ANSI\n\n[padrão: auto]";
    const COLOR_AUTO_HELP: &'static str =
        "Ativa a cor no stdout e no stderr, em cada um que for um TTY (padrão)";
    const COLOR_ALWAYS_HELP: &'static str =
        "Sempre emite sequências de escape de cor ANSI, mesmo quando a saída não é um TTY";
    const COLOR_NEVER_HELP: &'static str = "Nunca emite sequências de escape de cor ANSI";
    const INIT_ABOUT: &'static str =
        "Gera a estrutura de um novo diretório do caso a partir de um modelo de caso embutido";
    const RUN_ABOUT: &'static str =
        "Carrega um diretório do caso, treina uma política e executa a simulação";
    const VALIDATE_ABOUT: &'static str =
        "Valida um diretório do caso e imprime um relatório de diagnóstico estruturado";
    const STATISTICS_ABOUT: &'static str =
        "Reconstrói as árvores de estatísticas de um diretório de execução existente, sem resolver";
    const SCHEMA_ABOUT: &'static str =
        "Gerencia os arquivos JSON Schema dos tipos de entrada do diretório do caso";
    const VERSION_ABOUT: &'static str =
        "Imprime a versão, o backend do solver e as informações de compilação";
    const RUN_CASE_DIR_HELP: &'static str =
        "Caminho do diretório do caso que contém os arquivos de dados de entrada";
    const STATISTICS_CASE_DIR_HELP: &'static str =
        "Caminho do diretório do caso a partir do qual a execução foi feita";
    const RUN_OUTPUT_HELP: &'static str =
        "Diretório de saída dos resultados (padrão: `<CASE_DIR>/output/`)";
    const RUN_QUIET_HELP: &'static str =
        "Suprime o banner e as barras de progresso. Os erros continuam indo para o stderr";
    const RUN_THREADS_HELP: &'static str = "Threads de trabalho por processo (rank MPI) para o processamento paralelo de cenários. O padrão é 1 quando a opção é omitida";
    const STATISTICS_OUTPUT_HELP: &'static str = "Diretório da execução cujas árvores de estatísticas são reconstruídas (padrão: `<CASE_DIR>/output/`)";
    const STATISTICS_QUIET_HELP: &'static str = "Suprime as linhas de fontes ignoradas e as linhas de tempo, de modo que o stdout fica vazio. Os erros continuam indo para o stderr";
    const STATISTICS_THREADS_HELP: &'static str =
        "Threads de trabalho da etapa de estatísticas. O padrão é 1 quando a opção é omitida";
    const RUN_COMM_BACKEND_HELP: &'static str = "Backend de comunicação. `auto` (padrão) seleciona `mpi` quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`) e `local` caso contrário; `local` força a execução em processo único; `mpi` força o backend MPI (requer que o binário tenha sido compilado com a feature `mpi` e iniciado por um lançador MPI) [padrão: auto] [valores possíveis: auto, local, mpi]";
    const RUN_COMM_BACKEND_LONG_HELP: &'static str = "Backend de comunicação. `auto` (padrão) seleciona `mpi` quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`) e `local` caso contrário; `local` força a execução em processo único; `mpi` força o backend MPI (requer que o binário tenha sido compilado com a feature `mpi` e iniciado por um lançador MPI).\n\nValores possíveis:\n- auto:  Detecção automática (padrão): o backend MPI quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`); caso contrário, o backend local\n- local: Backend local de processo único\n- mpi:   Backend MPI; requer que o binário tenha sido compilado com a feature `mpi`\n\n[padrão: auto]";
    const COMM_BACKEND_AUTO_HELP: &'static str = "Detecção automática (padrão): o backend MPI quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`); caso contrário, o backend local";
    const COMM_BACKEND_LOCAL_HELP: &'static str = "Backend local de processo único";
    const COMM_BACKEND_MPI_HELP: &'static str =
        "Backend MPI; requer que o binário tenha sido compilado com a feature `mpi`";
    const VALIDATE_CASE_DIR_HELP: &'static str = "Caminho do diretório do caso a validar";
    const VALIDATE_JSON_HELP: &'static str = "Emite o resultado da reconciliação da fronteira como um único objeto JSON no stdout, em vez do relatório legível por humanos";
    const VALIDATE_OUTPUT_HELP: &'static str = "Diretório de saída com a política contra a qual é verificado o carregamento configurado de partida a quente (warm-start), de retomada ou do modo somente simulação (padrão: `<CASE_DIR>/output/`, como em `novomodelo run`)";
    const INIT_TEMPLATE_HELP: &'static str =
        "Nome do modelo de caso a partir do qual gerar a estrutura (por exemplo `1dtoy`)";
    const INIT_LIST_HELP: &'static str = "Lista todos os modelos de caso disponíveis e encerra";
    const INIT_FORCE_HELP: &'static str =
        "Sobrescreve os arquivos existentes no diretório de destino";
    const INIT_DIRECTORY_HELP: &'static str =
        "Diretório de destino em que os arquivos do modelo de caso serão gravados";
    const SCHEMA_EXPORT_ABOUT: &'static str =
        "Exporta os arquivos JSON Schema de todos os tipos de entrada para um diretório";
    const SCHEMA_OUTPUT_DIR_HELP: &'static str =
        "Diretório em que os arquivos de esquema serão gravados [padrão: .]";
    const SCHEMA_OUTPUT_DIR_LONG_HELP: &'static str = "Diretório em que os arquivos de esquema serão gravados.\n\nO diretório é criado se não existir. Os arquivos de esquema existentes são sobrescritos sem pedir confirmação (os esquemas são gerados, não editados à mão).\n\n[padrão: .]";
    const USAGE_HEADING: &'static str = "Uso";
    const ARGUMENTS_HEADING: &'static str = "Argumentos";
    const OPTIONS_HEADING: &'static str = "Opções";
    const COMMANDS_HEADING: &'static str = "Comandos";
    const HELP_FLAG_HELP: &'static str = "Imprime a ajuda (veja mais com '--help')";
    const HELP_FLAG_LONG_HELP: &'static str = "Imprime a ajuda (veja um resumo com '-h')";
    const HELP_SUBCOMMAND_ABOUT: &'static str =
        "Imprime esta mensagem ou a ajuda do(s) subcomando(s) informado(s)";
    const HELP_SUBCOMMAND_ARG_HELP: &'static str = "Imprime a ajuda do(s) subcomando(s)";
}
