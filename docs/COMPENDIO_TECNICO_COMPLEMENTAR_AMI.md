# Compêndio Técnico Complementar — Documentos Não Incorporados Diretamente ao LaTeX

**Data de consolidação:** 30/11/2026  
**Objetivo:** Reunir em um único documento a informação técnica ainda pertinente extraída dos documentos auxiliares que não foram incorporados integralmente ao manuscrito final (`docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/`).

---

## 1. Contratos de Dados e Layout de Features (`dataset_architecture_decision.md`, `dataset_layout_sklearn_tcc.md`, `nova_arquitetura_dados.md`, `data_dictionary_sample200.md`)
- **Grão canônico de modelagem:** `UC × cutoff_date` com separação estrita por prefixos:
  - `id__*`: chaves (`id__uc_id`, `meta__cutoff_date`), nunca entram em `X`.
  - `meta__*`: controle de qualidade, cobertura, alimentador, status de telecom (`CLEAN`, `DEGRADED`, `OFFLINE`), `meta__is_clean_for_train`.
  - `x__*`: matriz numérica de entrada aos detectores.
  - `y__*`: reservado para rótulos futuros de OS/TOI (`None` no estudo atual).
- **Camadas semânticas do Data Lake:** `uc_context`, `meter_installation_history` (vigência `UC--NIO`), `electrical_hierarchy`, `ami_interval`, `ami_instantaneous`, `ami_registers`, `alarm_events`, `meter_day_features`, `uc_window_features` e `training_dataset`.
- **Decisão de layout:** processamento colunar em Polars com gravação direta por *sinking* (`sink_parquet`), mantendo memória limitada (*bounded memory*) e recuperação por partição diária.

---

## 2. Saneamento Retroativo, Regras de Isolação e Classificação de Tensão (`paradigma_saneamento_retroativo_e_janelas.md`, `regras_isolacao_categorias_e_matriz_ml.md`, `voltage_disturbance_classification.md`)
- **Saneamento retroativo de janelas:**
  - Cortes mensais não sobrepostos (`31/08`, `30/09`, `31/10`, `19/11`, `25/11`) eliminam a autocorrelação de janelas deslizantes diárias (96,7% de sobreposição).
  - Estatísticas robustas (`median`, `MAD`, `slope`) são calculadas apenas nos dias confiáveis, enquanto `data_quality` preserva a cobertura sobre os 30 dias civis.
- **Regras de isolação e roteamento diagnóstico (9 categorias):**
  - Separação entre `OPERACAO_REGULAR`, `MUDANCA_CLASSE_COMPORTAMENTAL`, `GARGALO_COLETIVO_RF_MESH`, `ANOMALIA_COMUNICACAO_ISOLADA`, `INICIACAO_PERFIL_UC_NOVA`, `TRANSICAO_TROCA_MEDIDOR`, `POSSIVEL_GD_NAO_CADASTRADA`, `FALHA_METROLOGICA_MEDIDOR_TRAVADO` e `ANOMALIA_ELETRICA_SUSPEITA_FRAUDE_PNT`.
  - **Nota:** `IS_CANDIDATO_VISTORIA` exige elegibilidade elétrica + anomalia confirmada (ou $S_{\text{tamper}} \ge 0{,}70$ na variante `v2`), evitando que transições puramente comportamentais entrem na fila de campo.
- **Classificador auxiliar de tensão (`voltage_disturbance_classification.md`):**
  - Experimento auxiliar de classificação de distúrbios de tensão (afundamentos/elevações inspirados no PRODIST Módulo 8), mantido fora do fluxo principal de PNT por depender da cadência de 5/10 min (inadequada para transitórios subcíclicos).

---

## 3. Vulnerabilidades de Segurança e Operação (`vulnerabilities.md`)
- **Credenciais e banco corporativo:** senhas e strings de conexão Oracle nunca são versionadas; ficam em variáveis de ambiente / configuração local ignorada pelo Git.
- **Pool de conexões:** `QueuePool(pool_size=5, max_overflow=0)` com `pool_pre_ping=True` impede exaustão de sessões no banco corporativo.
- **Privacidade (LGPD):** saída pública (figuras, tabelas e relatórios) mascara obrigatoriamente `UC`, `NIO` e nomes de alimentadores (`Circuito F-01`..`F-22`).

---

## 4. Material Didático de Apoio (`Apostila_TCC_ML_Semana_1..3.md` e `APOSTILA_DOMINIO_E_REPOSITORIO_TCC_AMI.md`)
- As apostilas semanais (`Semana 1` a `Semana 3`) serviram de roteiro introdutório de Machine Learning (IF, LOF, PCA, K-Means, CPD) e foram **integralmente superadas** em profundidade e precisão pelo documento consolidado **[APOSTILA_DOMINIO_E_REPOSITORIO_TCC_AMI.md](file:///d:/Projects/tcc_extraction/docs/APOSTILA_DOMINIO_E_REPOSITORIO_TCC_AMI.md)**, que permanece ativo na raiz de `docs/`.
