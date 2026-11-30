# Registro Único de Documentos Desatualizados, Erros Superados e Substituições

**Data:** 30/11/2026  
**Fonte canônica vigente:** `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/` (commits `b78209a`, `304f8ff`, `a53472a`) e `docs/tcc_evidence/`.

Todos os arquivos listados abaixo foram **movidos para `docs/_arquivo_obsoleto/`** por estarem desatualizados, conterem números/regras anteriores ao saneamento (`v1`/`v2`) ou terem sido integralmente substituídos pelo manuscrito LaTeX final.

---

## 1. Manuscritos e Rascunhos de Artigo Superados

| Documento arquivado | O que estava desatualizado / errado | Onde foi substituído |
|---|---|---|
| `TCC_ARTIGO_FINAL_REVISADO_2026-11-18.md` | Versão em Markdown anterior às campanhas de 25/11 (`c1539b4`), P0/P1 (26/11) e `v2` (27/11); usava referências antigas de 4 detectores/lote | Manuscrito LaTeX completo em `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/` (`cap01.tex`–`cap15.tex`) |
| `ARTIGO_TECNICO_CONSOLIDADO_2026-11-26.md` | Rascunho intermediário pré-revisão editorial final e pré-correções da banca | `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/` |
| `artigo_arquitetura_e_modelos_especializados.md` | Descrevia versão preliminar de 4 detectores com `batch_minmax` | `cap08.tex` (6 detectores, $P_{01}$--$P_{99}$ congelado, `v2`) |
| `artigo_cockpit_analitico_ami.md` | Versão preliminar das interfaces | `cap12.tex` (TUI Rich + Cockpit Web) |
| `artigo_estudo_de_caso_completo.md` e `capitulo_estudo_de_caso_deteccao.md` | Casos antes da reconciliação final até 25/11/2026 | `cap13.tex` (Seção 11.8, estudos `908***00`, `291***96`, `685***20`) |
| `panorama_evolucao_e_roadmap.md` | Roadmap antigo pré-execução P0/P1/`v2` | `cap04.tex`, `cap13.tex` e `cap15.tex` |

---

## 2. Relatórios, Guias de Revisão e Changelogs Já Aplicados

| Documento arquivado | O que continha | Onde foi substituído / aplicado |
|---|---|---|
| `RELATORIO_FUNCIONALIDADES_E_CAPITULOS_TCC_2026-11-20.md` | Inventário de 20/11 (56 módulos, 10 falhas de teste, sem P0/P1/`v2`) | `docs/RELATORIO_FUNCIONALIDADES_E_CAPITULOS_TCC_2026-11-30.md` |
| `MAPA_CORRECOES_TCC_ORIENTADOR_2026-11-18.md` | Lista de correções da 1ª rodada | Aplicada integralmente em `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/` |
| `REVISAO_EDITORIAL_AMI_2026-11-27.md` | 45 pontos de edição da revisão manual de 27/11 | Aplicados nos commits `d1a639c`, `b78209a`, `304f8ff` e `a53472a` |
| `CHANGELOG_METODOLOGICO.md`, `GUIA_REPRODUCAO_EXPERIMENTOS.md`, `PENDENCIAS_EXTERNAS.md` | Notas curtas anteriores à suíte P0/P1/`v2` | `ap01.tex` (Tabela 17), `cap15.tex` e `docs/tcc_evidence/REPRODUCAO.md` |

---

## 3. Documentos Técnicos Consolidados no Compêndio

| Documento arquivado | Motivo | Onde foi consolidado |
|---|---|---|
| `Apostila_TCC_ML_Semana_1.md`, `Semana_2.md`, `Semana_3.md` | Apostilas introdutórias iniciais | `docs/APOSTILA_DOMINIO_E_REPOSITORIO_TCC_AMI.md` e `docs/COMPENDIO_TECNICO_COMPLEMENTAR_AMI.md` |
| `dataset_architecture_decision.md`, `dataset_layout_sklearn_tcc.md`, `nova_arquitetura_dados.md`, `data_dictionary_sample200.md` | Especificações de design de dados | `cap05.tex`, `cap06.tex`, `docs/data_contracts.md` e `docs/COMPENDIO_TECNICO_COMPLEMENTAR_AMI.md` |
| `paradigma_saneamento_retroativo_e_janelas.md`, `regras_isolacao_categorias_e_matriz_ml.md`, `voltage_disturbance_classification.md`, `vulnerabilities.md` | Notas de engenharia e segurança | `cap06.tex`, `cap08.tex` e `docs/COMPENDIO_TECNICO_COMPLEMENTAR_AMI.md` |
