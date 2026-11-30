# Relatório consolidado de funcionalidades e capítulos do TCC (Versão Final)

**Projeto:** `tcc_extraction`  
**Data da análise:** 30/11/2026  
**Documento-base:** `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/` (22 arquivos `.tex`, 13 capítulos + 2 apêndices)  
**Escopo:** código-fonte, scripts, consultas SQL, testes, suítes experimentais (P0/P1/`v2`), figuras e manuscrito LaTeX final.

---

## 1. Resumo executivo

O projeto consolidou integralmente as duas entregas principais e fechou o ciclo experimental retrospectivo sobre dados AMI reais (01/08 a 25/11/2026, 117 dias civis):

1. **Plataforma de engenharia de dados AMI**, cobrindo extração incremental idempotente, reconstrução temporal `UC--NIO`, saneamento físico sob carga, persistência por *sinking* em Polars, auditoria de integridade e interfaces (TUI Rich + protótipo Cockpit Web).
2. **Arquitetura multivisão de detecção de anomalias (`v1` e `v2`)**, combinando especialista de comunicação ($S_{\text{comm}}$), detecção de mudança de regime (CPD/CUSUM), perfis intradiários de 24h ($S_{\text{behavior}}$), comitê elétrico de 6 detectores ($S_{\text{elec}}$ com normalização quantílica congelada $P_{01}$--$P_{99}$), eventos físicos ($S_{\text{tamper}}$), regras determinísticas inspiradas no PRODIST Módulo 8 e roteamento hierárquico por alimentador (MoE) + filtro espacial de eventos coletivos.

Situação global frente à versão anterior (20/11/2026):

| Dimensão | Estado (20/11) | Estado Final (30/11) | Diagnóstico |
|---|---:|---:|---|
| Estrutura acadêmica | Avançada | **Concluída** | 13 capítulos + 2 apêndices em LaTeX (`abntex2`/`UFPR.sty`), zero refs quebradas |
| Engenharia de dados | Implementada | **Auditada** | `UC--NIO`, cadência nativa, saneamento de corrente ($\bar{I} \ge 1{,}0\ \mathrm{A}$, $P_{90}$), `QueuePool(5)` |
| Modelagem multivisão | Parcial | **Integrada (`v1` + `v2`)** | Base A (65.686 UCs reais), Base B (100 séries, 23 cenários), validação 19/11 $\to$ 25/11 |
| Auditorias P0 / P1 | Ausentes | **Concluídas** | Gating congelado ($\tau=0{,}5131$), 23 pesos, bônus $+0{,}15$, matriz Spearman/Pearson positiva |
| Estudos de caso | Prontos | **Reconciliados** | UCs `908***00`, `291***96` e `685***20` estendidas até 25/11/2026 |
| Validação de campo | Pendente | **Delimitada (Cap. 12)** | Piloto aleatorizado e equações de *yield*/EMV formulados; sem OS/TOI no TCC |
| Conformidade LGPD | Parcial | **Verificada** | Zero identificadores expostos; 22 alimentadores anonimizados (`Circuito F-01`..`F-22`) |

**Conclusão:** A lacuna de validação populacional existente em 20/11 foi fechada computacionalmente pelas campanhas de 25/11 (`c1539b4`), 26/11 (P0/P1/`v2`) e 27/11 (`87e6146` / `a53472a`). O limite do estudo permanece rigorosamente declarado: **avaliação retrospectiva e controlada sobre dados reais, sem vistorias de campo (OS/TOI)**.

---

## 2. Inventário técnico atualizado

| Grupo | Quantidade (20/11) | Quantidade (30/11) | Linhas aproximadas (30/11) |
|---|---:|---:|---:|
| Módulos Python em `src/` | 56 | **72** | **25.835** |
| Scripts Python em `scripts/` | 19 | **52** | **17.483** |
| Arquivos de teste em `tests/` | 39 | **45** | **6.321** |
| Consultas SQL em `queries/` | 13 | **14** | — |
| Fontes LaTeX (`.tex`) | — | **22** | **2.626** |
| Figuras PDF no manuscrito (`figuras/`) | 13 | **33** | — |

---

## 3. Mapa de capítulos da versão final (`docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/`)

| Cap. | Arquivo | Título / Escopo | Principais atualizações até 30/11 |
|---:|---|---|---|
| — | `00-dados.tex` | Resumo PT / Abstract EN | Separação de histórico vs. escores; retenção exata (`89,85%` `v1`, `88,00%` `v2` Top-2k; `91,51%` carteira `v2`) |
| 1 | `cap01.tex` | Introdução | Delimitação clara entre avaliação retrospectiva e piloto futuro |
| 2 | `cap02.tex` | Problema de pesquisa e objetivos | Questão principal enxuta; Tabela 1 atualizada com Base A, Base B e corte 25/11 (`v2`) |
| 3 | `cap03.tex` | Fundamentação metodológica | Remoção de "independência" estatística; foco em fontes distintas e escalas AMI |
| 4 | `cap04.tex` | Evolução metodológica e baseline | Tabela 2 ampliada com Base A, Base B ($N=800$, $K=400$) e validação temporal `v1`/`v2` |
| 5 | `cap05.tex` | Arquitetura de dados | Premissa `1 UC = 1 NIO = 1 série` integrada ao texto; *sinking* por partição diária |
| 6 | `cap06.tex` | Engenharia do pipeline | Seis problemas práticos do parque AMI (chaves `UC--NIO`, corrente $\ge 1{,}0\ \mathrm{A}$, cadência nativa, janelas mensais, `QueuePool(5)`, SHA-256) |
| 7 | `cap07.tex` | Análise exploratória (EDA) | Abertura direta pelos três recortes (69.895 cadastral; 66.099 exploratório; 65.686 / 65.640 OOT) |
| 8 | `cap08.tex` | Arquitetura analítica multivisão | 6 detectores ($P_{01}$--$P_{99}$), Tabela 7 (*Falha considerada*), motivação da variante `v2` |
| 9 | `cap09.tex` | Perfis de carga e resposta em dados reais | Divergência IF–LOF e encaminhamento da ressalva de vistoria |
| 10 | `cap12.tex` | Aplicação operacional e TUI | TUI Rich vs. Cockpit Web; métricas não supervisionadas (Spearman/Jaccard) em vez de F1 em base real |
| 11 | `cap13.tex` | Resultados e discussão | Tabela 9 de reconciliação (`tab:reconciliacao_populacoes`), P0 congelado (`6.038` vs `6.037` UC `109****40`), correlações positivas ($\rho \in [0{,}78;\,0{,}96]$), Base A & Base B (`68,25%` $\to$ `76,00%`), `v1` vs `v2` (19/11 e 25/11), 3 estudos de caso |
| 12 | `cap14.tex` | Operacionalização, governança e avaliação econômica | `\label{cap:operacionalizacao}`, fila $K=2.000$ / $K_{\text{novo}}=800$, *yield* e EMV simbólico |
| 13 | `cap15.tex` | Limitações e conclusões | Três ajustes `v2`, 4 conclusões técnicas e remissão por `\ref{cap:operacionalizacao}` ao piloto |
| Ap. A | `ap01.tex` | Proveniência e rastreabilidade | Tabela 17 com os 11 `run_id`s validados (25/11 a 27/11) |
| Ap. B | `ap02.tex` | Demonstrações controladas complementares | Painéis sintéticos didáticos (1.000 obs., semente 42) |

---

## 4. Evolução dos resultados consolidados (25/11 $\to$ 27/11)

- **Auditoria P0 (`20261127_102012` / `170937`):**
  - Gating congelado ($\tau_{\text{train}}=0{,}5131$): brutos constantes em `6.916`; a 70%, `6.038` retidos vs. `6.037` na fila OOT (diferença única na UC `109****40`, auditada em `uc_boundary_audit_109855540.json`).
  - Sensibilidade a pesos ($\pm 20\%$): Jaccard Top-2.000 entre `0,9724` e `0,9940` ($\rho > 0{,}9994$).
  - Correlações: zero negativas; bloco global/marginal $\rho \in [0{,}78;\,0{,}96]$; LOF ($\rho=+0{,}4609$) e PCA ($\rho=+0{,}4135$) aportam diversidade.
- **Multivisão Base A & Perturbações Base B (`20261126_172513` e `173223`):**
  - Base A ($K=2.000$): vazamento de quarentenas zerado (`138` $\to$ `0`); quedas CPD $\ge 30\%$ no Top-2.000 sobem de `134` para `198`; MoE produz `282` trocas.
  - Base B ($N=800$, $K=400$): F1 controlado sobe de `68,25%` (V0) para `76,00%` (V5); vazamento de lacunas cai de `31,50%` para `18,00%`; quedas $-50\%$ localizadas com erro mediano de `0,0` dia; `16/16` eventos coletivos isolados como `GRID_DISTURBANCE`.
- **Validação multi-corte `v1` vs. `v2` (`20261127_102118`):**
  - `v2` reduz bônus $+0{,}15$ de `46,73%` para `0,19%`, bloqueia `100%` dos silêncios de 15 dias (`31,0%` $\to$ `0,0%`) e ativa $S_{\text{tamper}} \ge 0{,}70$ em `1.377` (19/11) e `1.375` (25/11) UCs.
  - Retenção (19/11 $\to$ 25/11): `89,85%` (`v1` Top-2k), `88,00%` (`v2` Top-2k) e `91,51%` (`v2` carteira completa `3.933/4.298`).
