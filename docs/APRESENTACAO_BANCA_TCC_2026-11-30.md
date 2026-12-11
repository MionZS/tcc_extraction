# Apresentação para Banca — TCC Engenharia Elétrica (UFPR) — 21 Slides

> **Regra de uso:** estes **21 slides** são apoio visual enxuto para ~18–20 min de apresentação. Tabelas e gráficos são exibidos **sem parágrafos explicativos** no slide; toda a fala e leitura numérica estão em `docs/ROTEIRO_EXPLICACOES_SLIDES_TCC_2026-11-30.md`.

---

## Slide 1 — Capa
**Análise de Padrões para Localização de Anomalias em Redes de Distribuição com Abordagens de Aprendizado de Máquina**
- **Autor:** Matheus Mion Chollet
- **Orientador:** Prof. Dr. Leandro dos Santos Coelho
- **Curso:** Engenharia Elétrica — UFPR | **Defesa:** 04/12/2026

---

## Slide 2 — Contexto: Medição Inteligente (AMI) e PNT
- Transição do faturamento mensal para telemetria de **5–15 min** (energia, tensão, corrente, registradores, alarmes).
- **Oportunidade:** localizar desvios no tempo e no alimentador.
- **Limite do estudo:** avaliação **retrospectiva e controlada** sobre dados AMI reais, **sem rótulos de OS/TOI** em campo.

---

## Slide 3 — Problema de Pesquisa e Restrição Operacional
- **Dilema:** queda de consumo $\neq$ fraude.
  - Pode ser mudança de rotina, troca de medidor, perda de pacotes, evento de rede ou PNT.
- **Restrição:** equipe de campo inspeciona apenas uma fração das UCs ($K$ limitado).
- **Pergunta:** *Como detectar, localizar e caracterizar padrões compatíveis com PNT em dados AMI de baixa frequência combinando consumo, física, comunicação e contexto?*

---

## Slide 4 - Resposta antecipada: objetivo, entrega e evidência
- **Objetivo:** localizar e caracterizar desvios por UC e período; priorizar investigação sob capacidade limitada, sem inferir fraude automaticamente.
- **Entrega:** séries UC--NIO reconstruídas, especialistas por tipo de evidência, quarentena de comunicação e fila auditável.
- **Evidência principal:** Base A real (65.686 UCs); gate reduziu de 138 para 0 as quarentenas no Top-2.000. Base B controlada: F1 de 68,25% (V0) para 76,00% (V5).
- **Limite:** sem inspeção de campo, não há medida de acerto comercial nem de fraude comprovada.

---

## Slide 5 — Dificuldades Reais (1/3): Identidade e Cadência
- Ponto de partida: a primeira versão supunha uma série por UC e misturava falhas de telemetria com desvio elétrico.
1. **Troca de medidores e zeros à esquerda:**
   - CIS e MDM divergiam no NIO (8 vs. 10 dígitos); junção estática criava quebras falsas de consumo.
2. **Cadência heterogênea (5 vs. 10 vs. 15 min):**
   - Grade fixa de 5 min fazia medidor saudável de 10 min parecer com **50% de cobertura** (ex.: UC `685***20`).

---

## Slide 6 — Dificuldades Reais (2/3): Física e Telemetria
3. **Desequilíbrio espúrio na madrugada:**
   - Correntes de *standby* ($< 1{,}0\ \mathrm{A}$) e fases fisicamente inexistentes geravam falsos alarmes.
4. **Silêncios prolongados:**
   - Medidor mudo por **15 dias seguidos** mantinha ~99% de cobertura nos 15 dias presentes e vazava para o domínio elétrico (**31,0%** na Base B).

---

## Slide 7 — Dificuldades Reais (3/3): Modelagem e Escala
5. **Deriva de escala (*batch drift*):** `MinMaxScaler` por lote deslocava escores em até **0,2291** ao remover 1% de outliers.
6. **Gatilho excessivo do bônus físico:** `IMBALANCE_MAX` ativava $+0{,}15$ em **46,73%** da coorte (30.694 UCs) em vez de **0,19%**.
7. **Alarmes invisíveis:** rotina buscava arquivo único inexistente em vez das partições (`> 1,7 milhão` de eventos reais).

---

## Slide 8 — Engenharia de Dados: Soluções Implementadas
- **Vínculo `UC--NIO` por vigência** + normalização canônica de seriais.
- **Saneamento físico:** fases ativas ($\max I > 0{,}1\ \mathrm{A}$), carga mínima ($\bar{I} \ge 1{,}0\ \mathrm{A}$), resumo por $P_{90}$ e descarte $< 50\ \mathrm{V}$.
- **Cadência nativa dinâmica:** denominador $1440 / \Delta t$ por equipamento.
- **Processamento colunar em Polars (*sinking*):** partições diárias recuperáveis, `QueuePool(5)` no Oracle e manifesto SHA-256.

---

## Slide 9 — Arquitetura Multivisão (`v2` Saneada)
- **Camada 1 — Qualidade & Gate Duplo:** cobertura $\ge 70\%$ **e** $\ge 18$ dias confiáveis ($S_{\text{comm}}$).
- **Camada 2 — Especialistas Isolados:**
  - **Firewall de subespaço:** variáveis de rádio/cobertura proibidas em $S_{\text{elec}}$.
  - $S_{\text{elec}}$ (6 detectores: IF, LOF, ECOD, COPOD, HBOS, PCA; $P_{01}$--$P_{99}$ congelado).
  - **CPD / CUSUM** (quebras longitudinais $t^*$) + **$S_{\text{behavior}}$** (PCA + K-Means 24h) + **$S_{\text{tamper}}$** (alarmes particionados).
- **Camada 3 — Contexto & Rede:** regras PRODIST Módulo 8 + MoE por alimentador + filtro coletivo ($\ge 60\%$ do trafo).

---

## Slide 10 — Plataforma Operacional: TUI e Cockpit Web
*(Inserir captura da TUI Rich / fluxo de treinamento)*
- **TUI (Rich + `uv`):** extração incremental, calendário de continuidade, auditoria de saúde, treino versionado e comparação de modelos.
- **Cockpit Web (protótipo):** visão de carteira por alimentador/categoria + Raio-X temporal por UC.

---

## Slide 11 — Base de Dados e Reconciliação de Populações

| Recorte / Execução | Período / Corte | Unidade ($N$) | Seleção Principal |
|---|---|---:|---|
| Cadastro histórico | 01/08--19/11/2026 | 69.895 UCs | 72.661 NIOs; 23 alimentadores |
| Consolidado exploratório | 4 cortes (ref. 20/11) | 66.099 UCs | 62.766 $\ge 70\%$ / 3.333 $< 70\%$ |
| Treino congelado (OOT) | 31/08, 30/09, 31/10 | 189.341 amostras | Fit pré-novembro ($\tau=0{,}5131$) |
| Inferência OOT `v1` (Base A) | 19/11/2026 | 65.686 UCs | 62.857 elegíveis; 6.037 candidatas |
| Variante `v2` saneada | 19/11 e 25/11/2026 | 65.686 / 65.640 | 4.298 (19/11) / 4.300 (25/11) na fila |
| Perturbações (Base B) | Cópias em memória | 100 séries ($N=800$) | 23 cenários; orçamento $K=400$ |

---

## Slide 12 — Auditoria P0: Sensibilidade do Gating Congelado
*(Inserir `fig_p0_04_sensibilidade_gating_congelado.pdf`)*

| Limiar de Cobertura | Elegíveis | Quarentena | Brutos ($\ge \tau$) | Retidos | Interceptados |
|---:|---:|---:|---:|---:|---:|
| 50% | 63.371 | 2.315 | 6.916 | 6.215 | 701 |
| **70% (padrão)** | **62.857** | **2.829** | **6.916** | **6.038** | **878** |
| 80% | 61.530 | 4.156 | 6.916 | 5.821 | 1.095 |
| 90% | 59.091 | 6.595 | 6.916 | 5.379 | 1.537 |

---

## Slide 13 — Auditoria P0: Correlações e Sensibilidade de Pesos
*(Inserir lado a lado: `fig_p0_02_correlacao_detectores_revisada.pdf` e `fig_p0_05_sensibilidade_pesos.pdf`)*
- **Spearman (62.857 elegíveis):** zero correlações negativas; bloco global $\rho \in [0{,}78;\,0{,}96]$; LOF ($\rho=0{,}46$) e PCA ($\rho=0{,}41$).
- **Pesos ($\pm 20\%$):** Jaccard Top-2.000 entre `0,9724` e `0,9940` ($\rho > 0{,}9994$).
- **Escala congelada ($P_{01}$--$P_{99}$):** deslocamento `0,000000` sob remoção de 1% de outliers (vs. `0,2291` no `batch_minmax`).

---

## Slide 14 — Base A: Avaliação Integrada na Coorte Real (65.686 UCs)
*(Inserir `fig_p1_15_comparacao_global_vs_contextual_moe.pdf`)*
- **CPD / CUSUM:** 63.719 UCs avaliadas em 8,96 s $\to$ 8.801 quebras (2.758 quedas $\ge 30\%$).
- **MoE sem vazamento (16 alimentadores, 58.820 UCs):** $\rho = 0{,}9670$ vs. global, **282 trocas** no Top-2.000 (Jaccard `0,7528`).
- **Orçamento $K = 2.000$:** vazamento de quarentenas cai de `138` (V0) e `257` (V1) para **`0`** (V2–V5).

---

## Slide 15 — Base B: Perturbações Controladas sobre 100 Séries Reais
*(Inserir `fig_p1_11_resposta_modelos_por_intensidade.pdf` e `fig_p1_12_desempenho_controlado_cpd.pdf`)*
- **Quedas $-50\%$:** CPD localiza **82,0%** em $\pm 3$ dias (**erro mediano = 0,0 dia**).
- **Rotação intradiária ($+4\ \mathrm{h}$, $\Delta\mathrm{kWh}=0$):** $S_{\text{behavior}}$ detecta **52,0%** (vs. `32,0%` no escore diário).
- **Injeção reversa solar:** **100,0%** detectada; **carga nula energizada:** `96,0%` (CPD) / `100,0%` ($S_{\text{behavior}}$).
- **Evento coletivo (80% do trafo):** **16/16** reclassificados como `GRID_DISTURBANCE` (`0,525` $\to$ `0,184`).

---

## Slide 16 — Ablação V0–V5 Sob Orçamento Fixo (Base A e Base B)
*(Inserir `fig_p1_16b_ablacao_variantes_base_b.pdf`)*

| Indicador | Baseline (V0) | Ensemble (V2) | Multivisão (V5) |
|---|---:|---:|---:|
| Quarentena ($<70\%$) vazada no Top-2.000 (Base A) | 138 | 0 | **0** |
| UCs com queda CPD $\ge 30\%$ no Top-2.000 (Base A) | 134 | 152 | **198** |
| F1 controlado em perturbações (Base B, $K=400$) | 68,25% | 69,25% | **76,00%** |
| Vazamento de lacunas de comunicação (Base B) | 31,50% | 22,00% | **18,00%** |
| Tempo computacional OOT (65.686 UCs) | 0,15 s | 11,04 s | **36,12 s** |

---

## Slide 17 — Validação Multi-Corte: `v1` vs. `v2` (19/11 $\to$ 25/11)
*(Inserir `fig_v2_02_comparacao_v1_vs_v2_auditoria.pdf`)*

| Execução (corte) | Elegíveis | Quarentena | Bônus físico (% coorte) | Anom. Elét. | $S_{\text{tamper}} \ge 0{,}7$ | Cand. Fila |
|---|---:|---:|---:|---:|---:|---:|
| `v1` (19/11, ref.) | 62.857 | 2.829 | 30.694 (46,73%) | 6.037 | 0 | 6.037 |
| `v1` (25/11, $+6$d) | 62.274 | 3.366 | 30.649 (46,69%) | 6.059 | 0 | 6.059 |
| `v2` (19/11, saneada) | 62.686 | 3.000 | **124 (0,19%)** | 3.455 | **1.377** | **4.298** |
| `v2` (25/11, $+6$d) | 62.185 | 3.455 | **122 (0,19%)** | 3.466 | **1.375** | **4.300** |

---

## Slide 18 - Mudança de patamar com telemetria íntegra
*Figuras: `figs/UC_5545544_30d_diario_censurada.svg` e `figs/UC_113354053_30d_diario_censurada.svg`; mostrar apenas rótulos mascarados.*
- `554****44`: FA média de 77,8 kWh/dia nos dez primeiros dias; 12,4 kWh/dia nos dez finais.
- `113****53`: série estável; 53,7 e 54,3 kWh/dia nos mesmos intervalos.
- Cobertura diária ≥ 70% em ambas. Investigar causas antes de classificar a mudança.

---

## Slide 19 - Energia reversa persistente
*Figura: `figs/UC_44717253_30d_diario_censurada.svg`; comparação opcional: `figs/UC_66850339_30d_diario_censurada.svg`.*
- `447****53`: FA quase nula; RA > 1 kWh em 30/30 dias, cobertura diária ≥ 70%.
- `668****39`: FA mediana ≈ 7,1 kWh/dia, RA > 1 kWh em 29/30 dias.
- Verificar vínculo UC–NIO e cadastro de geração; fluxo reverso isolado não comprova irregularidade.

---

## Slide 20 — Operacionalização e Piloto Prospectivo (Cap. 12)
- **Cenário projetado:** $K = 2.000$ inspeções/mês, reserva de até 40% ($K_{\text{novo}} = 800$) para indicações do modelo.
- **Avaliação de campo:** sorteio aleatorizado por bloco de circuito/período comparando carteira convencional vs. modelo (`Yield@k`, `Lift@k`, $\Delta t$ e $\mathrm{EMV}_i = p_i\theta_i V_i - C_i$).

---

## Slide 21 — Conclusões
1. **Engenharia & Escala:** vínculo `UC--NIO`, saneamento sob carga e $P_{01}$--$P_{99}$ congelado (deslocamento `0,000000`).
2. **Complementaridade:** gate zera quarentena no Top-2.000; multivisão eleva F1 na Base B de `68,25%` para `76,00%`.
3. **Persistência (+6 dias):** `89,85%` (`v1` Top-2k), `88,00%` (`v2` Top-2k) e `91,51%` na carteira completa `v2` (`3.933/4.298`).
4. **Próximo passo:** piloto prospectivo para vincular a fila `v2` a desfechos reais de OS e TOI.

## Reserva para perguntas
- `908***00`, `291***96` e `685***20`: conservar figuras e interpretações do artigo para discutir queda com reversão, vínculo cadastral e cadência de 10 min.
- `958****12`: consumo direto elevado com RA presente em 28/30 dias.
- `997****30`: investigar os picos e a escala antes de interpretar escores extremos.
- Usar somente versões `*_censurada.svg` nos slides. Renomear os arquivos ao exportar para evitar números completos em caminhos ou metadados.
