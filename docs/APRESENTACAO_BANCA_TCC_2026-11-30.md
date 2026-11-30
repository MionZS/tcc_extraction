# Apresentação para Banca — TCC Engenharia Elétrica (UFPR)

> **Regra de uso:** estes slides são **apoio visual**. Tabelas e gráficos são exibidos sem parágrafos explicativos no slide; toda a fala e leitura numérica estão em `docs/ROTEIRO_EXPLICACOES_SLIDES_TCC_2026-11-30.md`.

---

## Slide 1 — Capa
**Análise de Padrões para Localização de Anomalias em Redes de Distribuição com Abordagens de Aprendizado de Máquina**
- **Autor:** Matheus Mion Chollet
- **Orientador:** Prof. Dr. Leandro dos Santos Coelho
- **Curso:** Engenharia Elétrica — UFPR | **Data:** 04/12/2026

---

## Slide 2 — Contexto e Problema
- Expansão AMI: curvas de 5–15 min, tensão/corrente, registradores e alarmes.
- **Dilema:** queda de consumo $\neq$ fraude.
  - Pode ser rotina, troca de medidor, falta de telemetria, evento de rede ou PNT.
- **Restrição operacional:** apenas uma fração das UCs pode ir a campo ($K$ limitado).
- **Pergunta:** *Como localizar e caracterizar padrões compatíveis com PNT em dados AMI de baixa frequência combinando consumo, física, comunicação e contexto?*

---

## Slide 3 — Histórico: Como Era Antes (`v0` / `v1` inicial)
- Premissa implícita: `1 UC = 1 NIO = 1 série`.
- Comitê inicial de **4 detectores** com normalização min–max **por lote**.
- Vetor único misturando atributos elétricos e lacunas de comunicação.
- Cobertura medida apenas pela **média dos dias presentes**.
- Regra física de desequilíbrio incluindo corrente (`IMBALANCE_MAX`) e leitura de arquivo único de alarmes.

---

## Slide 4 — Dificuldades Reais Encontradas (1/2): Dados e Física
1. **Troca de medidores e zeros à esquerda:** CIS e MDM divergiam no NIO; junção estática criava quebras falsas de consumo.
2. **Cadência heterogênea (5 vs. 10 min):** grade fixa de 5 min fazia medidor saudável de 10 min parecer com **50% de cobertura** (ex.: UC `685***20`).
3. **Desequilíbrio espúrio na madrugada:** correntes de *standby* ($< 1{,}0\ \mathrm{A}$) e fases inexistentes geravam falsos alarmes.
4. **Silêncios prolongados:** medidor mudo por **15 dias seguidos** mantinha ~99% de cobertura nos 15 dias presentes e vazava para o modelo elétrico (**31,0%** na Base B).

---

## Slide 5 — Dificuldades Reais Encontradas (2/2): Modelagem e Escala
5. **Deriva de escala (*batch drift*):** `MinMaxScaler` por lote deslocava escores em até **0,2291** ao remover 1% de outliers.
6. **Gatilho excessivo do bônus físico:** filtro `IMBALANCE_MAX` ativava $+0{,}15$ em **46,73%** da coorte (30.694 UCs) em vez de apenas **0,19%**.
7. **Alarmes invisíveis:** rotina buscava arquivo monolítico inexistente em vez das partições (`> 1,7 milhão` de eventos reais).
8. **Ausência de rótulos OS/TOI:** impossível treinar supervisionado ou medir *yield* real em campo.

---

## Slide 6 — Arquitetura Multivisão (`v2` Saneada)
- **Camada 1 — Dados & Qualidade:** vínculo `UC--NIO` por vigência, cadência nativa, saneamento $\bar{I} \ge 1{,}0\ \mathrm{A}$ ($P_{90}$), gate duplo ($\ge 70\%$ **e** $\ge 18$ dias confiáveis) $\to S_{\text{comm}}$.
- **Camada 2 — Especialistas Isolados:**
  - $S_{\text{elec}}$ (6 detectores: IF, LOF, ECOD, COPOD, HBOS, PCA; $P_{01}$--$P_{99}$ congelado)
  - CPD / CUSUM (quebras longitudinais $t^*$)
  - $S_{\text{behavior}}$ (PCA + K-Means em curvas de 24h)
  - $S_{\text{tamper}}$ (alarmes particionados)
- **Camada 3 — Contexto & Rede:** regras PRODIST Módulo 8 + MoE por alimentador + filtro coletivo ($\ge 60\%$ do trafo).

---

## Slide 7 — Reconciliação de Populações e Cortes

| Recorte / Execução | Período / Corte | Unidade ($N$) | Seleção Principal |
|---|---|---:|---|
| Cadastro histórico | 01/08--19/11/2026 | 69.895 UCs | 72.661 NIOs; 23 alimentadores |
| Consolidado exploratório | 4 cortes (ref. 20/11) | 66.099 UCs | 62.766 $\ge 70\%$ / 3.333 $< 70\%$ |
| Treino congelado (OOT) | 31/08, 30/09, 31/10 | 189.341 amostras | Fit exclusivo pré-novembro ($\tau=0{,}5131$) |
| Inferência OOT `v1` (Base A) | 19/11/2026 | 65.686 UCs | 62.857 elegíveis; 6.037 candidatas |
| Variante `v2` saneada | 19/11 e 25/11/2026 | 65.686 / 65.640 | 4.298 (19/11) / 4.300 (25/11) na fila |
| Perturbações (Base B) | Cópias em memória | 100 séries ($N=800$) | 23 cenários; orçamento $K=400$ |

---

## Slide 8 — Auditoria P0: Sensibilidade e Correlações
*(Inserir lado a lado: `fig_p0_04_sensibilidade_gating_congelado.pdf` e `fig_p0_02_correlacao_detectores_revisada.pdf`)*

| Limiar de Cobertura | Elegíveis | Quarentena | Brutos ($\ge \tau$) | Retidos | Interceptados |
|---:|---:|---:|---:|---:|---:|
| 50% | 63.371 | 2.315 | 6.916 | 6.215 | 701 |
| **70% (padrão)** | **62.857** | **2.829** | **6.916** | **6.038** | **878** |
| 80% | 61.530 | 4.156 | 6.916 | 5.821 | 1.095 |
| 90% | 59.091 | 6.595 | 6.916 | 5.379 | 1.537 |

---

## Slide 9 — Ablação Sob Orçamento Fixo (Base A e Base B)
*(Inserir `fig_p1_16b_ablacao_variantes_base_b.pdf`)*

| Indicador | Baseline (V0) | Ensemble (V2) | Multivisão (V5) |
|---|---:|---:|---:|
| Quarentena ($<70\%$) vazada no Top-2.000 (Base A) | 138 | 0 | **0** |
| UCs com queda CPD $\ge 30\%$ no Top-2.000 (Base A) | 134 | 152 | **198** |
| F1 controlado em perturbações (Base B, $K=400$) | 68,25% | 69,25% | **76,00%** |
| Vazamento de lacunas de comunicação (Base B) | 31,50% | 22,00% | **18,00%** |
| Quedas $-50\%$ localizadas $\le 3$d / erro mediano | — | — | **82,0% / 0,0 dia** |
| Eventos coletivos isolados (80% circuito) | — | — | **16/16 (`GRID`)** |

---

## Slide 10 — Validação Multi-Corte (`v1` vs. `v2`: 19/11 $\to$ 25/11)
*(Inserir `fig_v2_02_comparacao_v1_vs_v2_auditoria.pdf`)*

| Execução (corte) | Elegíveis | Quarentena | Bônus físico (% coorte) | Anom. Elét. | $S_{\text{tamper}} \ge 0{,}7$ | Cand. Fila |
|---|---:|---:|---:|---:|---:|---:|
| `v1` (19/11, ref.) | 62.857 | 2.829 | 30.694 (46,73%) | 6.037 | 0 | 6.037 |
| `v1` (25/11, $+6$d) | 62.274 | 3.366 | 30.649 (46,69%) | 6.059 | 0 | 6.059 |
| `v2` (19/11, saneada) | 62.686 | 3.000 | **124 (0,19%)** | 3.455 | **1.377** | **4.298** |
| `v2` (25/11, $+6$d) | 62.185 | 3.455 | **122 (0,19%)** | 3.466 | **1.375** | **4.300** |

---

## Slide 11 — Estudos de Caso Reais (21/10 a 25/11/2026)
*(Inserir `fig_v2_03_evolucao_casos_reais_ate_25_nov.pdf`)*

- **UC `908***00`:** queda de FA ($-68{,}3\%$) + RA contínua $\to$ `POSSIVEL_GD_NAO_CADASTRADA` (`0,7827`).
- **UC `291***96`:** registrador avançou após retirada cadastral + silêncio após 05/11 $\to$ quarentena (`ANOMALIA_COMUNICACAO_ISOLADA`).
- **UC `685***20`:** cadência 10 min reconciliada (`50%` $\to$ `99,49%`) + consumo elevado $\to$ fila prioritária (`0,8937`).

---

## Slide 12 — Conclusões e Próximo Passo
1. **Estabilidade de escala:** $P_{01}$--$P_{99}$ congelado garante deslocamento `0,000000`; pesos estáveis ($\pm 20\%$ $\to$ Jaccard $\ge 0{,}972$).
2. **Complementaridade:** gate zera quarentena no Top-2.000; multivisão eleva F1 na Base B de `68,25%` para `76,00%`.
3. **Persistência real (+6 dias):** `89,85%` (`v1` Top-2k), `88,00%` (`v2` Top-2k) e `91,51%` na carteira completa `v2` (`3.933/4.298`).
4. **Continuidade:** piloto aleatorizado (Cap. 12, $K=2.000$, reserva $K_{\text{novo}}=800$) para vincular a fila `v2` a desfechos reais de OS/TOI.
