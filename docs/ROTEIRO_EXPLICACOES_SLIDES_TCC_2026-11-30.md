# Roteiro de Explicações para os 20 Slides e Tabelas (Defesa TCC)

Este arquivo acompanha `docs/APRESENTACAO_BANCA_TCC_2026-11-30.md` (1 para 1). Como os slides mostram apenas tópicos, tabelas e gráficos limpos, use este roteiro para **explicar cada número, denominador e decisão técnica** à banca.

---

## Slides 1 a 3 — Abertura, Contexto e Problema
- **Slide 1–2:** Apresente o tema e já delimite o escopo: **avaliação retrospectiva e controlada sobre dados reais, sem OS/TOI de campo**.
- **Slide 3:** *"Uma queda de consumo em AMI não significa fraude. O desafio é localizar o desvio no tempo, separar falta de telemetria e eventos de rede de desvios individuais, e entregar uma fila auditável para capacidade limitada."*

---

## Slides 4 a 7 — Histórico e Dificuldades ("Como era antes e por que mudamos")
- **Slide 4 (`v0`/`v1` inicial):** Explique que o projeto começou com um pipeline clássico (`1 UC = 1 NIO`, 4 detectores com `batch_minmax`, vetor único, média simples de cobertura).
- **Slide 5 (Identidade e Cadência):**
  - *Troca de medidores:* 1.288 UCs tinham mais de um medidor; CIS e MDM divergiam em zeros à esquerda. Sem vigência temporal, a troca criava degrau falso.
  - *Cadência:* na UC `685***20`, dividir 6 leituras/h (10 min) por 12 slots (5 min) dava 50% constante.
- **Slide 6 (Física e Telemetria):**
  - *Madrugada:* correntes $< 1{,}0\ \mathrm{A}$ e fases inexistentes geravam desequilíbrio falso.
  - *Silêncios de 15 dias:* na `v1`, a cobertura média era calculada só nos dias presentes (~99%), deixando vazar 31% dos apagões de 15 dias para o modelo elétrico.
- **Slide 7 (Modelagem e Escala):**
  - *Batch drift:* `MinMaxScaler` por lote deslocava escores em até `0,2291` ao tirar 1% de outliers.
  - *Bônus $+0{,}15$:* na `v1`, `IMBALANCE_MAX` incluía corrente (`46,73%` da coorte = 30.694 UCs) em vez de apenas tensão/reversão (`0,19%`).
  - *Alarmes:* o código buscava `alarm_events.parquet` único em vez das partições.

---

## Slides 8 a 10 — Soluções, Arquitetura `v2` e Plataforma
- **Slide 8 (Engenharia):** Destaque as correções físicas ($\max I > 0{,}1\ \mathrm{A}$, $\bar{I} \ge 1{,}0\ \mathrm{A}$, $P_{90}$, $< 50\ \mathrm{V}$, $1440/\Delta t$) e operacionais (Polars *sinking*, `QueuePool(5)` no Oracle, SHA-256).
- **Slide 9 (Arquitetura `v2`):** *"Cada especialista responde a uma pergunta em seu próprio subespaço."* Enfatize o firewall de subespaço (rádio/cobertura fora de $S_{\text{elec}}$).
- **Slide 10 (TUI e Cockpit):** TUI Rich executa e audita; Cockpit Web (protótipo) filtra a carteira e mostra o Raio-X da UC.

---

## Slide 11 — Tabela de Reconciliação de Populações
- **Explicação dos denominadores:**
  - `69.895` (cadastro histórico), `66.099` (exploratório 20/11), `65.686` e `65.640` (OOT reais 19/11 e 25/11).
  - Treino congelado até `31/10/2026` (`189.341` amostras limpas) — **zero vazamento**.
  - **Base B:** $N = 800$ casos de 100 séries reais estratificadas (400 perturbações elétricas positivas, 200 lacunas de comunicação, 100 rotações de 4h, 100 controles limpos), orçamento $K = 400$.

---

## Slides 12 e 13 — Auditoria P0 (Gating, Correlações e Pesos)
- **Slide 12 (Gating Congelado):** Com modelo e limiar congelados ($\tau = 0{,}5131$), os brutos ficam constantes em `6.916`. A 70%, ficam `6.038` retidos vs. `6.037` na fila OOT: a diferença de 1 unidade é a UC `109****40` (`0,5131` no Parquet, mas roteada para `MUDANCA_CLASSE_COMPORTAMENTAL` com `IS_CANDIDATO_VISTORIA = False`).
- **Slide 13 (Correlações e Pesos):** Zero correlações negativas; bloco global $\rho \in [0{,}78;\,0{,}96]$; LOF ($\rho=0{,}46$) e PCA ($\rho=0{,}41$) trazem diversidade. Pesos $\pm 20\%$ mantêm Jaccard $\ge 0{,}9724$. Escala $P_{01}$--$P_{99}$ tem deslocamento `0,000000`.

---

## Slides 14 a 16 — Base A, Base B e Ablação V0–V5
- **Slide 14 (Base A):** Na coorte real ($K=2.000$), o gate zera vazamento de quarentenas (`138` $\to$ `0`). O MoE sem vazamento (16 alimentadores) gera `282` trocas no Top-2.000.
- **Slide 15 (Base B):** Foco na complementaridade: CUSUM localiza quedas de $-50\%$ com erro mediano de `0,0` dia; $S_{\text{behavior}}$ pega rotações de $+4\ \mathrm{h}$ (`52%` vs `32%`); filtro espacial reclassifica `16/16` eventos coletivos.
- **Slide 16 (Tabela de Ablação):** O F1 controlado na Base B sobe de `68,25%` (V0) para `76,00%` (V5) com o maior salto vindo do CUSUM (V4), enquanto o tempo total OOT fica em `36,12 s`.

---

## Slide 17 — Validação Multi-Corte (`v1` vs. `v2`: 19/11 $\to$ 25/11)
- **Explicação da Tabela:**
  - `v2` reduz bônus físico de `46,73%` para `0,19%` (`124` UCs) preservando `92,4%` do Top-2.000.
  - Leitura particionada ativa $S_{\text{tamper}} \ge 0{,}70$ em `1.377` UCs (`534` em interseção + `843` exclusivas por alarmes físicos), resultando em `4.298` (19/11) e `4.300` (25/11) candidatas.
  - Retenção em +6 dias: **89,85%** (`v1` Top-2k), **88,00%** (`v2` Top-2k) e **91,51%** na carteira completa `v2` (`3.933/4.298`, Jaccard `0,8431`).

---

## Slides 18 a 20 — Casos Reais, Piloto e Conclusões
- **Slide 18 (Casos Reais):** `908***00` (GD não cadastrada; ressalva de que sem balanço a montante não se descarta inversão de TC), `291***96` (registrador pós-retirada + quarentena), `685***20` (cadência 10 min reconciliada).
- **Slide 19 (Piloto Cap. 12):** Cenário futuro com $K=2.000$/mês ($K_{\text{novo}}=800$), sorteio aleatorizado por bloco para medir *yield*, antecipação $\Delta t$ e EMV líquido com OS/TOI reais.
- **Slide 20 (Conclusões & Overfitting):** Se perguntarem de *overfitting*: modelo não supervisionado, sem rótulos, treino congelado até 31/10, Jaccard $\ge 0{,}972$ sob $\pm 20\%$ nos pesos e retenção $\ge 88\%$ em +6 dias reais.
