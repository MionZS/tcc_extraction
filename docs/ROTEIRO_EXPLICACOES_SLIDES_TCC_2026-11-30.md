# Roteiro de Explicações para os 21 Slides e Tabelas (Defesa TCC)

Este arquivo acompanha `docs/APRESENTACAO_BANCA_TCC_2026-11-30.md` (1 para 1). Como os slides mostram apenas tópicos, tabelas e gráficos limpos, use este roteiro para **explicar cada número, denominador e decisão técnica** à banca.

---

## Slides 1 a 3 — Abertura, Contexto e Problema
- **Slide 1–2:** Apresente o tema e já delimite o escopo: **avaliação retrospectiva e controlada sobre dados reais, sem OS/TOI de campo**.
- **Slide 3:** *"Uma queda de consumo em AMI não significa fraude. O desafio é localizar o desvio no tempo, separar falta de telemetria e eventos de rede de desvios individuais, e entregar uma fila auditável para capacidade limitada."*

---

## Slides 4 a 7 - Resposta antecipada e dificuldades
- **Slide 4:** declarar o objetivo mensuravel: localizar UC e periodo, separar problemas de comunicacao e priorizar investigacao. Entrega: fila auditavel. Evidencia: 138 para 0 quarentenas no Top-2.000 na Base A; F1 de 68,25% para 76,00% na Base B controlada. Sem OS/TOI, nao afirmar ganho de vistorias ou fraude comprovada.
- **Slide 5:** ponto de partida: uma serie por UC e sinais misturados. Reconstrucao UC--NIO com vigencia; medidores de 10 min nao podem ser medidos em grade fixa de 5 min.
- **Slide 6:** filtros fisicos por fase e carga; silencio de 15 dias nao equivale a consumo zero.
- **Slide 7:** normalizacao congelada, bonus fisico restrito e alarmes particionados corrigem deriva e falsos positivos.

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

## Slides 18 a 21 - Casos, piloto e conclusões
- **Slide 18:** queda da `554****44` contra estabilidade da `113****53`: médias inicial/final 77,8/12,4 e 53,7/54,3 kWh/dia. Ambas têm cobertura adequada. A causa permanece em aberto.
- **Slide 19:** `447****53` tem RA > 1 kWh nos 30 dias e FA quase nula; conferir vínculo UC–NIO e geração. Comparação opcional: `668****39`, com FA e RA concomitantes.
- **Slide 20:** piloto prospectivo; até 800 das 2.000 inspeções mensais. Yield depende de OS/TOI reais.
- **Slide 21:** reconstrução de séries, comunicação, persistência e limite sem inspeção de campo.

## Reserva
- `908***00`, `291***96`, `685***20`: casos já documentados no artigo.
- Não associar escores ou desfechos aos novos SVGs sem cruzamento com a execução congelada.
