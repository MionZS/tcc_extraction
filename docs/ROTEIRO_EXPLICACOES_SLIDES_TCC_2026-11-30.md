# Roteiro de Explicações para os Slides e Tabelas (Defesa TCC)

Este documento acompanha `docs/APRESENTACAO_BANCA_TCC_2026-11-30.md`. Como os slides exibem apenas tabelas e pontos visuais enxutos, use este roteiro para **explicar cada tabela, número e decisão técnica** oralmente à banca.

---

## Slides 1 e 2 — Abertura e Problema
- **Fala-chave:** *"O problema em AMI de baixa frequência não é só achar um número raro — é distinguir se uma queda de consumo veio de perda não técnica, de rotina do cliente, de troca de medidor ou de falha de comunicação."*
- Deixe claro desde o início: **não há rótulos de OS/TOI neste estudo**; o foco é detecção, localização temporal/topológica e priorização auditável sob capacidade limitada.

---

## Slides 3, 4 e 5 — Histórico e Dificuldades ("Como era antes e por que mudamos")
- **Por que dedicar 3 slides a isso?** Mostra maturidade de engenharia: a arquitetura `v2` não nasceu no papel, ela foi forçada por falhas reais descobertas ao auditar os dados da distribuidora.
- **Pontos para destacar oralmente:**
  1. **`1 UC = 1 NIO` falhava:** 1.288 UCs tiveram mais de um medidor; sem vigência temporal e normalização de zeros à esquerda, a troca criava degrau falso.
  2. **Cadência 5 vs. 10 min:** na UC `685***20`, dividir 6 leituras/hora por 12 slots de 5 min dava 50% constante. Inferir `1440 / Δt` corrigiu para 99,49% na janela de 30 dias.
  3. **Madrugada e fases inexistentes:** medir desequilíbrio de corrente com carga $< 1{,}0\ \mathrm{A}$ ou fase desligada gerava ruído. Solução: exigir $\ge 2$ fases ativas ($\max I > 0{,}1\ \mathrm{A}$), $\bar{I} \ge 1{,}0\ \mathrm{A}$ e resumir por $P_{90}$.
  4. **Silêncios de 15 dias:** na `v1`, a média de cobertura era calculada só nos dias presentes (~99%), deixando vazar 31% dos blocos de 15 dias sem sinal. Na `v2`, exigir $\ge 18$ dias confiáveis zerou esse vazamento.
  5. **`batch_minmax` vs. $P_{01}$--$P_{99}$ congelado:** retirar 1% de outliers deslocava o escore em até `0,2291` no `batch_minmax`, contra `0,000000` na escala congelada.
  6. **Bônus $+0{,}15$ e alarmes:** na `v1`, `IMBALANCE_MAX` pegava corrente (`46,73%` da coorte!) e o código buscava `alarm_events.parquet` único em vez das partições. A `v2` corrigiu ambos.

---

## Slide 6 — Arquitetura Multivisão (`v2`)
- **Mensagem central:** *"Cada especialista responde a uma pergunta diferente em seu próprio subespaço."*
- Reforce o **firewall de subespaço**: variáveis de rádio, cobertura e latência ficam em $S_{\text{comm}}$ e nunca entram em $S_{\text{elec}}$.

---

## Slide 7 — Tabela de Reconciliação de Populações
- **Explicação dos denominadores (para evitar qualquer dúvida da banca):**
  - `69.895` é o cadastro histórico total; `66.099` é o consolidado exploratório inicial (20/11); `65.686` e `65.640` são as coortes OOT reais em 19/11 e 25/11.
  - O treino usou apenas `189.341` amostras limpas até `31/10/2026` — **zero vazamento** de novembro.
  - A **Base B** tem `N = 800` casos derivados de 100 séries reais estratificadas (400 perturbações elétricas positivas, 200 lacunas de comunicação, 100 rotações de rotina de 4h e 100 controles limpos), avaliados sob orçamento fixo $K = 400$.

---

## Slide 8 — Tabela de Gating Congelado (P0) e Correlações
- **Explicação da Tabela:**
  - Com modelo e limiar estritamente congelados ($\tau = 0{,}5131$), o número total de UCs acima do limiar é **rigorosamente constante (`6.916`)**. O filtro de cobertura apenas particiona quem fica retido (`6.038` a 70%) e quem vai para quarentena (`878`).
  - **Por que `6.038` aqui e `6.037` na fila OOT?** Uma única UC (`109****40`) teve escore serializado `0,5131` ($\ge 0{,}513072$), mas na árvore operacional recebeu `MUDANCA_CLASSE_COMPORTAMENTAL` com `IS_CANDIDATO_VISTORIA = False`.
- **Explicação do gráfico de correlação (`fig_p0_02`):**
  - Todas as correlações são **positivas** (zero inversões). IF, ECOD, COPOD e HBOS formam um bloco coeso ($\rho \in [0{,}78;\,0{,}96]$), enquanto LOF ($\rho = 0{,}46$) e PCA ($\rho = 0{,}41$) trazem diversidade real (densidade local e quebra de correlação linear).

---

## Slide 9 — Tabela de Ablação (Base A e Base B)
- **Explicação da Tabela:**
  - **Base A ($K = 2.000$ na coorte real):** sem gate, V0 e V1 vazam `138` e `257` UCs em quarentena para o Top-2.000; o gate zera esse vazamento (`0`). A integração multivisão (V5) sobe de `134` para `198` UCs com queda sustentada no CUSUM.
  - **Base B ($K = 400$ nas perturbações):** o F1 controlado sobe de `68,25%` (V0) para `76,00%` (V5), com o maior salto vindo do CUSUM (V4). O módulo 24h captura rotações de $+4\ \mathrm{h}$ invisíveis ao total diário, e o filtro espacial isola `16/16` eventos coletivos de rede.

---

## Slide 10 — Tabela `v1` vs. `v2` (19/11 $\to$ 25/11)
- **Explicação da Tabela:**
  - Ao corrigir o bônus físico na `v2`, as ativações caem de `46,73%` para `0,19%` (`124` UCs), mas **92,4% do Top-2.000** de 19/11 é preservado.
  - A leitura particionada ativa $S_{\text{tamper}} \ge 0{,}70$ em `1.377` UCs (19/11) — `534` em interseção com anomalia elétrica e `843` exclusivamente por alarmes físicos — levando a fila final a `4.298` (19/11) e `4.300` (25/11).
  - Entre 19/11 e 25/11, a retenção foi de **89,85%** (`v1` Top-2k), **88,00%** (`v2` Top-2k) e **91,51%** na carteira completa `v2` (`3.933/4.298`, Jaccard `0,8431`).

---

## Slide 11 — Estudos de Caso Reais
- **UC `908***00`:** queda persistente de FA ($-68{,}3\%$) + injeção reversa (RA) mantida até 25/11. *Ressalva física:* sem balanço a montante, a telemetria não distingue sozinha GD solar de inversão de TC/polaridade; por isso vai para inspeção como hipótese.
- **UC `291***96`:** registrador `RA_TOTAL` avançou após data de retirada cadastrada e silenciou em 06/11 $\to$ quarentena de comunicação + auditoria cadastral.
- **UC `685***20`:** resolveu o aparente erro de 50% de cobertura (cadência nativa de 10 min = 99,49%) e manteve consumo elevado até 25/11.

---

## Slide 12 — Respostas Rápidas para Perguntas Prováveis da Banca
- **"Houve *overfitting*?"** Não supervisionado, sem rótulos de fraude, treino estritamente congelado até 31/10, Jaccard $\ge 0{,}972$ sob $\pm 20\%$ nos pesos e retenção $\ge 88\%$ em +6 dias reais. O único limite é que a janela cobre 117 dias (ago–nov) e os pesos/limiares exigem calibração em piloto.
- **"Qual o próximo passo?"** Piloto prospectivo aleatorizado (Cap. 12, $K=2.000$, reserva $K_{\text{novo}}=800$) para medir *yield*, antecipação $\Delta t$ e EMV líquido com OS/TOI reais.
