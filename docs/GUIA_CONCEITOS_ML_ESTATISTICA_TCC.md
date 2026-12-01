# Guia Rápido de Conceitos — Machine Learning e Estatística (Defesa TCC)

Guia direto ao ponto sobre os métodos de **Estatística** e **Machine Learning** usados no TCC, **por que cada um foi escolhido** e **como responder** se a banca perguntar.

---

## 1. Estatística Robusta e Escala

### Mediana, MAD e Fator `1,4826`
- **O que é:** a mediana é o valor central; o **MAD** (*Median Absolute Deviation*) é a mediana dos desvios absolutos em relação à mediana: $\mathrm{MAD}(E) = \operatorname{med}|E_d - \tilde{E}|$.
- **Por que no TCC:** média e desvio-padrão são distorcidos por um único pico de consumo ou erro de leitura. O fator $1{,}4826 \times \mathrm{MAD}$ torna o MAD comparável ao desvio-padrão sob distribuição normal, sem perder robustez.

### Normalização Quantílica Congelada ($P_{01}$--$P_{99}$) vs. `batch_minmax`
- **O que é:** cada detector gera escores em escalas diferentes. Em vez de usar $\min$ e $\max$ do lote atual (`batch_minmax`), fixamos os percentis $P_{01}$ e $P_{99}$ **do conjunto de treino** ($\le 31/10$) e aplicamos $\operatorname{clip}_{[0,1]}((s - P_{01})/(P_{99} - P_{01}))$.
- **Por que no TCC:** no `batch_minmax`, se um único outlier extremo entrar ou sair do lote, toda a escala muda (*batch drift* de até `0,2291` no nosso teste). Com $P_{01}$--$P_{99}$ congelados, o deslocamento foi **`0,000000`**.

---

## 2. Os 6 Detectores Não Supervisionados do Comitê ($S_{\text{elec}}$)

Todos operam **sem rótulos de fraude** e medem **raridade estatística** sob perspectivas complementares:

| Detector | Ideia central (em 1 frase) | Ponto forte no AMI | Ponto fraco isolado |
|---|---|---|---|
| **Isolation Forest (IF)** | Isola pontos por cortes aleatórios; anomalias exigem menos cortes (caminhos curtos). | Rápido e bom para outliers globais multivariados. | Perde força em microgrupos compactos (vários vizinhos anômalos juntos). |
| **LOF** | Compara a densidade local de uma UC à dos seus $k=35$ vizinhos mais próximos. | Acha desvios locais invisíveis ao IF (`180` trocas no Top-2k). | Sensível a empates ($k$-distância $= 0 \to 10^{10}$); exigiu compressão $\log(1+\cdot)$. |
| **ECOD** | Estima a probabilidade empírica nas caudas esquerda e direita de cada variável. | Sem hiperparâmetros de vizinhança; captura extremos marginais. | Assume independência entre variáveis (alta correlação com IF: $\rho=0{,}96$). |
| **COPOD** | Usa cópula empírica com correção de assimetria (*skewness*) para estimar raridade conjunta. | Trata bem distribuições assimétricas de consumo elétrico. | Também foca em caudas globais (bloco $\rho \in [0{,}78;\,0{,}96]$). |
| **HBOS** | Constrói histogramas por atributo e soma o log do inverso da densidade. | Muito rápido ($O(n)$) e interpretável por faixa. | Discretização em *bins* perde correlações entre variáveis. |
| **PCA Residual** | Projeta os dados padronizados no subespaço principal (85% da variância) e mede o erro L2 de reconstrução. | Detecta **quebra de correlação linear** entre grandezas (ex.: carga cai, tensão/corrente não acompanham; `166` trocas no Top-2k). | Não capta relações puramente não lineares. |

---

## 3. Séries Temporais e Comportamento Intradiário

### CPD / CUSUM (*Change Point Detection*)
- **O que é:** soma acumulada (*Cumulative Sum*) dos desvios da série diária em relação ao nível de referência. Quando a soma ultrapassa um limite, estima o instante $t^*$ da mudança de patamar.
- **Por que no TCC:** um detector transversal (como o IF) olha a UC comparada à cidade em uma janela fixa de 30 dias; se a UC caiu 50% mas ficou igual a um consumidor pequeno normal, o IF não vê. O **CUSUM olha a UC contra ela mesma no tempo**.
- **Ajustes do TCC:** ignora dias sem cobertura ($\ge 70\%$), exige margem de borda e piso duplo de magnitude ($\max(1{,}25\,\mathrm{MAD},\,0{,}25|\tilde{y}_{\mathrm{pre}}|)$) para não disparar em oscilações normais.

### $S_{\text{behavior}}$ (PCA + K-Means em Curvas de 24h)
- **O que é:** normaliza a curva horária de cada dia pela soma diária (separando **forma** de **magnitude**), reduz dimensão com **PCA** e agrupa com **K-Means** em arquétipos de dia (diurno, noturno, constante, bimodal).
- **Por que no TCC:** uma rotação de rotina de $+4\ \mathrm{h}$ mantém o mesmo kWh/dia ($\Delta\mathrm{kWh} = 0$), ficando invisível ao $S_{\text{elec}}$ diário (`32%` de disparo = referência), mas é capturada pela sequência de arquétipos (`52%` acima do P95).

---

## 4. Contexto de Rede: MoE e Filtro Coletivo

### MoE (*Mixture of Experts* Hierárquico)
- **O que é:** combina o modelo global com especialistas treinados localmente por alimentador usando pesos que dependem do tamanho da amostra no circuito ($n_f$): circuitos pequenos ($n_f < 150$) confiam mais no global/regional; circuitos grandes ($n_f \ge 1.000$) dão peso `0,70` ao local (efetivo `0,875` quando o nível regional é omitido).
- **Pergunta clássica de banca:** *"Isso é um MoE neural?"* — **Não.** É um **roteador hierárquico heurístico** (encolhimento empírico por $n_f$), não uma *gating network* treinada por gradiente.

### Filtro Espacial de Eventos Coletivos
- **Ideia:** se $\ge 60\%$ das UCs do mesmo transformador disparam juntas, é provável evento de rede, não fraude individual $\to$ atenua o escore ($0{,}35\times$).

---

## 5. Métricas de Avaliação (Sem Rótulos vs. Base B)

| Métrica | O que mede | Onde foi usada no TCC |
|---|---|---|
| **Spearman ($\rho$)** | Correlação de **postos/ranking** (monotônica, imune a escala não linear). | Concordância entre detectores e estabilidade temporal (`19/11` $\to$ `25/11`: $\rho=0{,}95$–$0{,}97$). |
| **Pearson ($r$)** | Correlação **linear** entre os valores numéricos dos escores. | Matriz de correlação P0 (`IF × ECOD = +0,9445`). |
| **Índice de Jaccard** | $\|A \cap B\| / \|A \cup B\|$ — mede sobreposição exata entre duas listas Top-$K$ ou carteiras. | Estabilidade a pesos (`0,972`–$0{,}994$), ablação (`0,829` sem LOF) e `v2` (`0,8431`). |
| **Taxa de Retenção** | $\|A \cap B\| / \|A\|$ — fração da lista **inicial** que permaneceu na lista seguinte. | Persistência `v2` (`3.933/4.298 = 91,51%`) e Top-2k (`89,85%` `v1`, `88,00%` `v2`). |
| **F1 Controlado** | Média harmônica entre precisão e *recall* sob orçamento fixo ($K=400$). | **Exclusivamente na Base B** (perturbações conhecidas: `68,25%` $\to$ `76,00%`), nunca no Data Lake real. |
