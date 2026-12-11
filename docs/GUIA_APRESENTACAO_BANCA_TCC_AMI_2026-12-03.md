# Guia de apresentação — TCC AMI

**Objetivo:** fala de 18–20 min, acompanhando 14 slides.  
**Uso:** apoio do apresentador. Os pontos marcados como “bastidor” servem para explicar decisões e responder à banca; não precisam aparecer na tela.

## Mensagem central

O trabalho desenvolveu e avaliou uma aplicação que transforma telemetria AMI em evidências rastreáveis por UC e período. A contribuição principal foi separar falta de comunicação, mudança temporal, comportamento intradiário, desvio elétrico, alarmes e contexto da rede. A avaliação é retrospectiva e controlada. Sem retorno de OS/TOI, o sistema não comprova fraude nem ganho real de inspeção.

## Roteiro por slide

### 1. Capa — 20 s

**Fala:** “Este trabalho analisa padrões em dados de medição inteligente para localizar e caracterizar anomalias em redes de distribuição. Vou mostrar o problema operacional, a aplicação construída e o que os experimentos permitem concluir.”

**Transição:** “Começo pelo objetivo e pelo limite da avaliação.”

### 2. Objetivo e escopo — 1 min

**Fala:** “O objetivo é detectar, localizar e caracterizar padrões anômalos por unidade consumidora e período, com interesse em padrões compatíveis com perdas não técnicas. A aplicação organiza evidências para apoiar análise humana e priorização. Avaliei dados AMI reais retrospectivamente e perturbações controladas. Não tive rótulos de inspeção de campo.”

**Bastidor:** “Localizar” significa associar desvio a uma UC, a um intervalo temporal e, quando disponível, a um alimentador. “Compatível com PNT” não equivale a confirmação de fraude. A confirmação depende de inspeção e de evidência independente.

### 3. Como a busca acontece no recorte observado — 1 min 20 s

**Fala:** “A informação nasce em sistemas diferentes. O cadastro identifica a UC, a telemetria vem associada ao medidor físico, alarmes têm fluxo próprio e a topologia relaciona pontos a transformadores e alimentadores. Na análise, é preciso reconstruir essas relações, verificar continuidade e qualidade, e então interpretar os desvios. Uma queda registrada pode vir de carga, comunicação, troca de medidor, geração local ou evento de rede.”

**Bastidor importante:** Evite afirmar que este diagrama descreve todo procedimento institucional vigente da Copel. O manuscrito documenta as fontes e o fluxo analítico encontrado no projeto; não descreve uma norma corporativa completa de inspeção. Use “no recorte observado” ou “na rotina analítica estudada”.

### 4. O que a aplicação resolve — 1 min 20 s

**Fala:** “A aplicação reduz ambiguidades antes de ordenar casos. Reconstrói a relação temporal UC–NIO; calcula cobertura conforme a cadência real; separa telemetria insuficiente; filtra métricas sem significado físico; e usa especialistas diferentes para perguntas diferentes. O resultado é uma carteira com evidências e categoria para revisão, não um diagnóstico automático de irregularidade.”

**Bastidor:** A UC é a unidade comercial; o NIO identifica o medidor. A ligação muda com substituições e precisa respeitar a vigência. Medidores em 10 minutos têm 144 registros/dia; em 5 minutos, 288. Uma grade universal de 5 minutos pode subestimar cobertura de equipamento saudável.

### 5. Implementação: do dado à evidência — 1 min 20 s

**Fala:** “A implementação começa pela extração incremental e pela normalização das fontes. Depois reconstrói UC–NIO por vigência, agrega leituras em atributos diários e janelas históricas, verifica qualidade e aplica especialistas. O processamento colunar em Polars e as partições Parquet dão suporte ao volume. TUI organiza extração, auditoria e treino; o protótipo Web permite navegar pela carteira e pelo raio-X de uma UC.”

**Bastidor:** TUI é ferramenta de engenharia e governança; Cockpit é protótipo de exploração. Despacho de OS e retorno de inspeção não foram implementados. O manuscrito reporta fluxo reprodutível, partições recuperáveis, conexão Oracle limitada por `QueuePool(5)` e manifesto SHA-256.

### 6. Metodologia: especialistas separados — 1 min 30 s

**Fala:** “O método evita que todas as variáveis disputem o mesmo escore. Primeiro, um gate verifica qualidade da telemetria: cobertura mínima de 70% e pelo menos 18 dias confiáveis na variante saneada. Depois, especialistas analisam anomalia elétrica, mudança temporal, perfil intradiário, alarmes e contexto de rede. Variáveis de comunicação ficam fora do espaço elétrico.”

**Bastidor:** O comitê elétrico reúne IF, LOF, ECOD, COPOD, HBOS e PCA residual. CPD/CUSUM busca mudança persistente na própria série. O especialista comportamental usa o perfil de 24 h e PCA/K-Means. Regras elétricas e contexto complementam os modelos. O MoE por alimentador só é avaliado onde existe suporte amostral.

### 7. Base real e população elegível — 1 min

**Fala:** “Na campanha OOT de 19 de novembro, a Base A contém 65.686 UCs. Destas, 62.857 passam pela elegibilidade da versão de referência; 2.829 ficam em quarentena por qualidade. A fila final depende de regras de roteamento além do escore, então população elegível, candidatos brutos e fila de investigação são contagens diferentes.”

**Bastidor:** O treino foi congelado antes do período de inferência: 189.341 amostras com cortes em agosto, setembro e outubro. “OOT” significa avaliação fora do período de ajuste. O recorte exploratório de 66.099 UCs e o cadastro histórico de 69.895 UCs têm universos e regras de seleção distintos; não misture seus denominadores.

### 8. Resultado real: o gate protege a fila — 1 min 15 s

**Fala:** “Sob capacidade fixa de 2.000 posições, 138 unidades em quarentena apareciam no Top-2.000 do baseline. A partir da configuração multivisão, o número cai a zero. O gate associa a pontuação elétrica à confiabilidade dos dados, impedindo que um silêncio de comunicação seja tratado como desvio elétrico.”

**Bastidor:** O resultado é contenção de vazamento de quarentena no ranking, não prova de redução de falsos positivos confirmada em campo. Na Base A, o corte de 70% congelado reteve 6.038 escores, enquanto a fila OOT registra 6.037 candidatos. A diferença de uma UC, `109****40`, cai em roteamento comportamental e não é marcada para vistoria. Se perguntarem, explique que retenção pelo escore e inclusão na fila são etapas distintas.

### 9. Exemplo real: mudança de patamar — 1 min 20 s

**Fala:** “Aqui comparo duas séries com cobertura diária adequada. Na UC mascarada `554****44`, a média de energia ativa cai de 77,8 para 12,4 kWh/dia entre os períodos comparados. Na `113****53`, permanece em 53,7 e 54,3 kWh/dia. O CUSUM procura uma mudança persistente na série da própria UC e localiza quando ela começou. A queda pede investigação; sozinha, não revela a causa.”

**Bastidor:** Não diga que o caso é fraude. Conferir continuidade UC–NIO, histórico, geração, mudanças de carga e contexto operacional. As médias são resumos dos dez primeiros e dez últimos dias mostrados no artigo; não são estimativa causal nem comparação entre consumidores equivalentes.

### 10. Teste controlado: localizar mudança temporal — 1 min 15 s

**Fala:** “Para medir se o método localiza uma quebra conhecida, foram aplicadas perturbações em cópias isoladas de séries AMI reais. Para quedas de 50%, o CPD localizou 82% em uma janela de mais ou menos três dias; o erro mediano foi zero dia. O valor zero indica mediana do erro, não erro nulo em todos os casos.”

**Bastidor:** Base B: 100 séries reais, 800 amostras após 23 cenários, orçamento K=400. É uma avaliação controlada com rótulo conhecido porque a perturbação foi injetada; não substitui rótulos de OS/TOI. As curvas originais permanecem isoladas do Data Lake.

### 11. Dois sinais complementares — 1 min 20 s

**Fala:** “A soma diária não conta toda a história. Uma rotação de quatro horas no perfil intradiário, mantendo a energia diária, foi detectada em 52% dos casos pelo especialista comportamental, contra 32% pelo escore diário. Já eventos simultâneos em 80% do transformador foram reclassificados como distúrbio de rede nos 16 de 16 casos avaliados.”

**Bastidor:** A rotação é perturbada em cópias de séries reais. O perfil comportamental compara distribuição horária, com PCA/K-Means. O filtro coletivo usa simultaneidade entre vizinhos de um transformador. A unidade de análise muda: padrão individual versus evento comum. “16/16” refere-se aos eventos controlados incluídos no teste.

### 12. Resultado agregado: ablação V0–V5 — 1 min 30 s

**Fala:** “A ablação mede o efeito acumulado das visões sob o mesmo protocolo. Na Base B, o F1 sobe de 68,25% no baseline V0 para 76,00% em V5. Na Base A, o Top-2.000 passa de 134 para 198 UCs com queda de pelo menos 30% identificada pelo CPD. A carteira mudou porque especialistas novos acrescentaram evidências temporais e de qualidade.”

**Bastidor:** F1 é calculado no conjunto controlado, orçamento K=400, e não é “acurácia de fraude” na população real. O número de quedas no ranking real é uma característica da carteira selecionada, não verdade-terreno. O tempo OOT de V5 foi 36,12 s para 65.686 UCs no ambiente documentado; só cite se perguntarem por custo computacional.

### 13. Dificuldades reais e correções da v2 — 1 min 30 s

**Fala:** “A construção exigiu corrigir problemas que alteravam o significado dos resultados: identidade UC–NIO, cadência heterogênea, correntes de standby, silêncios longos, escala dependente do lote e leitura de alarmes particionados. Na v2, o bônus físico caiu de 46,73% para 0,19% da coorte; a regra de 18 dias confiáveis bloqueou o silêncio de 15 dias no ensaio controlado; e a leitura das partições ativou o especialista de alarmes.”

**Bastidor:** 46,73% corresponde a 30.694 UCs no corte v1 analisado; 0,19% corresponde a 124 UCs na v2 de 19/11. O Top-2.000 preservou 92,4% após restringir o bônus. No teste de lacunas, o vazamento elétrico caiu de 31% para zero. Não atribua esses ganhos a dados de inspeção.

### 14. Limites, próximos passos e conclusão — 1 min 30 s

**Fala:** “O estudo mostra viabilidade técnica para gerar e explicar uma fila auditável em dados AMI, e mede estabilidade e complementaridade com dados reais e ensaios controlados. Ainda faltam desfechos de campo. O passo seguinte é um piloto prospectivo aleatorizado, comparando carteira convencional e carteira do modelo, sob capacidade definida, e vinculando cada indicação ao retorno de OS/TOI. Só então será possível medir taxa de confirmação, antecedência e valor econômico.”

**Bastidor:** A proposta de reservar até 40% de K=2.000, isto é, 800 inspeções mensais, é cenário de planejamento do artigo, não decisão operacional aprovada. Retenção entre cortes (por exemplo, 3.933/4.298 = 91,51% na carteira v2) mede estabilidade temporal, não precisão diagnóstica.

**Fecho:** “A principal contribuição foi transformar sinais heterogêneos em evidências separadas e rastreáveis. O resultado atual é uma ferramenta de triagem para avaliação humana; sua efetividade operacional depende do piloto com retorno de campo.”

## Perguntas prováveis

**“O modelo detecta fraude?”**  
Não confirma fraude. Detecta padrões anômalos ou compatíveis com hipóteses de interesse e organiza evidências. A confirmação exige inspeção e outros registros.

**“Por que não usar um único modelo?”**  
Porque falha de comunicação, queda longitudinal, perfil horário e anomalia multivariada têm estruturas distintas. Separar especialistas permite avaliar cada sinal e evita misturar cobertura com grandezas elétricas.

**“Como validou sem OS/TOI?”**  
Usei inferência fora do tempo em dados reais para estabilidade e composição de carteiras; perturbações controladas em séries reais para sensibilidade a eventos conhecidos; e auditorias de sensibilidade/ablação. Isso valida comportamento computacional, não rendimento de campo.

**“O F1 de 76% significa 76% de fraudes encontradas?”**  
Não. É F1 para classes conhecidas no ensaio controlado Base B, sob K=400. Não estima a taxa de confirmação em campo.

**“Qual é a contribuição de engenharia?”**  
Reconstrução UC–NIO por vigência, cadência nativa, saneamento físico, processamento colunar, partições auditáveis e isolamento de domínios de atributos. Essas decisões afetam diretamente o que o modelo consegue interpretar.

**“O processo atual da Copel está descrito?”**  
O trabalho descreve fontes e percurso analítico usados no recorte do projeto. Não reivindica mapear todo o procedimento institucional vigente nem substituir regras e decisões internas.

**“Por que a v2 mudou os candidatos?”**  
Auditorias mostraram um gatilho físico amplo demais, alarmes particionados não carregados e silêncios longos ainda elegíveis. A v2 restringiu o bônus, ativou leitura das partições e elevou o critério de dias confiáveis. Isso muda cobertura e roteamento; compare versões com a regra e o corte identificados.

## Números de referência

| Número | Significado correto |
|---|---|
| 65.686 | UCs Base A no corte OOT de 19/11 |
| 62.857 | elegíveis na referência v1 do mesmo corte |
| 2.829 | em quarentena na v1 do mesmo corte |
| 6.037 | candidatas reportadas pela fila OOT v1, não contagem universal de anomalias |
| 138 → 0 | UCs em quarentena no Top-2.000, baseline V0 versus multivisão V2–V5 |
| 68,25% → 76,00% | F1 controlado Base B, V0 versus V5, K=400 |
| 82%, mediana 0 dia | detecção de quedas controladas de 50% em ±3 dias |
| 52% versus 32% | rotação horária controlada, perfil intradiário versus escore diário |
| 16/16 | eventos coletivos controlados reclassificados |
| 46,73% → 0,19% | incidência do bônus físico em v1 versus v2, nos cortes especificados |

**Regra de apresentação:** sempre diga base, corte, denominador e se o resultado é real retrospectivo, controlado ou projetado. Não exponha identificadores sem mascaramento.


## Melhorias planejadas — para encerrar

- **Sensibilidade:** revisar picos ambíguos com operadores; ajustar limiares.
- **Métodos:** ampliar pesquisa; comparar outras técnicas.
- **Quarentena:** priorizar falhas de comunicação; aproveitar áreas bem comunicadas.
- **Comunicação por dado:** analisar cada tipo recebido; buscar parametrização e sinais de tampering. Implementado em programas posteriores da Copel; fora do escopo do TCC.
- **UCs descartadas:** reavaliar com regras e técnicas sem ML.
- **Evolução do projeto:** ideias amadureceram junto a outras aplicações; restrições corporativas limitaram integração e validação.
- **Validação futura:** piloto com retorno de OS/TOI; medir confirmações e valor operacional.

**Fecho curto:** “O próximo passo é calibrar a triagem com especialistas, explorar sinais complementares e validar a fila com retorno de campo.”
