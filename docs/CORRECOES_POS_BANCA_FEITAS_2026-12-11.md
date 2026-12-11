# Correções pós-banca já aplicadas

Registro das alterações feitas diretamente nas fontes LaTeX locais em 11/12/2026. Use este arquivo como instrução de continuidade para o agente local. As correções abaixo não substituem a conferência integral do manuscrito nem a validação contra a implementação.

## Convenção de idioma e terminologia

- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/00-dados.tex`
  - Resumo em português ajustado para apresentar AMI em itálico, expandir a sigla e fornecer tradução na primeira ocorrência.
  - Termos recorrentes substituídos ou explicados em português, incluindo *Machine Learning*, *data lake*, *Top-K*, índice de Jaccard e escore F1.
  - Abstract em inglês ajustado para expandir AMI na primeira ocorrência e explicar F1; sem itálico generalizado no texto inglês.
  - Valores e resultados numéricos existentes foram preservados.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/00-siglas.tex`
  - Expansões de siglas estrangeiras formatadas em itálico e acompanhadas de tradução/explicação em português.
  - Expansões de IF, CPD e ECOD ajustadas.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap01.tex`
  - Primeira ocorrência de AMI expandida e traduzida.
  - *ranking*, *baseline*, *data lake*, *software* e outros termos revisados conforme a convenção definida.
  - TUI apresentada como interface de usuário em terminal.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap02.tex`
  - *dataset* substituído por “conjunto de dados”.
  - *pipeline* substituído por “sequência de processamento” no trecho revisado.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap03.tex`
  - Primeiras ocorrências revisadas para MAD, CPD, IF, LOF, PCA, K-Means e DTW, com expansão/tradução em português quando aplicável.
  - *outlier*, *feature*, *clustering*, *baseline* e *data lake* revistos nos trechos alterados.
  - Referência a CPD no título de subseção expandida.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap04.tex`
  - *baseline* explicado como referência comparativa.
  - *pipeline* traduzido no trecho revisado.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap06.tex`
  - Título e seção ajustados para “engenharia do processamento de dados” e “conjuntos de dados de aprendizado”.
  - *feature* substituído por “atributo” no trecho revisado.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap08.tex`
  - Título “Change Point Engine” substituído por “Motor de detecção de pontos de mudança”.
  - Primeira apresentação de *Mixture of Experts* revisada com sigla MoE e tradução.
  - *tamper* explicado como possível manipulação física, sem tratar o escore como confirmação de ocorrência.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap12.tex`
  - TUI expandida como *Terminal User Interface* e traduzida como interface de usuário em terminal.

## Variáveis e equações

- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap03.tex`
  - Após as expressões de mediana e MAD, definidos índice do dia, conjunto de dias válidos, energia diária, mediana e MAD.
  - Explicitado que MAD não é, por si só, desvio-padrão.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap05.tex`
  - Na reconstrução temporal, definidos índices de unidade, medidor e tempo; intervalo de vigência; função indicadora; séries de origem e reconstruída.
  - Explicitado que lacuna não equivale a consumo zero e que a fórmula não preenche lacunas.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap06.tex`
  - Na cobertura temporal, definidos intervalo de amostragem, quantidade esperada e observada de registros e cobertura adimensional.
  - Definidos índices e componentes do vetor de atributos.
  - Acrescentada limitação de fontes: dados meteorológicos e outros sistemas não foram integrados sem acesso autorizado; as fontes não explicam necessariamente toda alteração de consumo.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap08.tex`
  - Acrescentadas definições para proporção de dias atípicos e diferença entre janelas.
  - Definidos índices e operações da normalização por quantis, consenso de detectores, elegibilidade, escore de comunicação, escore de eventos físicos e combinação hierárquica.
  - Explicado que os escores não são probabilidades calibradas e que o controle de elegibilidade não apaga o escore calculado.
  - Definidos os componentes do vetor multivisão: escores dos especialistas, indicador de elegibilidade, arquétipo comportamental e regra elétrica crítica.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap14.tex`
  - Definidas variáveis das expressões de rendimento, ganho relativo, intervalo temporal e valor monetário esperado.
  - Registradas unidades e ressalvas de interpretação dos cenários.
- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap15.tex`
  - Reforçado que escore indica desvio, não causa.
  - Incluídas limitações e propostas futuras envolvendo clima, faturamento, interrupções e resultados de inspeção.

## Apêndice de experimentos sintéticos

- `docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/ap02.tex`
  - Acrescentada explicação de que $P_{01}$ e $P_{99}$ são percentis da amostra sintética, que a reescala não transforma os valores em probabilidades e que a semente identifica a inicialização pseudoaleatória.
  - Os valores e as figuras do ensaio existente não foram alterados.
  - Preservar na Figura 29 do PDF defendido: mediana IF = 0,500 e P95 = 0,564. Gráfico e texto concordam.
  - Os valores 0,995/0,998 vieram da revisão pré-banca de 24/11 e correspondem a outra execução; não substituem os resultados da Figura 29.

## Pendências para o agente local

1. Conferir todas as primeiras ocorrências de siglas e termos estrangeiros no manuscrito completo, incluindo títulos, legendas, tabelas, resumo, abstract e listas.
2. Comparar cada equação e definição de variável com a implementação efetivamente usada; este registro cobre somente trechos revisados.
3. Localizar a execução oficial e os dados-fonte dos gráficos apontados pela banca. Os painéis locais usam `controlled_benchmark_v1_seed42`; seus resultados não devem ser substituídos manualmente por valores de outra execução.
4. Corrigir/regenerar os painéis de IF, LOF e comparação global/local a partir da execução correta, incluindo escalas, orientação dos escores, tamanhos de coorte, percentis e sentido dos postos.
5. Conferir se figuras de séries temporais distinguem lacunas de medições nulas; não inserir zero nem interpolar sem verificar o processamento.
6. Verificar referências cruzadas, bibliografia, paginação, listas e consistência entre texto, tabelas e figuras.
7. Compilar o projeto LaTeX e corrigir erros/avisos relevantes.

## Instrução prioritária ao agente local

Esta instrução prevalece sobre qualquer pendência anterior que sugira regenerar os painéis do Isolation Forest, LOF ou comparação contextual sem distinguir execuções:

- Os valores 0,995/0,998 são da revisão pré-banca de 24/11 e pertencem a outra execução.
- Na Figura 29 do PDF defendido (página 101 do arquivo), o gráfico e o texto concordam: mediana do Isolation Forest = 0,500 e P95 = 0,564. Preservar esses resultados.
- Só considerar mudança nesses valores se a execução alternativa puder ser reproduzida e Leandro confirmar que essa é a alteração solicitada. Não reexecutar análises já fechadas apenas para reconciliar versões.
- Para trechos sem leitura, destacar as lacunas visualmente, sem interpolação, preenchimento com zero ou alteração dos resultados do apêndice. Lacuna não representa consumo nulo.

## Redesign da Figura 24 e gráficos temporais semelhantes

A Figura 24 é o exemplo indicado pelo autor: série diária da UC 908***00, de 02/08 a 19/11/2026, com energia ativa direta/reversa e cobertura. Localizar a figura no capítulo de estudos de caso (`docs/TCC_AMI_FINAL_BANCA_eekBR_FONTES/cap13.tex`) e redesenhá-la junto aos demais gráficos temporais visualmente descontínuos ou fragmentados.

- Melhorar a leitura visual da série e dos intervalos sem observação; a legenda textual, sozinha, não substitui a correção gráfica.
- Preservar os dados observados e os resultados já aprovados. Não interpolar, não preencher lacunas com zero e não reexecutar análises fechadas.
- Tornar as lacunas fáceis de identificar no eixo temporal e coerentes com o painel de cobertura. Valores ausentes não devem parecer consumo nulo.
- Escolher representação que evite traços fragmentados e confusos sem sugerir medições inexistentes. Não conectar através de lacunas como se fossem observações contínuas.
- Aplicar o mesmo critério às outras figuras temporais equivalentes, incluindo séries de energia e cobertura.

## Limitação de validação desta revisão

A compilação pelo editor integrado falhou com erro genérico ao abrir o projeto. Portanto, nenhuma compilação bem-sucedida foi confirmada. As figuras temporais mencionadas acima ainda precisam do redesign no projeto local.
