# Inteligência Geoespacial de Dupla Camada para Detecção de Pistas de Pouso Clandestinas na Amazônia Legal

**Visão computacional com YOLOv8-OBB e motor de regras geopolíticas com revisão humana**

**Caio Grilo da Cunha**

---

## Resumo

Pistas de pouso clandestinas sustentam a logística do garimpo ilegal em Terras Indígenas da Amazônia. Detectá-las em imagens de satélite não basta: pistas oficiais de saúde indígena, bases militares e aeródromos de países vizinhos têm a mesma aparência. Este trabalho propõe uma arquitetura em duas camadas: um detector de objetos orientados que responde "há uma pista aqui?" e um motor de regras que responde "essa pista é lícita?".

- **Dados:** 17 alvos georreferenciados nas Terras Indígenas Yanomami (RR) e Kayapó (PA): 8 pistas clandestinas, 6 pistas oficiais e 3 falsos positivos morfológicos (*hard negatives*). As imagens são mosaicos de 1024 × 1024 px (~4,8 m/pixel).
- **Camada 1:** o **YOLOv8s-OBB** foi ajustado com 208 imagens de treino, geradas por aumento de dados a partir de 13 alvos. A divisão treino/validação foi feita **por alvo**, para evitar vazamento.
- **Camada 2:** um motor de regras cruza cada detecção com o cadastro do alvo e emite interdição, supressão de alerta, veto de defesa, veto diplomático ou **encaminhamento para análise humana**.
- **Resultado:** na validação (4 alvos nunca vistos no treino), o modelo detectou as **2 pistas** e rejeitou **1 dos 2** *hard negatives*. O falso positivo (N01, um pátio de garimpo) foi encaminhado para revisão humana, e não para uma ação automática.
- **Análise crítica:** com 4 alvos de validação, as métricas (mAP50 de **0,995**) não medem generalização. Além disso, a Camada 2 identifica os alvos pelo prefixo do ID, que codifica o rótulo verdadeiro. As duas limitações são discutidas na [Análise crítica](#análise-crítica).

**Palavras-chave:** sensoriamento remoto; detecção de objetos orientados; YOLOv8-OBB; GEOINT; garimpo ilegal; Amazônia Legal; *human-in-the-loop*.

## Motivação

A Amazônia Legal sofre pressão crescente de infraestrutura ilícita ligada ao garimpo, sobretudo em Terras Indígenas. Pistas de pouso clandestinas são o elo logístico dessa atividade: por elas chegam maquinário, combustível e mercúrio, e sai o minério. O monitoramento orbital da região tem tradição no INPE, com o PRODES (INPE, 2020) e os cubos de dados do Brazil Data Cube (Ferreira et al., 2020), mas a detecção de pistas ainda depende, em grande parte, de análise visual.

Pistas são bons alvos para detecção automática: retângulos alongados de solo exposto, com 700 a 1.200 m, em meio à floresta. O problema é que **a imagem não diz quem opera a pista**. Uma pista clandestina, uma pista da SESAI/FUNAI, a pista de um pelotão de fronteira do Exército e um aeródromo na Guiana têm a mesma assinatura visual. Um sistema que dispare alertas só com base na imagem geraria desperdício de recursos de fiscalização e, no limite, incidentes com forças amigas ou com um país vizinho.

Este trabalho combina:

- **Detecção de objetos orientados** (*Oriented Bounding Boxes*), adequada a imagens aéreas, em que os objetos aparecem em qualquer rotação (Xia et al., 2018), com o YOLOv8 (Jocher et al., 2023).
- **Regras determinísticas de contexto**, que separam o que o modelo *vê* do que o sistema *decide*.
- **Revisão humana** (*human-in-the-loop*) para os casos em que as duas camadas divergem (Zanzotto, 2019).

## Dados

Os alvos foram levantados manualmente a partir de fontes abertas e registrados em [`1_dataset/alvos.csv`](1_dataset/alvos.csv), com coordenadas em graus decimais, território, comprimento estimado e descrição.

| Item | Valor |
|------|-------|
| Alvos | **17** (TI Yanomami, RR: 15 · TI Kayapó, PA: 1 · Guiana: 1) |
| Fonte das imagens | Google Satélite, zoom 15, camada sem rótulos (`lyrs=s`) |
| Recorte por alvo | mosaico de 4 × 4 tiles de 256 px → **1024 × 1024 px** (~4,9 × 4,9 km) |
| Resolução aproximada | ~4,8 m/pixel |
| Classe | uma única: `pista_de_pouso` |

**Tabela 1.** Composição dos alvos.

| Prefixo | Categoria | Alvos | Anotação |
|---------|-----------|-------|----------|
| `P` | Pista clandestina de garimpo | P01–P08 | OBB da pista |
| `O` | Pista oficial (SESAI/FUNAI, Exército, Guiana) | O01, O03–O06 | OBB da pista |
| `O` | Pista oficial anotada como negativa | O02 | vazia (veja [Análise crítica](#análise-crítica)) |
| `N` | *Hard negative*: pátio de garimpo, frente de lavra, estradas de mineração | N01–N03 | vazia |

Os alvos incluem casos difíceis de propósito: pista em vegetação secundária (P02), pista em solo vermelho fora da TI Yanomami (P08), pista isolada em istmo fluvial (P07) e estruturas de garimpo sem pista (N01–N03).

**Correção nas coordenadas.** O CSV original trazia o separador decimal corrompido em separador de milhar (`2.354.653` em vez de `2.354653`). A função `parse_decimal_coord()` reconstrói o valor correto antes da conversão para tiles.

## Metodologia

Implementado em Python 3.12 com PyTorch 2.5.1 (CUDA 12.1), Ultralytics 8.4 e OpenCV, executado localmente em uma GPU NVIDIA RTX 3050 (6 GB).

```
 ETAPA 1  Ingestão         CSV de alvos ─► lat/lon → tile (Web Mercator, z=15) ─► mosaico 4×4 (1024 px)
                                                     │
                                                     ▼
 ETAPA 2  Anotação         ferramenta OpenCV: 4 vértices por pista (OBB) · rótulo vazio p/ hard negatives
                                                     │
                                                     ▼
 ETAPA 3  Divisão          split por alvo: 13 treino / 4 validação (validação sem aumento de dados)
                                                     │
                                                     ▼
 ETAPA 4  Aumento          15 variações por alvo de treino (rotações, espelhamentos, brilho/contraste)
                                                     │
                                                     ▼
 ETAPA 5  Camada 1         YOLOv8s-OBB (fine-tuning) ─► detecção binária: pista / sem pista (conf ≥ 0,40)
                                                     │
                                                     ▼
 ETAPA 6  Camada 2         detecção × cadastro do alvo ─► interdição | supressão | veto | análise humana
```

### Ingestão e anotação

1. **Mosaico:** cada coordenada é convertida em tile Web Mercator (zoom 15), e os 16 tiles ao redor são costurados em uma imagem de 1024 px. O zoom e a grade foram escolhidos após duas iterações descartadas (Esri, zoom 16 com grade 3 × 3), que cortavam as extremidades das pistas.
2. **Anotação:** uma ferramenta própria em OpenCV registra os 4 vértices de cada pista. Os *hard negatives* recebem rótulo vazio, o que ensina ao modelo o que **não** é pista.

### Divisão e aumento de dados

- **Divisão por alvo** (*group split*, `seed=42`): nenhuma variação de um alvo de validação aparece no treino. A validação contém ao menos um alvo `N` e um `O`.

| Conjunto | Alvos | Imagens |
|----------|-------|---------|
| Treino | N02, O02–O06, P01–P04, P06–P08 | 13 × (1 original + 15 variações) = **208** |
| Validação | **N01, N03, O01, P05** | 4 originais, sem aumento |

- **Aumento:** rotações de 90°, 180° e 270°, espelhamentos horizontal e vertical, ajustes de brilho e contraste, e combinações. Os vértices do OBB são transformados junto com a imagem (por exemplo, rotação de 90°: `(x, y) → (1 − y, x)`).

### Camada 1: detecção

| Parâmetro | Valor |
|-----------|-------|
| Modelo | `yolov8s-obb.pt` (pré-treinado no DOTA) |
| Épocas | até 50, com *early stopping* (`patience=15`) |
| Entrada | 640 × 640 px |
| Batch | 16 (com *fallback* automático para 8 em caso de falta de memória, não acionado) |
| Limiar de detecção | `conf ≥ 0,40` |

### Camada 2: motor de regras

A Camada 2 cruza a detecção binária com o cadastro do alvo:

**Tabela 2.** Regras de decisão.

| Detecção | Alvo | Classificação | Ação |
|----------|------|---------------|------|
| Pista | `P*` | Alerta vermelho | Interdição (PF/FAB) |
| Pista | O05 (Surucucu) | Geofencing de defesa | Ignorar: base do 4º Pelotão Especial de Fronteira |
| Pista | O06 (Guiana) | Alerta diplomático | Vetar: território estrangeiro |
| Pista | O01, O03, O04 | Tráfego lícito | Suprimir: apoio SESAI/FUNAI |
| Sem pista | `N*`, O02 | Negativo confirmado | Nenhuma |
| **Qualquer outra combinação** | — | **Anomalia de inferência** | **Análise humana** |

A última linha é a salvaguarda central: quando a imagem e o cadastro discordam, o sistema não escolhe um lado e encaminha o caso para um analista.

## Resultados

### Camada 1: validação

O *early stopping* interrompeu o treino na época 24; o melhor peso foi o da **época 9** (~2,3 min de treino, 3,5–3,8 GB de VRAM).

**Tabela 3.** Métricas no conjunto de validação (4 imagens, 2 pistas).

| Métrica | Valor |
|---------|-------|
| mAP50 | **0,995** |
| mAP50-95 | **0,846** |
| Precisão | 0,923 |
| Recall | 1,000 |

Com apenas duas pistas na validação, essas métricas dizem pouco. O resultado por alvo é mais informativo:

**Tabela 4.** Resultado por alvo de validação (nunca vistos no treino).

| Alvo | Categoria | Detecção (conf ≥ 0,40) | Correto? |
|------|-----------|------------------------|----------|
| P05 | Pista clandestina | pista (~0,7) | sim |
| O01 | Pista oficial | pista (~0,8) | sim |
| N03 | *Hard negative* (estradas de mineração) | nenhuma (máx. ~0,3) | sim |
| N01 | *Hard negative* (pátio de garimpo) | **pista (~0,5)** | **não** |

- **As duas pistas foram detectadas**, incluindo uma pista oficial em outro trecho da TI.
- **Um dos dois *hard negatives* gerou falso positivo.** Em N01, o modelo marcou uma faixa estreita de solo exposto junto ao garimpo como pista.
- Em N03, houve uma detecção abaixo do limiar (~0,3): com um limiar de 0,25, os dois negativos teriam gerado falso positivo.

<p float="left">
  <img src="4_outputs/figuras_artigo/val_batch0_pred.jpg" width="48%" />
  <img src="4_outputs/figuras_artigo/results.png" width="50%" />
</p>

> Predições do modelo nos 4 alvos de validação (N01, O01, N03, P05) e curvas de treino, geradas pelo Ultralytics. Demais figuras (curvas PR, F1 e matrizes de confusão) em [`4_outputs/figuras_artigo/`](4_outputs/figuras_artigo/).

### Camada 2: auditoria dos 17 alvos

O motor de regras foi aplicado aos 17 alvos ([`relatorio_final_camada2.csv`](4_outputs/relatorio_final_camada2.csv)). Treze deles fizeram parte do treino, então esta etapa avalia a **lógica de decisão**, não a capacidade de generalização do detector.

**Tabela 5.** Classificações emitidas.

| Classificação | Alvos | Qtd. |
|---------------|-------|------|
| Alerta vermelho | P01–P08 | 8 |
| Tráfego lícito (alerta suprimido) | O01, O03, O04 | 3 |
| Geofencing de defesa | O05 | 1 |
| Alerta diplomático | O06 | 1 |
| Negativo confirmado | N02, N03, O02 | 3 |
| **Anomalia de inferência → análise humana** | **N01** | **1** |

- **As regras funcionaram como projetado:** as detecções em pistas oficiais (O01, O03–O06) foram neutralizadas, sem gerar alerta de interdição.
- **O falso positivo de N01 não virou ação.** Como "pista detectada" em um alvo `N` não corresponde a nenhuma regra operacional, o caso foi encaminhado para análise humana.

### Análise crítica

Uma revisão do trabalho após a submissão identificou as limitações abaixo. Elas não invalidam a arquitetura, mas restringem o que os resultados demonstram.

**Tabela 6.** Limitações identificadas.

| # | Limitação | Impacto |
|---|-----------|---------|
| 1 | **Validação com 4 imagens e 2 pistas** | mAP50 de 0,995 é praticamente o máximo possível com 2 objetos. Não há intervalo de confiança nem medida de generalização. |
| 2 | **Sem conjunto de teste separado** | A validação que escolheu o melhor peso (*early stopping*) é a mesma que reporta as métricas, o que tende a superestimá-las. |
| 3 | **Camada 2 usa o prefixo do ID** (`P`, `N`, `O05`...), que codifica o rótulo verdadeiro | Em operação, uma pista nova não tem ID. O motor demonstra a lógica de decisão, mas não classifica alvos desconhecidos. |
| 4 | **O "acerto" em N01 depende do item 3** | O caso só virou anomalia porque o sistema já sabia que N01 era negativo. Em uma área sem cadastro, o mesmo falso positivo teria virado **alerta vermelho**. |
| 5 | **O02 anotada como negativa**, embora seja uma pista oficial como O01 e O03–O06 | O modelo recebe sinais contraditórios sobre a mesma classe, e o relatório descreve O02 como "área de garimpo/estrada". |
| 6 | **Auditoria da Camada 2 inclui alvos de treino** | O "8/8 alertas vermelhos" inclui 7 pistas que o modelo viu no treino. Apenas P05 é evidência de generalização. |
| 7 | **Imagens de um serviço de mapas não oficial**, sem data de aquisição | Mosaico com emendas visíveis, sem controle temporal e sem garantia de reprodutibilidade; uso restrito pelos termos do provedor. |

## Discussão

**1. Separar "ver" de "decidir" é a contribuição principal.** A arquitetura deixa explícito que uma detecção visual é uma hipótese, não uma decisão. Mesmo com um detector melhor, uma pista oficial continuará parecida com uma clandestina, e essa distinção só pode vir de informação externa à imagem.

**2. O falso positivo de N01 é esperado.** Pátios de garimpo, frentes de lavra e estradas de mineração são exatamente as estruturas com maior semelhança visual a pistas: solo exposto, bordas retas, orientação definida. Com 3 *hard negatives* no total (1 no treino), o modelo teve pouca oportunidade de aprender essa diferença.

**3. A salvaguarda precisa funcionar sem o gabarito.** Para que a Camada 2 opere em áreas desconhecidas, as regras precisam consultar **camadas geográficas**, e não o ID do alvo: polígonos de Terras Indígenas (FUNAI), cadastro de aeródromos (ANAC), limites internacionais e áreas militares. Assim, uma detecção dentro de um aeródromo cadastrado seria suprimida, uma detecção fora de qualquer cadastro geraria alerta, e a revisão humana poderia ser acionada por **baixa confiança** do detector, em vez de por divergência com um rótulo conhecido.

**4. Com 17 alvos, o trabalho é uma prova de conceito.** O pipeline completo (ingestão, anotação, divisão sem vazamento, treino e regras) funciona de ponta a ponta. Medir o desempenho real exige uma amostra ordens de grandeza maior.

## Conclusões

- A arquitetura em duas camadas **separa a detecção visual da decisão operacional**, e com isso impede que detecções em pistas oficiais, militares ou estrangeiras gerem alertas de interdição.
- O detector encontrou as **2 pistas** da validação, mas gerou **1 falso positivo em 2 negativos**, justamente no tipo de estrutura mais parecido com uma pista: um pátio de garimpo.
- A divisão **por alvo** evitou o vazamento mais comum em conjuntos aumentados (variações da mesma imagem em treino e validação).
- As métricas altas (mAP50 de 0,995) refletem o tamanho da validação, não a qualidade do modelo. E a salvaguarda da Camada 2 só funcionou em N01 porque o rótulo do alvo era conhecido.

## Trabalhos futuros

Melhorias na avaliação:

- **Ampliar o conjunto de dados** para centenas de pistas, com dezenas de *hard negatives* de garimpo, e reservar um **conjunto de teste** separado da validação.
- **Validação cruzada por alvo** (*group k-fold*) e intervalos de confiança para as métricas.
- **Revisar a anotação de O02** e padronizar o critério: toda pista, oficial ou não, é da classe `pista_de_pouso`.

Evolução da arquitetura:

- **Camada 2 geográfica:** substituir o prefixo do ID por consultas espaciais a camadas oficiais (TIs da FUNAI, aeródromos da ANAC, fronteiras, áreas militares).
- **Varredura de área:** aplicar o detector em janelas deslizantes sobre regiões inteiras, e não apenas em coordenadas conhecidas.
- **Imagens oficiais e datadas:** CBERS-4A e Amazônia-1 (INPE), ou Sentinel-2, via Brazil Data Cube, para permitir análise temporal (surgimento de novas pistas) e reprodutibilidade.

## Como executar

Requer Python 3.12+ e, para o treino, uma GPU NVIDIA com CUDA 12.1.

```bash
python -m venv venv
venv\Scripts\activate                  # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt        # já inclui o índice do PyTorch para CUDA 12.1

python 00_check_gpu.py                 # verifica GPU e CUDA
python 01_download_tiles.py            # etapa 1: baixa e costura os mosaicos dos 17 alvos
python 02_annotate_obb.py              # etapa 2: anotação interativa (clique nos 4 cantos de cada pista)
python 03_data_augmentation_obb.py     # etapas 3 e 4: divisão por alvo e aumento de dados
python 04_train_yolov8_obb.py          # etapa 5: treino do YOLOv8s-OBB (~3 min em uma RTX 3050)
python 05_layer2_geofencing_filter.py  # etapa 6: motor de regras sobre os 17 alvos
python 06_generate_word_paper.py       # opcional: gera o manuscrito em .docx
```

| Script | O que faz |
|--------|-----------|
| `01_download_tiles.py` | Converte lat/lon em tiles, baixa a grade 4 × 4 e salva o mosaico em `1_dataset/raw_tiles/`. |
| `02_annotate_obb.py` | Ferramenta OpenCV: `[S]` salva, `[R]` reinicia, `[E]` marca como negativo, `[Q]` sai. Retoma de onde parou. |
| `03_data_augmentation_obb.py` | Divide por alvo, gera as variações de treino e escreve o `data.yaml`. |
| `04_train_yolov8_obb.py` | Treina com batch 16 (ou 8, se faltar memória) e valida o melhor peso. |
| `05_layer2_geofencing_filter.py` | Roda o detector em cada alvo, aplica as regras e salva o relatório CSV. |

Os mosaicos, anotações e pesos não são versionados, mas os resultados (relatório da Camada 2, figuras e manuscrito) estão em [`4_outputs/`](4_outputs/) para consulta sem executar o pipeline.

## Estrutura do repositório

```
├── 00_check_gpu.py ... 06_generate_word_paper.py   # pipeline, um script por etapa
├── 1_dataset/
│   ├── alvos.csv               # 17 alvos com coordenadas e rótulos
│   ├── raw_tiles/              # mosaicos de satélite (gerado, não versionado)
│   ├── yolo_format/            # anotações OBB (gerado, não versionado)
│   └── yolo_augmented/         # dataset dividido e aumentado (gerado, não versionado)
├── 3_models/                   # pesos treinados (gerado, não versionado)
├── 4_outputs/
│   ├── figuras_artigo/         # curvas, matrizes de confusão e predições na validação
│   ├── paper/                  # manuscrito do artigo
│   ├── dossie_tecnico.md            # registro técnico detalhado de cada etapa
│   └── relatorio_final_camada2.csv  # classificação dos 17 alvos pela Camada 2
└── requirements.txt
```

## Referências

- FERREIRA, K. R. et al. Earth Observation Data Cubes for Brazil: requirements, methodology and products. *Remote Sensing*, v. 12, n. 24, p. 4033, 2020.
- INSTITUTO NACIONAL DE PESQUISAS ESPACIAIS (INPE). *Projeto PRODES: monitoramento do desmatamento da floresta amazônica brasileira por satélite*. São José dos Campos: INPE, 2020.
- JOCHER, G.; CHAURASIA, A.; QIU, J. *Ultralytics YOLOv8*. 2023. Disponível em: https://github.com/ultralytics/ultralytics.
- XIA, G.-S. et al. DOTA: a large-scale dataset for object detection in aerial images. In: *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, p. 3974–3983, 2018.
- ZANZOTTO, F. M. Human-in-the-loop Artificial Intelligence. *Journal of Artificial Intelligence Research*, v. 64, p. 243–252, 2019.

---

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
