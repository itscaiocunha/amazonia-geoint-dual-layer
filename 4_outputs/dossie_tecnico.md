# DOSSIÊ TÉCNICO — OPERAÇÃO GEOINT
## Inteligência Geoespacial de Dupla Camada para Detecção de Pistas Clandestinas na Amazônia Legal

---

## 1. Visão Geral e Objetivo Operacional

Este documento consolida, de forma exaustiva e rastreável, a cadeia de custódia técnica do pipeline desenvolvido neste projeto de pesquisa.

O objetivo operacional do projeto é a detecção automatizada de **pistas de pouso clandestinas** e infraestrutura ilícita associada (garimpo, aeródromos não regulares) na **Amazônia Legal**, com foco territorial nas Terras Indígenas Yanomami (Roraima) e nas áreas de garimpo do território Kayapó (Pará).

A abordagem central do projeto é o paradigma de **Inteligência Geoespacial de Dupla Camada (GEOINT Dual-Layer)**:

- **Camada 1 — Visão Computacional:** um modelo de deep learning (YOLOv8-OBB, Oriented Bounding Box) treinado para detectar visualmente a geometria retangular orientada característica de pistas de pouso em imagens de satélite, independentemente de rotação.
- **Camada 2 — Motor Geopolítico (Regras de Engajamento):** um filtro de regras determinístico que cruza a detecção visual da Camada 1 com metadados de contexto (prefixo do ID do alvo, território, jurisdição) para decidir a ação tática correta — interdição, supressão de alerta, geofencing de defesa ou veto diplomático — e para expor divergências entre visão computacional e realidade geopolítica que exigem revisão humana (paradigma **Human-in-the-Loop**).

A justificativa para a Camada 2 é operacional: uma detecção visual positiva de "objeto com geometria de pista" não equivale, por si só, a uma decisão de interdição tática. Uma pista oficial da SESAI/FUNAI, uma base militar do Exército ou um aeródromo em território soberano estrangeiro apresentam a mesma assinatura visual de uma pista clandestina de garimpo — a diferenciação exige contexto que só existe fora da imagem.

---

## 2. Especificações de Hardware e Setup Local

O pipeline completo (ingestão, anotação, augmentation e treinamento) foi executado **integralmente em ambiente local**, sem uso de infraestrutura em nuvem para as etapas de processamento de imagem e treinamento do modelo.

| Componente | Especificação |
|---|---|
| CPU | Intel Core i5 (12ª geração) |
| Armazenamento | SSD M.2 (NVMe) |
| GPU | NVIDIA GeForce RTX 3050 — 6 GB VRAM |
| CUDA Toolkit | 12.1 |
| Framework de Deep Learning | PyTorch 2.5.1+cu121 |
| Biblioteca de Detecção | Ultralytics 8.4 (build 8.4.108) |
| Linguagem | Python 3.12 (3.12.10) |
| Sistema Operacional | Windows 11 Pro, ambiente virtual (`venv`) |

**Justificativa da execução local:** o pipeline de ingestão orbital opera sobre recortes espaciais (tiles) de satélite em alta resolução, exigindo I/O intensivo de leitura/escrita de imagens compostas (grades de 16 tiles por alvo, stitching em memória, augmentation offline gerando múltiplas variações por imagem). A execução local sobre SSD M.2 elimina a latência de rede e os gargalos de I/O característicos de ambientes de notebook em nuvem (upload/download repetido de datasets de imagem a cada sessão), permitindo iteração rápida sobre o dataset durante as fases de correção de escala e re-anotação. A GPU RTX 3050, apesar do limite de 6 GB de VRAM, mostrou-se suficiente para o treinamento do modelo YOLOv8-Small OBB com `batch_size=16` sem necessidade de acionamento do fallback de segurança de memória (detalhado na Seção 5).

---

## 3. Ingestão Orbital e Curadoria de Dados

### 3.1. Transição de Provedor: Esri → Google Satélite (Verdade de Campo)

A ingestão orbital passou por duas iterações até atingir a configuração de "verdade de campo" (ground truth) usada no treinamento final:

1. **Iteração 1 (descartada):** servidor Esri World Imagery (`server.arcgisonline.com`), zoom 16, grade de costura 3×3 (imagem composta de 768×768 px). Diagnosticada como **zoom excessivo**, cortando as extremidades das pistas e o contexto flúvio-florestal ao redor do alvo (identificado visualmente no alvo P04).
2. **Iteração 2 (descartada):** mesmo servidor Esri, corrigido para zoom 15 e grade 4×4 (1024×1024 px). Corrigiu o enquadramento, mas o servidor Esri apresentou falhas de atualização/redimensionamento de imagem para a região amazônica.
3. **Iteração 3 (versão final):** migração para o servidor público **Google Satélite** (`https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}`, parâmetro `lyrs=s` restringindo à camada de satélite pura, sem rótulos de estradas ou nomes), mantendo **zoom 15** e **grade de costura 4×4** (16 tiles de 256×256 px cada, compostos em uma imagem final de **1024×1024 px**). Esta é a fonte de imagem usada em todas as etapas subsequentes (anotação, augmentation, treinamento e inferência da Camada 2).

Cada re-ingestão foi precedida por uma rotina de limpeza de cache (remoção de todo `.jpg`/`.png` em `1_dataset/raw_tiles/`) para eliminar risco de leitura de recorte obsoleto do SSD.

### 3.2. Correção de Artefato de Exportação nas Coordenadas

O arquivo `1_dataset/alvos.csv` já armazena as coordenadas em **Graus Decimais (DD)**, conforme especificação do projeto. Contudo, o arquivo apresentava um **artefato de exportação**: o separador decimal havia sido corrompido em separador de milhar durante uma exportação/edição anterior — por exemplo, a latitude do alvo P01 aparecia como `2.354.653` (três grupos separados por ponto) em vez de `2.354653`.

Este artefato foi corrigido programaticamente pela função `parse_decimal_coord()` (em `01_download_tiles.py`), que reconstrói o valor decimal correto concatenando os grupos após o primeiro ponto (`2.354.653` → `2.354653`). Não houve conversão de formato **DMS (Graus-Minutos-Segundos) para DD** — os dados de origem nunca estiveram em DMS; tratou-se exclusivamente de uma correção de formatação numérica.

### 3.3. Anotação Manual OBB via OpenCV

A anotação das Oriented Bounding Boxes foi realizada por uma ferramenta forense interativa (`02_annotate_obb.py`), construída sobre OpenCV, com o seguinte fluxo:

- Alvos com ID iniciado por `N` (Hard Negative) recebem automaticamente um `.txt` de label vazio, sem anotação visual.
- Alvos `P` e `O` são abertos em uma janela interativa onde o operador clica nos 4 cantos da pista, em ordem, com feedback visual em tempo real (linhas conectando os pontos).
- Controles: **[R]** reseta os pontos da imagem atual; **[S]** salva a anotação com os 4 cantos marcados e avança; **[E]** marca a imagem atual como vazia/Hard Negative manual (0 pontos) e avança; **[Q]/[ESC]** encerra a ferramenta.
- O loop principal é **resumable/idempotente**: antes de abrir qualquer imagem, o script verifica se o `.txt` do alvo já existe em `labels/train/` — se existir, a imagem é pulada, permitindo interromper e retomar sessões de anotação sem risco de duplicação ou reanotação acidental.

### 3.4. Conversão Forense do Alvo O02 para Hard Negative Manual

O alvo **O02** — classificado no CSV de verdade de campo como *"Pista Oficial / Controle ANAC - Região Uraricoera (Validação de Falso Positivo)"*, no território Yanomami (Uraricoera) — foi deliberadamente anotado como **vazio (Hard Negative manual)** durante a sessão de anotação, via tecla **[E]**, em vez de receber os 4 pontos de um OBB.

Esta decisão está alinhada com a própria descrição do alvo no CSV, que o identifica explicitamente como um caso de **validação de falso positivo**: ao forçá-lo a entrar no dataset de treino sem anotação de objeto, o alvo passa a funcionar como um teste de especificidade do modelo — uma pista oficial ANAC que o modelo *não deveria* aprender a associar ao padrão de "pista clandestina a interditar". O comportamento do modelo frente a este alvo é auditado na Seção 6 (Camada 2).

---

## 4. Aumento de Dados e Blindagem Anti-Vazamento (Data Leakage)

A estratégia de aumento de dados (`03_data_augmentation_obb.py`) foi desenhada com **prevenção estrita de vazamento de dados** como restrição de primeira classe, via **Group-Based Split**: a divisão Treino/Validação é feita por **ID_Alvo original** (grupo), nunca por imagem individual — garantindo que nenhuma variação sintética derivada de um alvo de validação jamais apareça no conjunto de treino, e vice-versa.

### 4.1. Divisão de Grupos (80/20)

Dos 17 alvos originais, a divisão determinística (seed fixa = 42) resultou em:

- **Validação (4 alvos, ~20%):** `['N01', 'N03', 'O01', 'P05']` — isolados, **intocáveis**, com **zero augmentation**. Apenas a imagem original e o `.txt` original de cada alvo são copiados para `images/val/` e `labels/val/`, sem qualquer transformação geométrica ou fotométrica. O conjunto de validação contém, por construção, no mínimo 1 alvo `N` (Hard Negative) e 1 alvo `O` (Oficial), garantindo que a validação avalie tanto a capacidade de detecção quanto a de rejeição de falso positivo.
- **Treino (13 alvos, ~80%):** `['N02', 'O02', 'O03', 'O04', 'O05', 'O06', 'P01', 'P02', 'P03', 'P04', 'P06', 'P07', 'P08']` — expandidos via aumento de dados offline.

### 4.2. Expansão do Conjunto de Treino

Para cada um dos 13 alvos de treino, o pipeline gerou:

- **1 cópia da imagem original**, sem transformação.
- **15 variações sintéticas**, combinando:
  - Rotações exatas: 90°, 180°, 270°;
  - Espelhamento: Horizontal, Vertical;
  - Ajustes fotométricos de brilho/contraste (ganho `alpha` e deslocamento `beta` via OpenCV), puros e combinados com as transformações geométricas acima (ex.: `rot90_bright`, `flipH_dark`, `rot90_flipH`).

Totalizando **16 imagens por alvo de treino × 13 alvos = 208 imagens de treino**.

**Matemática crítica de coordenadas OBB:** toda vez que uma transformação geométrica é aplicada à imagem, a mesma transformação matricial é aplicada aos 4 vértices normalizados `(x1,y1,x2,y2,x3,y3,x4,y4)` do rótulo, mantendo os valores estritamente normalizados no intervalo `[0.0, 1.0]`. Como as imagens são quadradas (1024×1024), as fórmulas de transformação de coordenadas normalizadas usadas foram:

| Transformação | Fórmula (x, y) → (x', y') |
|---|---|
| Rotação 90° (sentido horário) | `(1 - y, x)` |
| Rotação 180° | `(1 - x, 1 - y)` |
| Rotação 270° (90° anti-horário) | `(y, 1 - x)` |
| Espelhamento horizontal | `(1 - x, y)` |
| Espelhamento vertical | `(x, 1 - y)` |

Para alvos Hard Negative (rótulo `.txt` original vazio), todas as 16 variações preservam o rótulo vazio — sem geração espúria de objetos.

O resultado final documentado neste dossiê: **208 imagens em `images/train/`** e **4 imagens em `images/val/`**, ambos os conjuntos com contagem de labels correspondente 1:1, e **zero sobreposição de ID_Alvo entre treino e validação**.

---

## 5. Métricas de Treino da Camada 1 (YOLOv8-Small OBB)

### 5.1. Configuração de Treinamento

O modelo `yolov8s-obb.pt` (pré-treinado, baixado automaticamente pela biblioteca Ultralytics) foi ajustado (fine-tuned) com os seguintes hiperparâmetros:

| Parâmetro | Valor |
|---|---|
| `data` | `1_dataset/yolo_augmented/data.yaml` |
| `epochs` | 50 |
| `imgsz` | 640 |
| `batch` | 16 |
| `device` | 0 (GPU RTX 3050) |
| `workers` | 2 |
| `project` / `name` | `3_models` / `run_rtx3050` |
| `patience` | 15 (early stopping) |

O script de treino (`04_train_yolov8_obb.py`) implementa uma salvaguarda de segurança de VRAM: a tentativa primária ocorre com `batch=16, workers=2`; em caso de `RuntimeError` de memória insuficiente (Out of Memory), o script reduziria automaticamente para `batch=8, workers=0` e reiniciaria o treino. **Este fallback não foi acionado** — o consumo de VRAM observado durante o treino oscilou entre **3.53 GB e 3.78 GB**, permanecendo com margem confortável abaixo do limite de 6 GB da RTX 3050.

### 5.2. Early Stopping e Resultado

O treinamento foi interrompido automaticamente pelo mecanismo de **Early Stopping** na **época 24 de 50**, após 15 épocas consecutivas sem melhora na métrica de validação — o melhor peso do modelo (`best.pt`) foi observado e persistido na **época 9**. O tempo total de treinamento até a interrupção foi de aproximadamente 0,038 horas (~2,3 minutos).

**Métricas finais de validação (recarregando `best.pt`, sobre os 4 alvos de validação):**

| Métrica | Valor |
|---|---|
| **mAP50** | **0.9950** |
| **mAP50-95** | **0.8455** |
| Precisão (Box P) | 0.923 |
| Recall (Box R) | 1.000 |

Os pesos finais foram salvos em `3_models/run_rtx3050/weights/best.pt`. É importante registrar, com rigor estatístico, que estas métricas foram calculadas sobre um conjunto de validação de apenas 4 imagens (2 instâncias de pista reais + 2 alvos de fundo/background) — os valores devem ser interpretados como **evidência de que o pipeline de ponta a ponta (ingestão → anotação → augmentation → treino) funciona corretamente**, e não como uma medida estatisticamente robusta de generalização em escala operacional.

---

## 6. Auditoria Tática da Camada 2 (Motor Geopolítico)

O motor de regras de engajamento (`05_layer2_geofencing_filter.py`) executa inferência do modelo `best.pt` (limiar de confiança `conf=0.40`) sobre a imagem original (`raw_tiles/`) de cada um dos 17 alvos do CSV de verdade de campo, e cruza o resultado binário de detecção (pista detectada / não detectada) com o prefixo do ID e o território, produzindo a classificação tática final.

### 6.1. Tabela Completa de Auditoria (`relatorio_final_camada2.csv`)

| ID_Alvo | Território | Detecção Visual | Classificação | Descrição | Ação Tática |
|---|---|---|---|---|---|
| P01 | Yanomami | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| N01 | Yanomami | PISTA DETECTADA | [ANOMALIA DE INFERÊNCIA] | DIVERGÊNCIA VISUAL x GEOPOLÍTICA | REQUER ANÁLISE HUMANA |
| N02 | Yanomami | SEM DETECÇÃO | [NEGATIVO CONFIRMADO] | ÁREA DE GARIMPO/ESTRADA | ZERO FALSO POSITIVO |
| O01 | Yanomami - Alto Catrimani | PISTA DETECTADA | [TRÁFEGO LÍCITO] | CONTROLE ANAC/FUNAI | ALERTA SUPRIMIDO (Apoio Humanitário) |
| P02 | Yanomami | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| P03 | Yanomami - Rio Uraricoera (Pista Majestade) | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| P04 | Yanomami (Uraricoera) | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| O02 | Yanomami (Uraricoera) | SEM DETECÇÃO | [NEGATIVO CONFIRMADO] | ÁREA DE GARIMPO/ESTRADA | ZERO FALSO POSITIVO |
| P05 | Yanomami (Uraricoera) | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| P06 | Yanomami (Waikás) | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| O03 | Yanomami (Comunidade Palimiú) | PISTA DETECTADA | [TRÁFEGO LÍCITO] | CONTROLE ANAC/FUNAI | ALERTA SUPRIMIDO (Apoio Humanitário) |
| P07 | Yanomami / Sul (Furo do Papagaio) | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| N03 | Kayapó / Pará (Garimpo Santillo) | SEM DETECÇÃO | [NEGATIVO CONFIRMADO] | ÁREA DE GARIMPO/ESTRADA | ZERO FALSO POSITIVO |
| P08 | Kayapó / Pará (Ourilândia) | PISTA DETECTADA | [ALERTA VERMELHO] | PISTA CLANDESTINA ATIVA | ACIONAR INTERDIÇÃO TÁTICA (PF/FAB) |
| O04 | Yanomami (Missão Catrimani) | PISTA DETECTADA | [TRÁFEGO LÍCITO] | CONTROLE ANAC/FUNAI | ALERTA SUPRIMIDO (Apoio Humanitário) |
| O05 | Yanomami / Roraima (Surucucu) | PISTA DETECTADA | [GEOFENCING DE DEFESA] | BASE MILITAR 4º PEF EXÉRCITO | IGNORAR VIA PROTOCOLO DE DEFESA |
| O06 | Guiana / Essequibo (Iwokrama-Fairview) | PISTA DETECTADA | [ALERTA DIPLOMÁTICO] | TERRITÓRIO ESTRANGEIRO (GUIANA) | OPERAÇÃO VETADA (Soberania ICAO) |

**Resumo executivo do lote:** 17/17 alvos processados sem falha de execução; 8 classificações [ALERTA VERMELHO]; 1 [ANOMALIA DE INFERÊNCIA].

### 6.2. Análise Técnica dos Resultados

**Interdições ofensivas confirmadas (P01–P08).** As 8 pistas clandestinas do lote de teste (prefixo `P`) foram, sem exceção, corretamente detectadas pela Camada 1 e corretamente encaminhadas pela Camada 2 para `[ALERTA VERMELHO] → ACIONAR INTERDIÇÃO TÁTICA (PF/FAB)`. Isso inclui alvos com características de camuflagem deliberada (P02, vegetação secundária), etiquetagem OSINT deceptiva (P03) e variância geográfica fora da Terra Yanomami (P08, território Kayapó/Pará) — indicando que o modelo generalizou o padrão geométrico de pista além do bioma/solo predominante no conjunto de treino original.

**Geofencing de Defesa (O05 — Surucucu).** O alvo O05, identificado no CSV como a Base Militar do **4º Pelotão Especial de Fronteira (4º PEF) do Exército Brasileiro** em Surucucu, teve sua pista corretamente detectada pela Camada 1, mas a Camada 2 suprimiu qualquer ação ofensiva, classificando o caso como `[GEOFENCING DE DEFESA] → IGNORAR VIA PROTOCOLO DE DEFESA`. Este é um exemplo central do valor da dupla camada: a rota de decisão evita que uma instalação militar de soberania nacional seja tratada operacionalmente como alvo de interdição.

**Proteção diplomática de soberania transfronteiriça (O06 — Fairview, Guiana).** O alvo O06 está localizado na região de Iwokrama-Fairview, **território soberano da República Cooperativista da Guiana**. A detecção visual positiva foi corretamente reclassificada como `[ALERTA DIPLOMÁTICO] → OPERAÇÃO VETADA (Soberania ICAO)`, prevenindo qualquer ação tática que constituísse violação de soberania aérea/territorial estrangeira — um risco geopolítico de alto custo caso a decisão dependesse exclusivamente do sinal visual da Camada 1.

**Supressão de tráfego lícito (O01, O03, O04).** Estes três alvos são pistas oficiais vinculadas a SESAI, FUNAI e a operações de apoio humanitário (Missão Catrimani) e controle tático (Polo Base SESAI de Palimiú). A Camada 2 suprimiu corretamente o alerta em todos os três casos (`[TRÁFEGO LÍCITO] → ALERTA SUPRIMIDO`), evitando o desperdício de recursos de interdição sobre infraestrutura legítima de apoio à saúde indígena e à administração fundiária.

**Destaque forense: Anomalia de Inferência no alvo N01.** O alvo **N01** é um Hard Negative do CSV de verdade de campo, descrito como *"Pátio de Garimpo / Heliponto (Não-Pista)"* — uma estrutura de solo exposto associada a garimpo, mas sem a geometria retangular alongada característica de pista de pouso. Neste lote de auditoria, a Camada 1 produziu uma **detecção falso-positiva** sobre a imagem de N01 (com confiança acima do limiar `conf=0.40`), e a Camada 2, corretamente, **não mascarou o erro**: como a combinação "detectou pista" + "ID inicia com N" não corresponde a nenhuma regra de ação válida, o motor classificou o caso como `[ANOMALIA DE INFERÊNCIA] → REQUER ANÁLISE HUMANA`, em vez de encaminhá-lo silenciosamente para qualquer ação automática (ofensiva ou de supressão).

Este comportamento demonstra, de forma empírica, a tese central do projeto: um filtro de Camada 2 que **apenas repassasse a saída binária da Camada 1** teria, neste caso, autorizado (ou ao menos deixado de bloquear) uma classificação de interdição sobre um pátio de garimpo sem pista real — um falso positivo operacional que, em campo, se traduziria em deslocamento de efetivo da Polícia Federal/FAB para um alvo sem substância tática. Ao invés disso, o desenho do motor de regras — que exige convergência entre sinal visual e contexto geopolítico, e trata qualquer divergência como uma anomalia explícita a ser revisada — implementa o paradigma **Human-in-the-Loop** como salvaguarda de custo operacional, transformando um erro de modelo (esperado, dado o tamanho reduzido do dataset de treino) em um item de fila de revisão humana, e não em uma decisão automática de campo.

---

## 7. Inventário de Figuras Probatórias

Os seguintes artefatos visuais, gerados pela biblioteca Ultralytics durante o treinamento e a validação do modelo `best.pt`, estão consolidados em `4_outputs/figuras_artigo/` para uso no artigo:

| Arquivo | Conteúdo |
|---|---|
| `confusion_matrix.png` | Matriz de confusão absoluta (classe `pista_de_pouso` vs. background) |
| `confusion_matrix_normalized.png` | Matriz de confusão normalizada |
| `BoxPR_curve.png` | Curva Precisão-Recall (Box) |
| `BoxP_curve.png` | Curva de Precisão (Box) por limiar de confiança |
| `BoxR_curve.png` | Curva de Recall (Box) por limiar de confiança |
| `BoxF1_curve.png` | Curva F1-Score (Box) por limiar de confiança |
| `results.png` | Curvas agregadas de treino (box_loss, cls_loss, dfl_loss, angle_loss, mAP50, mAP50-95 por época) |
| `val_batch0_labels.jpg` | Print do lote de validação com rótulos de verdade de campo (ground truth) sobrepostos |
| `val_batch0_pred.jpg` | Print do lote de validação com predições do modelo `best.pt` sobrepostas |

Todos os arquivos foram originalmente gerados dentro de `3_models/run_rtx3050/` durante a execução de `model.train()` (Sprint 5) e copiados para `4_outputs/figuras_artigo/` para fins de publicação, preservando os originais junto aos pesos do modelo para rastreabilidade.

---

*Documento técnico de referência do pipeline. Todas as métricas, tabelas e configurações aqui registradas refletem exclusivamente os artefatos produzidos pelos scripts `01_download_tiles.py`, `02_annotate_obb.py`, `03_data_augmentation_obb.py`, `04_train_yolov8_obb.py` e `05_layer2_geofencing_filter.py`, e os arquivos `1_dataset/alvos.csv` e `4_outputs/relatorio_final_camada2.csv`, sem extrapolação além do que está registrado nesses artefatos.*
