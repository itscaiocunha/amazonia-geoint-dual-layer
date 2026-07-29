# 🛰️ GEOINT — Detecção de Pistas Clandestinas na Amazônia Legal

**Inteligência Geoespacial de Dupla Camada (GEOINT Dual-Layer): Visão Computacional + Motor de Regras Geopolíticas**

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.5.1" />
  <img src="https://img.shields.io/badge/Ultralytics-YOLOv8--OBB-00FFFF?logo=yolo&logoColor=black" alt="YOLOv8-OBB" />
  <img src="https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.1" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License" />
</p>

---

## 1. Visão Geral do Problema

A **Amazônia Legal** enfrenta uma pressão crescente de infraestrutura ilícita associada a garimpo ilegal: pistas de pouso clandestinas usadas para logística de maquinário, combustível, mercúrio e escoamento de minério, frequentemente em Terras Indígenas (foco territorial deste projeto: **Terra Yanomami**, em Roraima, e território **Kayapó**, no Pará).

O desafio técnico central **não é apenas detectar geometria de pista** — é evitar que um sistema automatizado confunda:

- uma pista clandestina de garimpo,
- com uma pista oficial de apoio humanitário (SESAI/FUNAI),
- com uma base militar do Exército Brasileiro,
- ou com um aeródromo em território soberano estrangeiro.

Todas essas estruturas compartilham a mesma assinatura visual (retângulo alongado orientado). Um modelo de visão computacional "cego" ao contexto geopolítico geraria **desperdício de recursos de interdição, risco de fogo amigo e potenciais crises diplomáticas**. Este projeto resolve essa ambiguidade com uma arquitetura de **duas camadas independentes**.

## 2. Arquitetura GEOINT Dual-Layer

```
┌─────────────────────────────┐        ┌──────────────────────────────────┐
│   CAMADA 1 — Visão Computac.│  --->  │   CAMADA 2 — Motor Geopolítico    │
│   YOLOv8s-OBB                │        │   Regras de Engajamento/Geofencing│
│   "Há uma pista aqui?"       │        │   "Essa pista é lícita ou ilícita?"│
└─────────────────────────────┘        └──────────────────────────────────┘
```

### Camada 1 — Visão Computacional (YOLOv8-OBB)

| Etapa | Detalhe |
|---|---|
| Fonte de imagem | Google Satélite (`mt1.google.com/vt/lyrs=s`), zoom 15, grade de costura 4×4 tiles (256px) → composição **1024×1024 px** |
| Anotação | Ferramenta forense própria em OpenCV — marcação manual dos 4 vértices do OBB, com modos `[R]` reset, `[S]` salvar, `[E]` marcar como vazio/Hard Negative, resumable |
| Anti Data Leakage | **Group-Based Split** por `ID_Alvo` original (nunca por imagem individual): 13 alvos treino / 4 alvos validação, validação **intocável** (zero augmentation) |
| Aumento de dados | 15 variações sintéticas por alvo de treino (rotações 90/180/270°, espelhamento H/V, ajustes de brilho/contraste, e combinações) + imagem original = **208 imagens de treino** |
| Modelo | `yolov8s-obb.pt` (Ultralytics), fine-tuning 50 épocas, `imgsz=640`, `batch=16`, GPU RTX 3050 (6GB VRAM), `patience=15` |

### Camada 2 — Motor de Regras de Engajamento Geopolítico

Cruza a detecção binária da Camada 1 (`conf >= 0.40`) com o cadastro territorial de cada alvo (prefixo do ID, território, jurisdição):

| Condição | Classificação | Ação |
|---|---|---|
| Pista detectada + ID inicia com `P` | 🔴 `[ALERTA VERMELHO]` | Acionar interdição tática (PF/FAB) |
| Pista detectada + `O05` (Surucucu) | 🛡️ `[GEOFENCING DE DEFESA]` | Ignorar — Base do 4º Pelotão Especial de Fronteira/Exército |
| Pista detectada + `O06` (Guiana) | 🌐 `[ALERTA DIPLOMÁTICO]` | Vetar operação — soberania estrangeira (ICAO) |
| Pista detectada + `O01`/`O03`/`O04` | ✅ `[TRÁFEGO LÍCITO]` | Suprimir alerta — apoio humanitário ANAC/FUNAI |
| Sem detecção + ID inicia com `N` ou `O02` | ⚪ `[NEGATIVO CONFIRMADO]` | Zero falso positivo |
| Qualquer divergência (ex.: pista `P` não detectada, ou pista detectada em alvo `N`) | ⚠️ `[ANOMALIA DE INFERÊNCIA]` | **Requer análise humana** (Human-in-the-Loop) |

## 3. Métricas de Desempenho (Camada 1)

Treino executado 100% local (RTX 3050 6GB, sem necessidade de fallback de VRAM), com **Early Stopping** acionado na época 24/50 — melhor peso persistido na época 9 (`patience=15`):

| Métrica | Valor |
|---|---|
| **mAP50** | **0.9950** |
| **mAP50-95** | **0.8455** |
| Precisão (Box P) | 0.923 |
| Recall (Box R) | 1.000 |

> Estas métricas foram obtidas sobre um conjunto de validação de 4 alvos (grupos isolados via Group-Based Split) — devem ser lidas como evidência de que o pipeline ponta-a-ponta funciona corretamente, e não como benchmark estatístico em escala operacional.

## 4. Estudo de Caso: Auditoria Tática da Camada 2

Rodando a inferência da Camada 1 + o motor de regras da Camada 2 sobre os 17 alvos de verdade de campo:

- **8/8 pistas clandestinas** (`P01`–`P08`) corretamente classificadas como `[ALERTA VERMELHO]`.
- **O05 (Surucucu)** e **O06 (Guiana)**: detecção visual positiva corretamente neutralizada por geofencing de defesa e veto diplomático, respectivamente.
- **O01, O03, O04**: tráfego lícito (SESAI/FUNAI/ANAC) corretamente suprimido.
- **N02, N03**: Hard Negatives corretamente confirmados como zero falso positivo.

### 🔎 Destaque forense: a Anomalia N01

O alvo **N01** (*"Pátio de Garimpo / Heliponto — Não-Pista"*) gerou uma **detecção falso-positiva** na Camada 1 — o solo exposto do pátio foi confundido com a geometria de uma pista. Em vez de mascarar esse erro ou disparar uma ação automática, a Camada 2 **recusou-se a classificar o caso em qualquer regra operacional** e emitiu:

```
[ANOMALIA DE INFERÊNCIA] -> REQUER ANÁLISE HUMANA
```

Esse comportamento é a prova empírica da tese central do projeto: um filtro geopolítico que **não repassa cegamente** a saída do modelo de visão computacional evita que um erro de IA — esperado em um dataset de treino reduzido — se converta em uma ação tática real de custo operacional alto (deslocamento de efetivo da Polícia Federal para um alvo sem substância). O paradigma **Human-in-the-Loop** transforma esse erro em um item de fila de revisão, não em uma decisão de campo.

## 5. Estrutura do Repositório

```
.
├── 00_check_gpu.py                    # Validação de ambiente CUDA/PyTorch
├── 01_download_tiles.py               # Sprint 2 — Ingestão orbital (Google Satélite)
├── 02_annotate_obb.py                 # Sprint 3.1 — Anotação forense OBB (OpenCV)
├── 03_data_augmentation_obb.py        # Sprint 4 — Augmentation anti-leakage (Group-Based Split)
├── 04_train_yolov8_obb.py             # Sprint 5 — Treino YOLOv8s-OBB (RTX 3050)
├── 05_layer2_geofencing_filter.py     # Sprint 6 — Motor de regras geopolíticas (Camada 2)
├── 06_generate_word_paper.py          # Compilação do manuscrito final (.docx)
├── 1_dataset/
│   └── alvos.csv                      # Tabela de verdade de campo (17 alvos)
├── 2_notebooks/                       # Notebooks de análise exploratória
├── 3_models/                          # Pesos treinados (gerado, ignorado no git)
├── 4_outputs/                         # Relatórios, figuras e manuscrito final (versionado)
├── CLAUDE.md                          # Diretrizes técnicas do projeto
└── requirements.txt
```

## 6. Instalação e Reprodução

### 6.1. Pré-requisitos

- Python 3.12+
- GPU NVIDIA com CUDA 12.1 (testado em RTX 3050, 6GB VRAM) — CPU-only funciona para inferência (Camada 2), mas não é recomendado para o treino (Sprint 5).

### 6.2. Setup do ambiente

```bash
git clone <url-do-seu-repositorio>
cd amazonia-geoint-dual-layer

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

> ⚠️ `requirements.txt` já inclui `--extra-index-url` para resolver os builds `+cu121` do PyTorch. Se preferir CPU-only ou outra versão de CUDA, instale `torch`/`torchvision` manualmente antes, seguindo as [instruções oficiais do PyTorch](https://pytorch.org/get-started/locally/).

### 6.3. Executando o pipeline completo

```bash
# 1. Verifica GPU/CUDA
python 00_check_gpu.py

# 2. Baixa e costura os recortes de satélite para os 17 alvos do CSV
python 01_download_tiles.py

# 3. Abre a ferramenta interativa de anotação OBB (clique nos 4 cantos de cada pista)
python 02_annotate_obb.py

# 4. Gera o dataset aumentado com Group-Based Split anti-leakage
python 03_data_augmentation_obb.py

# 5. Treina o YOLOv8s-OBB (~5 min em RTX 3050)
python 04_train_yolov8_obb.py

# 6. Roda a auditoria tática da Camada 2 sobre os 17 alvos
python 05_layer2_geofencing_filter.py

# 7. (Opcional) Compila o manuscrito final em .docx
python 06_generate_word_paper.py
```

Os relatórios finais (CSV de auditoria tática, dossiê técnico e manuscrito Word) já estão versionados em `4_outputs/` para consulta sem a necessidade de rodar o pipeline completo.

## 7. Licença

Distribuído sob a licença MIT — veja [LICENSE](LICENSE) para detalhes.

---

Desenvolvido por **Caio Cunha** como projeto de pesquisa independente.
