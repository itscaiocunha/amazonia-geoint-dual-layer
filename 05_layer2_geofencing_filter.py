"""
Sprint 6 - GEOINT
Camada 2 - Motor de Regras de Engajamento Geopolitico (Geofencing e Auditoria Tatica).

Cruza a deteccao visual do YOLOv8-OBB treinado (Sprint 5) com o contexto
geopolitico/territorial de cada alvo (prefixo do ID e Territorio do CSV),
para decidir a acao tatica correta e sinalizar divergencias que exigem
analise humana.
"""

import csv
import os

from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "1_dataset", "alvos.csv")
RAW_TILES_DIR = os.path.join(BASE_DIR, "1_dataset", "raw_tiles")
MODEL_WEIGHTS = os.path.join(BASE_DIR, "3_models", "run_rtx3050", "weights", "best.pt")
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "4_outputs", "relatorio_final_camada2.csv")

CONF_THRESHOLD = 0.40

OFICIAIS_DEFESA = {"O05"}
OFICIAIS_DIPLOMATICO = {"O06"}
OFICIAIS_TRAFEGO_LICITO = {"O01", "O03", "O04"}


def classify(id_alvo, detectou_pista):
    """Motor de Regras de Engajamento Geopolitico (Camada 2)."""
    if detectou_pista and id_alvo.startswith("P"):
        return "[ALERTA VERMELHO]", "PISTA CLANDESTINA ATIVA", "ACIONAR INTERDICAO TATICA (PF/FAB)"

    if detectou_pista and id_alvo in OFICIAIS_DEFESA:
        return "[GEOFENCING DE DEFESA]", "BASE MILITAR 4o PEF EXERCITO", "IGNORAR VIA PROTOCOLO DE DEFESA"

    if detectou_pista and id_alvo in OFICIAIS_DIPLOMATICO:
        return "[ALERTA DIPLOMATICO]", "TERRITORIO ESTRANGEIRO (GUIANA)", "OPERACAO VETADA (Soberania ICAO)"

    if detectou_pista and id_alvo in OFICIAIS_TRAFEGO_LICITO:
        return "[TRAFEGO LICITO]", "CONTROLE ANAC/FUNAI", "ALERTA SUPRIMIDO (Apoio Humanitario)"

    if (not detectou_pista) and (id_alvo.startswith("N") or id_alvo == "O02"):
        return "[NEGATIVO CONFIRMADO]", "AREA DE GARIMPO/ESTRADA", "ZERO FALSO POSITIVO"

    return "[ANOMALIA DE INFERENCIA]", "DIVERGENCIA VISUAL x GEOPOLITICA", "REQUER ANALISE HUMANA"


def print_ascii_table(headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(str(cell)))

    def build_separator(char="-"):
        return "+" + "+".join(char * (w + 2) for w in widths) + "+"

    def build_row(cells):
        parts = [f" {str(cell).ljust(widths[idx])} " for idx, cell in enumerate(cells)]
        return "|" + "|".join(parts) + "|"

    sep = build_separator()
    print(sep)
    print(build_row(headers))
    print(sep)
    for row in rows:
        print(build_row(row))
    print(sep)


def main():
    print("=" * 100)
    print("SPRINT 6 - CAMADA 2: GEOFENCING E AUDITORIA TATICA")
    print("=" * 100)

    if not os.path.isfile(MODEL_WEIGHTS):
        print(f"[ERRO] Pesos do modelo nao encontrados: {MODEL_WEIGHTS}")
        return
    if not os.path.isfile(CSV_PATH):
        print(f"[ERRO] CSV de alvos nao encontrado: {CSV_PATH}")
        return

    print(f"[OK] Carregando modelo treinado: {MODEL_WEIGHTS}")
    model = YOLO(MODEL_WEIGHTS)

    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)

    rows = []
    processados, falhas = 0, []

    with open(CSV_PATH, "r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)

        for entry in reader:
            id_alvo = entry.get("ID_Alvo", "").strip()
            territorio = entry.get("Territorio", "").strip()

            try:
                img_path = os.path.join(RAW_TILES_DIR, f"{id_alvo}_sat.jpg")
                if not os.path.isfile(img_path):
                    raise FileNotFoundError(f"Imagem nao encontrada: {img_path}")

                results = model(img_path, conf=CONF_THRESHOLD, verbose=False)
                detectou_pista = len(results[0].obb) > 0

                tag, descricao, acao = classify(id_alvo, detectou_pista)

                rows.append(
                    {
                        "ID_Alvo": id_alvo,
                        "Territorio": territorio,
                        "Deteccao_Visual": "PISTA DETECTADA" if detectou_pista else "SEM DETECCAO",
                        "Classificacao": tag,
                        "Descricao": descricao,
                        "Acao_Tatica": acao,
                    }
                )
                processados += 1

            except Exception as exc:
                falhas.append(id_alvo)
                rows.append(
                    {
                        "ID_Alvo": id_alvo,
                        "Territorio": territorio,
                        "Deteccao_Visual": "ERRO",
                        "Classificacao": "[ERRO DE PROCESSAMENTO]",
                        "Descricao": str(exc),
                        "Acao_Tatica": "REQUER ANALISE HUMANA",
                    }
                )
                print(f"[FALHA] {id_alvo}: {exc}")

    headers = ["ID_Alvo", "Territorio", "Deteccao_Visual", "Classificacao", "Descricao", "Acao_Tatica"]
    table_rows = [[row[h] for h in headers] for row in rows]

    print("\n" + "=" * 100)
    print("RELATORIO DE AUDITORIA TATICA - CAMADA 2 (GEOFENCING)")
    print("=" * 100)
    print_ascii_table(headers, table_rows)

    with open(OUTPUT_CSV_PATH, "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    alertas_vermelhos = sum(1 for r in rows if r["Classificacao"] == "[ALERTA VERMELHO]")
    anomalias = sum(1 for r in rows if r["Classificacao"] == "[ANOMALIA DE INFERENCIA]")

    print("\n" + "=" * 100)
    print("RESUMO EXECUTIVO")
    print("=" * 100)
    print(f"Alvos processados          : {processados}/{len(rows)} (falhas: {falhas})")
    print(f"[ALERTA VERMELHO] (P ativas): {alertas_vermelhos}")
    print(f"[ANOMALIA DE INFERENCIA]    : {anomalias}")
    print(f"Relatorio CSV salvo em      : {OUTPUT_CSV_PATH}")
    print("=" * 100)


if __name__ == "__main__":
    main()
