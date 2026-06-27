"""
Sprint 3.1 - GEOINT
Ferramenta forense de anotacao manual OBB (Oriented Bounding Box) para
pistas de pouso clandestinas, usando OpenCV.

Fluxo:
  - Alvos 'N' (Hard Negative)      -> label .txt vazio, sem anotacao visual.
  - Alvos 'P' (Pista) e 'O' (Oficial) -> janela interativa para marcar os
    4 cantos da pista, na ordem de clique do usuario.

Controles na janela de anotacao:
  Botao esquerdo do mouse -> marca um canto (max. 4 pontos)
  [R]  -> reseta os pontos da imagem atual
  [S]  -> salva o label e avanca para a proxima imagem (exige 4 pontos)
  [E]  -> marca a imagem atual como vazia/Hard Negative e avanca (0 pontos)
  [Q] / [ESC] -> encerra a ferramenta

O loop principal e resumable: se o .txt do alvo ja existir em
1_dataset/yolo_format/labels/train/, a imagem e pulada (nao reabre no OpenCV).
"""

import os
import shutil

import cv2
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "1_dataset", "alvos.csv")
RAW_TILES_DIR = os.path.join(BASE_DIR, "1_dataset", "raw_tiles")
IMAGES_OUT_DIR = os.path.join(BASE_DIR, "1_dataset", "yolo_format", "images", "train")
LABELS_OUT_DIR = os.path.join(BASE_DIR, "1_dataset", "yolo_format", "labels", "train")

CLASS_ID_PISTA = 0
POINT_COLOR = (0, 0, 255)
LINE_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)


def create_empty_label(id_alvo):
    label_path = os.path.join(LABELS_OUT_DIR, f"{id_alvo}_sat.txt")
    open(label_path, "w").close()
    return label_path


def annotate_image(image_path, window_title):
    """Abre janela interativa e retorna lista de 4 pontos (x, y) em pixels,
    'EMPTY' se marcado como vazio/Hard Negative (tecla E), 'QUIT' se o
    usuario encerrar a ferramenta, ou None se a imagem falhar."""
    img = cv2.imread(image_path)
    if img is None:
        return None

    clone = img.copy()
    points = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(window_title)
    cv2.setMouseCallback(window_title, mouse_callback)

    while True:
        display = clone.copy()

        for idx, point in enumerate(points):
            cv2.circle(display, point, 4, POINT_COLOR, -1)
            cv2.putText(display, str(idx + 1), (point[0] + 6, point[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        for idx in range(len(points) - 1):
            cv2.line(display, points[idx], points[idx + 1], LINE_COLOR, 2)
        if len(points) == 4:
            cv2.line(display, points[3], points[0], LINE_COLOR, 2)

        cv2.putText(display, "Clique nos 4 cantos da pista, em ordem",
                    (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)
        cv2.putText(display, "[R] Resetar  [S] Salvar/Proximo  [E] Vazio/Hard Negative  [Q]/[ESC] Sair",
                    (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)
        cv2.putText(display, f"Pontos marcados: {len(points)}/4",
                    (10, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow(window_title, display)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("r"), ord("R")):
            points.clear()
        elif key in (ord("s"), ord("S")):
            if len(points) == 4:
                cv2.destroyWindow(window_title)
                return points
            print("    [AVISO] Marque exatamente os 4 cantos antes de salvar (tecla S).")
        elif key in (ord("e"), ord("E")):
            cv2.destroyWindow(window_title)
            return "EMPTY"
        elif key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(window_title)
            return "QUIT"


def save_obb_label(id_alvo, points, img_width, img_height):
    normalized = []
    for x, y in points:
        normalized.append(x / img_width)
        normalized.append(y / img_height)

    line = f"{CLASS_ID_PISTA} " + " ".join(f"{v:.6f}" for v in normalized)
    label_path = os.path.join(LABELS_OUT_DIR, f"{id_alvo}_sat.txt")
    with open(label_path, "w") as label_file:
        label_file.write(line + "\n")
    return label_path


def main():
    os.makedirs(IMAGES_OUT_DIR, exist_ok=True)
    os.makedirs(LABELS_OUT_DIR, exist_ok=True)

    if not os.path.isfile(CSV_PATH):
        print(f"[ERRO] Arquivo de alvos nao encontrado: {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)

    negativos = 0
    anotados = 0
    vazios_manuais = 0
    ja_anotados = 0
    ignorados = 0

    print("=" * 60)
    print("FERRAMENTA DE ANOTACAO FORENSE OBB - SPRINT 3.1")
    print("=" * 60)
    print("Pode comecar a clicar nas imagens que vao abrir a seguir.")
    print("Controles: [R] resetar | [S] salvar/avancar | [E] vazio/Hard Negative | [Q]/[ESC] sair")
    print("=" * 60)

    for _, row in df.iterrows():
        id_alvo = str(row["ID_Alvo"]).strip()
        label_path = os.path.join(LABELS_OUT_DIR, f"{id_alvo}_sat.txt")

        if os.path.isfile(label_path):
            ja_anotados += 1
            print(f"[{id_alvo}] Label ja existe em labels/train/ -> pulando (resumable).")
            continue

        if id_alvo.startswith("N"):
            create_empty_label(id_alvo)
            negativos += 1
            print(f"[{id_alvo}] Hard Negative -> label vazio gerado (sem anotacao visual).")
            continue

        image_filename = f"{id_alvo}_sat.jpg"
        src_image_path = os.path.join(RAW_TILES_DIR, image_filename)

        if not os.path.isfile(src_image_path):
            print(f"[{id_alvo}] [AVISO] Imagem nao encontrada em raw_tiles/: {image_filename} -> pulando.")
            ignorados += 1
            continue

        dst_image_path = os.path.join(IMAGES_OUT_DIR, image_filename)
        try:
            shutil.copy2(src_image_path, dst_image_path)
        except Exception as exc:
            print(f"[{id_alvo}] [AVISO] Falha ao copiar imagem para images/train: {exc}")

        print(f"[{id_alvo}] Abrindo janela de anotacao para {image_filename} ...")
        result = annotate_image(src_image_path, window_title=f"Anotacao OBB - {id_alvo}")

        if result == "QUIT":
            print(f"[{id_alvo}] Anotacao interrompida pelo usuario. Encerrando ferramenta.")
            break
        if result is None:
            print(f"[{id_alvo}] [AVISO] Falha ao carregar imagem para anotacao -> pulando.")
            ignorados += 1
            continue
        if result == "EMPTY":
            create_empty_label(id_alvo)
            vazios_manuais += 1
            print(f"[{id_alvo}] [OK] Marcado como vazio/Hard Negative (tecla E) -> label vazio salvo em {label_path}")
            continue

        img = cv2.imread(src_image_path)
        height, width = img.shape[0], img.shape[1]
        label_path = save_obb_label(id_alvo, result, width, height)
        anotados += 1
        print(f"[{id_alvo}] [OK] Label OBB salvo em {label_path}")

    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print("RELATORIO FINAL - SPRINT 3.1 (Anotacao OBB)")
    print("=" * 60)
    print(f"Hard Negatives (labels vazios) : {negativos}")
    print(f"Pistas anotadas (P/O)          : {anotados}")
    print(f"Marcados vazios manualmente [E]: {vazios_manuais}")
    print(f"Ja anotados (pulados/resumable): {ja_anotados}")
    print(f"Ignorados/pulados              : {ignorados}")
    print("=" * 60)


if __name__ == "__main__":
    main()
