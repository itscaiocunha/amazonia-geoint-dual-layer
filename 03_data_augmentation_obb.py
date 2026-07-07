"""
Sprint 4 - GEOINT
Data Augmentation offline para YOLOv8-OBB com prevencao estrita de
vazamento de dados (Data Leakage) via Group-Based Split.

Regra de ouro: a divisao Treino/Validacao e feita por ID_Alvo (grupo).
Um alvo que vai para VALIDACAO nunca gera variacoes sinteticas nem aparece
em TREINO - apenas sua imagem/label originais sao copiados para /val.
Somente alvos de TREINO recebem as 15 variacoes de augmentation.

Fontes:
  - Labels originais : 1_dataset/yolo_format/labels/train/{ID}_sat.txt (17 IDs)
  - Imagens (P/O)     : 1_dataset/yolo_format/images/train/{ID}_sat.jpg (14 IDs)
  - Imagens (N)       : fallback em 1_dataset/raw_tiles/{ID}_sat.jpg (Hard Negatives
                        nao foram copiados para images/train no Sprint 3.1)

Saida: 1_dataset/yolo_augmented/{images,labels}/{train,val}/ + data.yaml
"""

import os
import random
import shutil

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_IMAGES_TRAIN = os.path.join(BASE_DIR, "1_dataset", "yolo_format", "images", "train")
SRC_LABELS_TRAIN = os.path.join(BASE_DIR, "1_dataset", "yolo_format", "labels", "train")
RAW_TILES_DIR = os.path.join(BASE_DIR, "1_dataset", "raw_tiles")

OUT_ROOT = os.path.join(BASE_DIR, "1_dataset", "yolo_augmented")
OUT_IMAGES_TRAIN = os.path.join(OUT_ROOT, "images", "train")
OUT_IMAGES_VAL = os.path.join(OUT_ROOT, "images", "val")
OUT_LABELS_TRAIN = os.path.join(OUT_ROOT, "labels", "train")
OUT_LABELS_VAL = os.path.join(OUT_ROOT, "labels", "val")
DATA_YAML_PATH = os.path.join(OUT_ROOT, "data.yaml")

RANDOM_SEED = 42
VAL_SIZE = 4  # 4/17 ~= 20% (13 treino / 4 validacao, conforme especificado)

# 15 variacoes sinteticas: rotacoes exatas (90/180/270), espelhamento (H/V)
# e ajustes de brilho/contraste (alpha=ganho de contraste, beta=brilho), puros
# e combinados entre si para maximizar a diversidade geometrica e fotometrica.
AUG_VARIANTS = [
    {"name": "rot90", "rotate": 90, "flip": None, "alpha": 1.0, "beta": 0},
    {"name": "rot180", "rotate": 180, "flip": None, "alpha": 1.0, "beta": 0},
    {"name": "rot270", "rotate": 270, "flip": None, "alpha": 1.0, "beta": 0},
    {"name": "flipH", "rotate": None, "flip": "h", "alpha": 1.0, "beta": 0},
    {"name": "flipV", "rotate": None, "flip": "v", "alpha": 1.0, "beta": 0},
    {"name": "bright", "rotate": None, "flip": None, "alpha": 1.15, "beta": 25},
    {"name": "dark", "rotate": None, "flip": None, "alpha": 0.85, "beta": -25},
    {"name": "high_contrast", "rotate": None, "flip": None, "alpha": 1.3, "beta": 0},
    {"name": "low_contrast", "rotate": None, "flip": None, "alpha": 0.75, "beta": 0},
    {"name": "rot90_bright", "rotate": 90, "flip": None, "alpha": 1.15, "beta": 20},
    {"name": "rot180_dark", "rotate": 180, "flip": None, "alpha": 0.85, "beta": -20},
    {"name": "rot270_contrast", "rotate": 270, "flip": None, "alpha": 1.2, "beta": 10},
    {"name": "flipH_dark", "rotate": None, "flip": "h", "alpha": 0.9, "beta": -15},
    {"name": "flipV_bright", "rotate": None, "flip": "v", "alpha": 1.1, "beta": 15},
    {"name": "rot90_flipH", "rotate": 90, "flip": "h", "alpha": 1.0, "beta": 0},
]

CLASS_ID_PISTA = 0


def resolve_image_path(id_alvo):
    """Resolve o caminho da imagem original: prioriza images/train (P/O),
    com fallback em raw_tiles (Hard Negatives 'N')."""
    candidate = os.path.join(SRC_IMAGES_TRAIN, f"{id_alvo}_sat.jpg")
    if os.path.isfile(candidate):
        return candidate

    fallback = os.path.join(RAW_TILES_DIR, f"{id_alvo}_sat.jpg")
    if os.path.isfile(fallback):
        return fallback

    return None


def load_obb_label(label_path):
    """Le um .txt YOLO-OBB e retorna lista de (class_id, pts) com pts (4,2) normalizados.
    Retorna lista vazia para Hard Negative (arquivo vazio)."""
    entries = []
    with open(label_path, "r") as label_file:
        for line in label_file:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            class_id = int(parts[0])
            coords = np.array(parts[1:], dtype=np.float64)
            pts = coords.reshape(-1, 2)
            entries.append((class_id, pts))
    return entries


def save_obb_label(label_path, entries):
    """Salva entries no formato YOLO-OBB. Se entries estiver vazia, salva .txt vazio."""
    with open(label_path, "w") as label_file:
        for class_id, pts in entries:
            flat = " ".join(f"{v:.6f}" for v in pts.flatten())
            label_file.write(f"{class_id} {flat}\n")


def rotate_points(pts, rotate):
    """Rotaciona pontos normalizados (imagem quadrada) via matriz de coordenadas."""
    if pts.size == 0 or rotate is None:
        return pts
    x, y = pts[:, 0], pts[:, 1]
    if rotate == 90:
        return np.stack([1.0 - y, x], axis=1)
    if rotate == 180:
        return np.stack([1.0 - x, 1.0 - y], axis=1)
    if rotate == 270:
        return np.stack([y, 1.0 - x], axis=1)
    return pts


def flip_points(pts, flip):
    if pts.size == 0 or flip is None:
        return pts
    x, y = pts[:, 0], pts[:, 1]
    if flip == "h":
        return np.stack([1.0 - x, y], axis=1)
    if flip == "v":
        return np.stack([x, 1.0 - y], axis=1)
    return pts


def apply_geometry_to_image(img, rotate, flip):
    result = img
    if rotate == 90:
        result = cv2.rotate(result, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == 180:
        result = cv2.rotate(result, cv2.ROTATE_180)
    elif rotate == 270:
        result = cv2.rotate(result, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if flip == "h":
        result = cv2.flip(result, 1)
    elif flip == "v":
        result = cv2.flip(result, 0)

    return result


def apply_geometry_to_entries(entries, rotate, flip):
    new_entries = []
    for class_id, pts in entries:
        new_pts = rotate_points(pts, rotate)
        new_pts = flip_points(new_pts, flip)
        new_pts = np.clip(new_pts, 0.0, 1.0)
        new_entries.append((class_id, new_pts))
    return new_entries


def prepare_clean_output_tree():
    if os.path.isdir(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)

    for directory in (OUT_IMAGES_TRAIN, OUT_IMAGES_VAL, OUT_LABELS_TRAIN, OUT_LABELS_VAL):
        os.makedirs(directory, exist_ok=True)


def build_group_split(all_ids):
    """Group-Based Split: 13 treino / 4 validacao, garantindo >=1 'N' e >=1 'O' na validacao."""
    random.seed(RANDOM_SEED)

    n_ids = sorted(i for i in all_ids if i.startswith("N"))
    o_ids = sorted(i for i in all_ids if i.startswith("O"))

    val_ids = [random.choice(n_ids), random.choice(o_ids)]
    remaining_pool = [i for i in all_ids if i not in val_ids]
    val_ids += random.sample(remaining_pool, VAL_SIZE - len(val_ids))

    val_ids = sorted(val_ids)
    train_ids = sorted(i for i in all_ids if i not in val_ids)
    return train_ids, val_ids


def process_val_id(id_alvo):
    src_image = resolve_image_path(id_alvo)
    src_label = os.path.join(SRC_LABELS_TRAIN, f"{id_alvo}_sat.txt")

    if src_image is None:
        raise FileNotFoundError(f"Imagem original nao encontrada para {id_alvo}")

    shutil.copy2(src_image, os.path.join(OUT_IMAGES_VAL, f"{id_alvo}_sat.jpg"))
    shutil.copy2(src_label, os.path.join(OUT_LABELS_VAL, f"{id_alvo}_sat.txt"))
    return 1


def process_train_id(id_alvo):
    src_image = resolve_image_path(id_alvo)
    src_label = os.path.join(SRC_LABELS_TRAIN, f"{id_alvo}_sat.txt")

    if src_image is None:
        raise FileNotFoundError(f"Imagem original nao encontrada para {id_alvo}")

    img = cv2.imread(src_image)
    if img is None:
        raise IOError(f"Falha ao ler imagem: {src_image}")

    base_entries = load_obb_label(src_label)
    gerados = 0

    # Copia a imagem original (sem transformacao) para o treino, alem das
    # 15 variacoes sinteticas -> 16 arquivos por alvo de treino.
    shutil.copy2(src_image, os.path.join(OUT_IMAGES_TRAIN, f"{id_alvo}_original_sat.jpg"))
    shutil.copy2(src_label, os.path.join(OUT_LABELS_TRAIN, f"{id_alvo}_original_sat.txt"))
    gerados += 1

    for variant in AUG_VARIANTS:
        aug_img = apply_geometry_to_image(img, variant["rotate"], variant["flip"])
        aug_img = cv2.convertScaleAbs(aug_img, alpha=variant["alpha"], beta=variant["beta"])
        aug_entries = apply_geometry_to_entries(base_entries, variant["rotate"], variant["flip"])

        out_name = f"{id_alvo}_{variant['name']}_sat"
        cv2.imwrite(os.path.join(OUT_IMAGES_TRAIN, f"{out_name}.jpg"), aug_img)
        save_obb_label(os.path.join(OUT_LABELS_TRAIN, f"{out_name}.txt"), aug_entries)
        gerados += 1

    return gerados


def write_data_yaml(train_ids, val_ids):
    content = (
        f"path: {OUT_ROOT.replace(os.sep, '/')}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"\n"
        f"names:\n"
        f"  0: pista_de_pouso\n"
        f"nc: 1\n"
    )
    with open(DATA_YAML_PATH, "w") as yaml_file:
        yaml_file.write(content)


def main():
    print("=" * 60)
    print("SPRINT 4 - DATA AUGMENTATION OFFLINE (YOLOv8-OBB)")
    print("=" * 60)

    if not os.path.isdir(SRC_LABELS_TRAIN):
        print(f"[ERRO] Diretorio de labels originais nao encontrado: {SRC_LABELS_TRAIN}")
        return

    prepare_clean_output_tree()
    print(f"[OK] Arvore de diretorios limpa criada em {OUT_ROOT}")

    all_ids = sorted(
        fname[: -len("_sat.txt")]
        for fname in os.listdir(SRC_LABELS_TRAIN)
        if fname.endswith("_sat.txt")
    )
    print(f"[OK] {len(all_ids)} alvos originais encontrados em labels/train/.")

    train_ids, val_ids = build_group_split(all_ids)
    print(f"[SPLIT] Treino ({len(train_ids)}): {train_ids}")
    print(f"[SPLIT] Validacao ({len(val_ids)}): {val_ids}")

    val_ok, val_falhas = 0, []
    for id_alvo in val_ids:
        try:
            process_val_id(id_alvo)
            val_ok += 1
            print(f"[VAL] {id_alvo}: copiado (sem augmentation) para images/val e labels/val.")
        except Exception as exc:
            val_falhas.append(id_alvo)
            print(f"[VAL] [FALHA] {id_alvo}: {exc}")

    train_ok, train_falhas, total_variacoes = 0, [], 0
    for id_alvo in train_ids:
        try:
            gerados = process_train_id(id_alvo)
            total_variacoes += gerados
            train_ok += 1
            print(f"[TRAIN] {id_alvo}: {gerados} arquivos gerados (1 original + 15 variacoes sinteticas).")
        except Exception as exc:
            train_falhas.append(id_alvo)
            print(f"[TRAIN] [FALHA] {id_alvo}: {exc}")

    write_data_yaml(train_ids, val_ids)
    print(f"[OK] data.yaml gerado em {DATA_YAML_PATH}")

    total_imgs_train = len(os.listdir(OUT_IMAGES_TRAIN))
    total_imgs_val = len(os.listdir(OUT_IMAGES_VAL))

    print("\n" + "=" * 60)
    print("RELATORIO FINAL - SPRINT 4 (Data Augmentation OBB)")
    print("=" * 60)
    print(f"Alvos de TREINO (grupos)     : {train_ok}/{len(train_ids)} (falhas: {train_falhas})")
    print(f"Alvos de VALIDACAO (grupos)  : {val_ok}/{len(val_ids)} (falhas: {val_falhas})")
    print(f"Variacoes sinteticas geradas : {total_variacoes}")
    print(f"Imagens em images/train/     : {total_imgs_train}")
    print(f"Imagens em images/val/       : {total_imgs_val}")
    print("=" * 60)


if __name__ == "__main__":
    main()
