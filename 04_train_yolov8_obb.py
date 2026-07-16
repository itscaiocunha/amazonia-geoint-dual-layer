"""
Sprint 5 - GEOINT
Treinamento YOLOv8-OBB (Oriented Bounding Box) para deteccao de pistas de
pouso clandestinas, otimizado para GPU local NVIDIA RTX 3050 (6 GB VRAM).

Fluxo:
  1. Verifica CUDA disponivel (aborta se nao houver GPU).
  2. Instancia YOLOv8s-OBB (baixa o peso pre-treinado automaticamente).
  3. Treina com batch=16 / workers=2; se faltar VRAM (OOM), cai para
     batch=8 / workers=0 automaticamente.
  4. Roda model.val() com o melhor peso e imprime mAP50 e mAP50-95.
"""

import os
import sys

import torch
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_YAML = os.path.join(BASE_DIR, "1_dataset", "yolo_augmented", "data.yaml")
PROJECT_DIR = os.path.join(BASE_DIR, "3_models")
RUN_NAME = "run_rtx3050"

MODEL_WEIGHTS = "yolov8s-obb.pt"

BASE_TRAIN_KWARGS = dict(
    data=DATA_YAML,
    epochs=50,
    imgsz=640,
    device=0,
    project=PROJECT_DIR,
    name=RUN_NAME,
    exist_ok=True,
    patience=15,
)

PRIMARY_KWARGS = dict(batch=16, workers=2)
FALLBACK_KWARGS = dict(batch=8, workers=0)


def check_cuda():
    if not torch.cuda.is_available():
        print("[ERRO] CUDA nao disponivel nesta maquina. Treinamento em CPU nao e viavel para este projeto.")
        print("       Verifique o driver NVIDIA e a instalacao do PyTorch com suporte CUDA 12.1.")
        sys.exit(1)

    print(f"[OK] CUDA disponivel -> GPU detectada: {torch.cuda.get_device_name(0)}")


def run_training():
    model = YOLO(MODEL_WEIGHTS)

    try:
        print(f"[TREINO] Tentando batch={PRIMARY_KWARGS['batch']}, workers={PRIMARY_KWARGS['workers']} ...")
        model.train(**BASE_TRAIN_KWARGS, **PRIMARY_KWARGS)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() or "cuda" in str(exc).lower():
            print("\n[AVISO] RuntimeError de memoria (OOM) detectado na GPU RTX 3050 (6GB VRAM).")
            print(f"[FALLBACK] Reduzindo para batch={FALLBACK_KWARGS['batch']}, workers={FALLBACK_KWARGS['workers']} e tentando novamente...\n")

            torch.cuda.empty_cache()
            model = YOLO(MODEL_WEIGHTS)
            model.train(**BASE_TRAIN_KWARGS, **FALLBACK_KWARGS)
        else:
            raise

    return model


def main():
    print("=" * 60)
    print("SPRINT 5 - TREINAMENTO YOLOv8s-OBB (RTX 3050)")
    print("=" * 60)

    check_cuda()

    print(f"[OK] Modelo base: {MODEL_WEIGHTS} (download automatico se necessario)")
    print(f"[OK] Dataset: {DATA_YAML}")

    model = run_training()

    best_weights_path = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")

    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUIDO")
    print("=" * 60)
    print(f"Pesos salvos em: {best_weights_path}")

    if not os.path.isfile(best_weights_path):
        print(f"[AVISO] Arquivo de pesos esperado nao encontrado em {best_weights_path}.")
        return

    print("\n[VALIDACAO] Carregando best.pt para validacao rapida...")
    best_model = YOLO(best_weights_path)
    metrics = best_model.val(data=DATA_YAML)

    map50 = metrics.box.map50
    map50_95 = metrics.box.map

    print("\n" + "=" * 60)
    print("RELATORIO FINAL - SPRINT 5 (Metricas de Validacao)")
    print("=" * 60)
    print(f"mAP50    : {map50:.4f}")
    print(f"mAP50-95 : {map50_95:.4f}")
    print(f"Pesos    : {best_weights_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
