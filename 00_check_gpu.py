import sys
import torch
import ultralytics
from ultralytics import YOLO

print("=" * 60)
print("DIAGNÓSTICO TÁTICO DE HARDWARE - OPERAÇÃO GEOINT")
print("=" * 60)

# 1. Verifica Versão do Python e Ultralytics
print(f"[-] Python Versão: {sys.version.split()[0]}")
print(f"[-] Ultralytics Versão: {ultralytics.__version__}")

# 2. Auditoria de GPU e CUDA
cuda_available = torch.cuda.is_available()
print(f"\n[-] Aceleração GPU (CUDA) Ativa?: {'SIM (AFIRMATIVO)' if cuda_available else 'NÃO (FALHA - RODANDO EM CPU)'}")

if cuda_available:
    device_count = torch.cuda.device_count()
    device_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[-] Dispositivo Detectado: {device_name}")
    print(f"[-] VRAM Total Disponível: {vram_gb:.2f} GB")

    # Alerta Tático sobre o batch size para a RTX 3050
    if vram_gb < 5.0:
        print("\n[!] ALERTA TÁTICO DE VRAM: Memória <= 4GB. Usar batch_size=8 no treino para evitar OOM.")
    else:
        print("\n[!] DIRETRIZ DE VRAM: Memória suficiente para batch_size=16 no treino OBB.")
else:
    print("\n[X] ERRO CRÍTICO: PyTorch não encontrou a GPU NVIDIA. Reinstale o torch com CUDA 12.1.")

# 3. Teste de Carga da Arquitetura OBB
print("\n[-] Testando inicialização do modelo YOLOv8-OBB (Oriented Bounding Box)...")
try:
    model = YOLO("yolov8n-obb.pt") # Baixa o peso Nano só para testar a rede
    print("[+] SUCESSO: Arquitetura OBB instanciada sem erros e pronta para combate!")
except Exception as e:
    print(f"[X] ERRO AO CARREGAR MODELO: {e}")

print("=" * 60)
print("STATUS: AMBIENTE PRONTO PARA O SPRINT DE INGESTÃO ORBITAL.")
print("=" * 60)
