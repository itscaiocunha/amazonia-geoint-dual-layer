"""
Sprint 2 - GEOINT
Download e stitching de tiles de satelite (Google Satellite) para cada
alvo listado em 1_dataset/alvos.csv.

Para cada alvo:
  0. Limpa o cache local (.jpg/.png) em 1_dataset/raw_tiles/ antes de baixar.
  1. Converte Lat/Lon (EPSG:4326) para tile X/Y no padrao Web Mercator (zoom 15).
  2. Baixa uma grade 4x4 de tiles centrada no alvo (dx/dy de -2 a +1).
  3. Costura os 16 tiles em uma imagem composta 1024x1024.
  4. Salva em 1_dataset/raw_tiles/{ID_Alvo}_sat.jpg
"""

import csv
import math
import os
import time

import requests
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "1_dataset", "alvos.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "1_dataset", "raw_tiles")

ZOOM = 15
TILE_SIZE = 256
GRID = 4  # grade 4x4 -> imagem final 1024x1024
TILE_URL = "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
CACHE_EXTENSIONS = (".jpg", ".jpeg", ".png")
REQUEST_TIMEOUT = 15
MAX_RETRIES = 3


def parse_decimal_coord(raw_value):
    """
    Corrige coordenadas exportadas com o ponto decimal tratado como
    separador de milhar (ex: "2.354.653" -> 2.354653).
    """
    raw_value = raw_value.strip()
    sign = ""
    if raw_value.startswith("-"):
        sign = "-"
        raw_value = raw_value[1:]

    parts = raw_value.split(".")
    integer_part = parts[0]
    decimal_part = "".join(parts[1:])

    if decimal_part:
        return float(f"{sign}{integer_part}.{decimal_part}")
    return float(f"{sign}{integer_part}")


def clear_raw_tiles_cache(output_dir):
    """Remove todos os .jpg/.png existentes para evitar leitura de cache de SSD."""
    removidos = 0
    if not os.path.isdir(output_dir):
        return removidos

    for filename in os.listdir(output_dir):
        if filename.lower().endswith(CACHE_EXTENSIONS):
            try:
                os.remove(os.path.join(output_dir, filename))
                removidos += 1
            except OSError as exc:
                print(f"    [AVISO] Falha ao remover {filename}: {exc}")

    return removidos


def latlon_to_tile(lat, lon, zoom):
    """Converte Lat/Lon (graus decimais) para Tile X/Y (Web Mercator / EPSG:3857)."""
    lat_rad = math.radians(lat)
    n = 2 ** zoom
    x_tile = int((lon + 180.0) / 360.0 * n)
    y_tile = int(
        (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi)
        / 2.0
        * n
    )
    return x_tile, y_tile


def download_tile(x_tile, y_tile, zoom):
    """Baixa um unico tile, com tentativas em caso de erro de rede."""
    url = TILE_URL.format(z=zoom, y=y_tile, x=x_tile)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            return Image.open(__import__("io").BytesIO(response.content)).convert("RGB")
        except Exception as exc:
            if attempt == MAX_RETRIES:
                print(f"    [AVISO] Falha ao baixar tile ({x_tile},{y_tile}) apos {MAX_RETRIES} tentativas: {exc}")
                return None
            time.sleep(0.5 * attempt)


def build_composite_image(x_center, y_center, zoom):
    """Baixa a grade GRIDxGRID de tiles e costura em uma imagem composta."""
    composite = Image.new("RGB", (TILE_SIZE * GRID, TILE_SIZE * GRID), color=(0, 0, 0))
    before = GRID // 2  # quantos tiles antes do centro (ex: 2 para grade 4x4 -> -2..+1)
    after = GRID - before
    tiles_ok = 0

    for row, dy in enumerate(range(-before, after)):
        for col, dx in enumerate(range(-before, after)):
            tile_img = download_tile(x_center + dx, y_center + dy, zoom)
            if tile_img is not None:
                tiles_ok += 1
            else:
                tile_img = Image.new("RGB", (TILE_SIZE, TILE_SIZE), color=(40, 40, 40))
            composite.paste(tile_img, (col * TILE_SIZE, row * TILE_SIZE))

    return composite, tiles_ok


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.isfile(CSV_PATH):
        print(f"[ERRO] Arquivo de alvos nao encontrado: {CSV_PATH}")
        return

    removidos = clear_raw_tiles_cache(OUTPUT_DIR)
    print(f"[CACHE] {removidos} arquivo(s) .jpg/.png removido(s) de {OUTPUT_DIR} antes da nova ingestao.")

    total_alvos = 0
    sucesso = 0
    falhas = []

    with open(CSV_PATH, "r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            total_alvos += 1
            alvo_id = row.get("ID_Alvo", "SEM_ID").strip()
            print(f"[{total_alvos}] Processando alvo {alvo_id}...")

            try:
                lat = parse_decimal_coord(row["Latitude"])
                lon = parse_decimal_coord(row["Longitude"])

                x_tile, y_tile = latlon_to_tile(lat, lon, ZOOM)
                print(f"    Lat/Lon: ({lat:.6f}, {lon:.6f}) -> Tile central (z={ZOOM}): x={x_tile}, y={y_tile}")

                composite, tiles_ok = build_composite_image(x_tile, y_tile, ZOOM)

                total_tiles = GRID * GRID
                if tiles_ok == 0:
                    raise RuntimeError(f"Nenhum dos {total_tiles} tiles pode ser baixado (falha total de rede).")

                output_path = os.path.join(OUTPUT_DIR, f"{alvo_id}_sat.jpg")
                composite.save(output_path, "JPEG", quality=95)

                print(f"    [OK] {tiles_ok}/{total_tiles} tiles baixados -> salvo em {output_path}")
                sucesso += 1

            except Exception as exc:
                print(f"    [FALHA] Alvo {alvo_id}: {exc}")
                falhas.append(alvo_id)

    print("\n" + "=" * 60)
    print("RELATORIO FINAL - SPRINT 2 (Download e Stitching de Tiles)")
    print("=" * 60)
    print(f"Total de alvos no CSV : {total_alvos}")
    print(f"Recortes gerados OK   : {sucesso}")
    print(f"Falhas                : {len(falhas)}")
    if falhas:
        print(f"IDs com falha         : {', '.join(falhas)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
