"""
Sprint Final LEAN - GEOINT
Compilacao do artigo final em Word (.docx) a partir do texto em Markdown e
da tabela de auditoria tatica da Camada 2, com diagramacao editorial limpa
para caber no limite de 5 paginas do formato de Artigo Curto SBC.

Estrategia editorial (apos feedback de que a compactacao anterior distorcia
imagens ao forcar largura+altura):
  - Apenas 1 figura no documento inteiro (Figura 1, recorte OBB), inserida
    ao final da Subsecao 2.1, com LARGURA fixa e ALTURA proporcional (sem
    distorcao). Figuras 2 e 3 foram removidas: seus dados quantitativos
    (curvas de treino, matriz de confusao) ja estao descritos em texto na
    Secao 3.
  - Tabela da Camada 2 com fonte 10pt, espacamento simples, padding de
    celula limpo e larguras de coluna proporcionais ao conteudo.
  - Corpo do texto com espacamento 1.15, recuo de primeira linha de 1.25cm.

Regras de formatacao:
  - Margens de 2.5cm em todos os lados.
  - Fonte padrao: Times New Roman, 12pt, recuo de primeira linha de 1.25cm
    para paragrafos normais.
  - Titulos principais (# ): negrito, 14pt, sem recuo.
  - Subtitulos (## ): negrito, 12pt, sem recuo.
  - Itens de lista (- ): bullet point.
  - Tag [INSERIR_TABELA_AQUI]: substituida por tabela estilizada gerada a
    partir de relatorio_final_camada2.csv.
"""

import os

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARKDOWN_PATH = os.path.join(BASE_DIR, "4_outputs", "paper", "texto_completo_artigo.md")
CSV_PATH = os.path.join(BASE_DIR, "4_outputs", "relatorio_final_camada2.csv")
FIGURAS_DIR = os.path.join(BASE_DIR, "4_outputs", "figuras_artigo")
RAW_TILES_DIR = os.path.join(BASE_DIR, "1_dataset", "raw_tiles")
OUTPUT_DOCX_PATH = os.path.join(BASE_DIR, "4_outputs", "paper", "manuscrito_LEAN_5PAG.docx")

FONT_NAME = "Times New Roman"
FONT_SIZE_BODY = Pt(12)
FONT_SIZE_H1 = Pt(14)
FONT_SIZE_H2 = Pt(12)
FONT_SIZE_CAPTION = Pt(10)
FONT_SIZE_TABLE = Pt(10)
FIRST_LINE_INDENT = Cm(1.25)
MARGIN = Cm(2.5)

# Apenas largura fixa; altura NAO e forcada, para nao distorcer a imagem.
FIGURE_WIDTH = Inches(5.5)

# Espacamento compacto do corpo do texto.
BODY_LINE_SPACING = 1.15
BODY_SPACE_AFTER = Pt(3)
BODY_SPACE_BEFORE = Pt(0)
HEADING_1_SPACE_BEFORE = Pt(8)
HEADING_1_SPACE_AFTER = Pt(4)
HEADING_2_SPACE_BEFORE = Pt(6)
HEADING_2_SPACE_AFTER = Pt(3)

TABLE_AQUI_TAG = "[INSERIR_TABELA_AQUI]"
TABLE_COLUMNS = ["ID_Alvo", "Territorio", "Deteccao_Visual", "Classificacao", "Acao_Tatica"]
# Larguras proporcionais ao conteudo, somando ~16.5cm (area util da pagina).
TABLE_COLUMN_WIDTHS = [Cm(1.5), Cm(5.0), Cm(2.5), Cm(3.3), Cm(4.2)]
# Padding interno das celulas (dxa = 1/20 pt): compacto mas legivel.
TABLE_CELL_MARGIN_TOP_BOTTOM = 40   # ~2pt
TABLE_CELL_MARGIN_LEFT_RIGHT = 80   # ~4pt

FIGURA_1_ESPECIFICACAO = {
    "candidatos": ["val_batch0_pred.jpg", "val_batch0_labels.jpg"],
    "palavras_chave": ["val_batch", "pred", "labels"],
    "fallback_final": os.path.join(RAW_TILES_DIR, "P01_sat.jpg"),
    "legenda": (
        "Figura 1: Exemplo de recorte orbital 1024x1024 px processado pelo pipeline da "
        "Camada 1 com anotacao forense de caixas delimitadoras orientadas (OBB)."
    ),
}


def set_document_defaults(document):
    for section in document.sections:
        section.top_margin = MARGIN
        section.bottom_margin = MARGIN
        section.left_margin = MARGIN
        section.right_margin = MARGIN

    normal_style = document.styles["Normal"]
    normal_style.font.name = FONT_NAME
    normal_style.font.size = FONT_SIZE_BODY
    normal_style.paragraph_format.line_spacing = BODY_LINE_SPACING
    normal_style.paragraph_format.space_before = BODY_SPACE_BEFORE
    normal_style.paragraph_format.space_after = BODY_SPACE_AFTER

    rpr = normal_style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), FONT_NAME)


def add_heading_1(document, text):
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = None
    paragraph.paragraph_format.line_spacing = BODY_LINE_SPACING
    paragraph.paragraph_format.space_before = HEADING_1_SPACE_BEFORE
    paragraph.paragraph_format.space_after = HEADING_1_SPACE_AFTER
    run = paragraph.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = FONT_SIZE_H1
    run.font.bold = True
    return paragraph


def add_heading_2(document, text):
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = None
    paragraph.paragraph_format.line_spacing = BODY_LINE_SPACING
    paragraph.paragraph_format.space_before = HEADING_2_SPACE_BEFORE
    paragraph.paragraph_format.space_after = HEADING_2_SPACE_AFTER
    run = paragraph.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = FONT_SIZE_H2
    run.font.bold = True
    return paragraph


def add_body_paragraph(document, text):
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = FIRST_LINE_INDENT
    paragraph.paragraph_format.line_spacing = BODY_LINE_SPACING
    paragraph.paragraph_format.space_before = BODY_SPACE_BEFORE
    paragraph.paragraph_format.space_after = BODY_SPACE_AFTER
    run = paragraph.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = FONT_SIZE_BODY
    return paragraph


def find_figure(spec):
    """Resolve o caminho de uma figura: candidatos explicitos -> fallback por
    palavra-chave entre as imagens disponiveis em figuras_artigo/ -> fallback
    final (se definido) -> qualquer imagem disponivel restante."""
    for nome in spec["candidatos"]:
        caminho = os.path.join(FIGURAS_DIR, nome)
        if os.path.exists(caminho):
            return caminho, f"encontrado explicitamente: {nome}"

    disponiveis = []
    if os.path.isdir(FIGURAS_DIR):
        disponiveis = [f for f in os.listdir(FIGURAS_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    print(f"    [AVISO] Nenhum candidato explicito encontrado. Imagens disponiveis em {FIGURAS_DIR}: {disponiveis}")

    for palavra in spec["palavras_chave"]:
        for fname in disponiveis:
            if palavra.lower() in fname.lower():
                return os.path.join(FIGURAS_DIR, fname), f"fallback por palavra-chave '{palavra}': {fname}"

    if spec["fallback_final"] and os.path.exists(spec["fallback_final"]):
        return spec["fallback_final"], f"fallback final: {spec['fallback_final']}"

    if disponiveis:
        return os.path.join(FIGURAS_DIR, disponiveis[0]), f"fallback generico (primeira imagem disponivel): {disponiveis[0]}"

    return None, "nenhuma imagem disponivel"


def add_figure(document, image_path, caption_text):
    image_paragraph = document.add_paragraph()
    image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_paragraph.paragraph_format.space_before = Pt(2)
    image_paragraph.paragraph_format.space_after = Pt(2)
    run = image_paragraph.add_run()
    # Apenas largura fixa: a altura e calculada proporcionalmente pelo
    # python-docx a partir das dimensoes originais da imagem, sem distorcao.
    run.add_picture(image_path, width=FIGURE_WIDTH)

    caption_paragraph = document.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph.paragraph_format.first_line_indent = None
    caption_paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    caption_paragraph.paragraph_format.space_before = Pt(0)
    caption_paragraph.paragraph_format.space_after = BODY_SPACE_AFTER
    caption_run = caption_paragraph.add_run(caption_text)
    caption_run.font.name = FONT_NAME
    caption_run.font.size = FONT_SIZE_CAPTION
    caption_run.font.italic = True


def insert_figura_1(document):
    caminho, origem = find_figure(FIGURA_1_ESPECIFICACAO)

    if caminho is None:
        print(f"    [ERRO] figura_1: {origem} -> figura NAO inserida.")
        return False

    add_figure(document, caminho, FIGURA_1_ESPECIFICACAO["legenda"])
    print(f"    [OK] figura_1 inserida ({origem}) -> {caminho}")
    return True


def add_bullet_item(document, text):
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.first_line_indent = None
    paragraph.paragraph_format.line_spacing = BODY_LINE_SPACING
    paragraph.paragraph_format.space_before = BODY_SPACE_BEFORE
    paragraph.paragraph_format.space_after = BODY_SPACE_AFTER
    run = paragraph.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = FONT_SIZE_BODY
    return paragraph


def set_cell_margins(cell, top, bottom, left, right):
    """Define o padding interno (dxa) de uma celula via w:tcMar (sem API
    de alto nivel equivalente no python-docx)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)

    for tag, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    set_cell_margins(
        cell,
        top=TABLE_CELL_MARGIN_TOP_BOTTOM,
        bottom=TABLE_CELL_MARGIN_TOP_BOTTOM,
        left=TABLE_CELL_MARGIN_LEFT_RIGHT,
        right=TABLE_CELL_MARGIN_LEFT_RIGHT,
    )
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.font.name = FONT_NAME
    run.font.size = FONT_SIZE_TABLE
    run.font.bold = bold


def insert_tactical_table(document):
    dataframe = pd.read_csv(CSV_PATH)
    dataframe = dataframe[TABLE_COLUMNS]

    table = document.add_table(rows=1, cols=len(TABLE_COLUMNS))
    table.style = "Table Grid"
    # Layout fixo: impede que o Word recalcule as larguras por conteudo,
    # garantindo que a soma das colunas caiba na area util da pagina (~16.5cm).
    table.autofit = False

    header_cells = table.rows[0].cells
    for idx, column_name in enumerate(TABLE_COLUMNS):
        set_cell_text(header_cells[idx], column_name, bold=True)

    for _, row in dataframe.iterrows():
        cells = table.add_row().cells
        for idx, column_name in enumerate(TABLE_COLUMNS):
            set_cell_text(cells[idx], str(row[column_name]))

    for column, width in zip(table.columns, TABLE_COLUMN_WIDTHS):
        column.width = width
    for row in table.rows:
        for idx, width in enumerate(TABLE_COLUMN_WIDTHS):
            row.cells[idx].width = width

    return len(dataframe)


def build_document():
    if not os.path.isfile(MARKDOWN_PATH):
        raise FileNotFoundError(f"Markdown do artigo nao encontrado: {MARKDOWN_PATH}")
    if not os.path.isfile(CSV_PATH):
        raise FileNotFoundError(f"CSV da Camada 2 nao encontrado: {CSV_PATH}")

    document = Document()
    set_document_defaults(document)

    with open(MARKDOWN_PATH, "r", encoding="utf-8") as md_file:
        lines = md_file.readlines()

    linhas_processadas = {
        "h1": 0, "h2": 0, "bullets": 0, "paragrafos": 0, "tabela_inserida": False,
        "figura_1": False,
    }

    # figura_1 e a UNICA figura do documento: ancorada ao fim da subsecao
    # "2.1" (disparada ao entrar em qualquer heading seguinte).
    pending_figura_1 = False

    for raw_line in lines:
        line = raw_line.rstrip("\n").strip()

        if not line:
            continue

        if line == TABLE_AQUI_TAG:
            total_linhas_tabela = insert_tactical_table(document)
            linhas_processadas["tabela_inserida"] = True
            print(f"[OK] Tabela tatica inserida com {total_linhas_tabela} linhas de dados.")
            continue

        if line.startswith("## "):
            if pending_figura_1:
                print("[FIGURA] Inserindo Figura 1 (recorte OBB) ao final da Subsecao 2.1...")
                linhas_processadas["figura_1"] = insert_figura_1(document)
                pending_figura_1 = False

            heading_text = line[3:].strip()
            add_heading_2(document, heading_text)
            linhas_processadas["h2"] += 1

            if heading_text.startswith("2.1"):
                pending_figura_1 = True

        elif line.startswith("# "):
            if pending_figura_1:
                print("[FIGURA] Inserindo Figura 1 (recorte OBB) ao final da Subsecao 2.1...")
                linhas_processadas["figura_1"] = insert_figura_1(document)
                pending_figura_1 = False

            heading_text = line[2:].strip()
            add_heading_1(document, heading_text)
            linhas_processadas["h1"] += 1

        elif line.startswith("- "):
            add_bullet_item(document, line[2:].strip())
            linhas_processadas["bullets"] += 1

        else:
            add_body_paragraph(document, line)
            linhas_processadas["paragrafos"] += 1

    # Salvaguarda: se a Figura 1 nunca foi disparada (ex: documento termina
    # dentro da subsecao 2.1), insere ao final do processamento.
    if pending_figura_1:
        linhas_processadas["figura_1"] = insert_figura_1(document)

    document.save(OUTPUT_DOCX_PATH)
    return linhas_processadas


def main():
    print("=" * 60)
    print("SPRINT FINAL - COMPILACAO DO MANUSCRITO (.docx)")
    print("=" * 60)

    try:
        stats = build_document()
    except Exception as exc:
        print(f"[ERRO] Falha na geracao do documento: {exc}")
        return

    print("\n" + "=" * 60)
    print("RELATORIO FINAL - COMPILACAO DOCX")
    print("=" * 60)
    print(f"Titulos principais (H1) : {stats['h1']}")
    print(f"Subtitulos (H2)         : {stats['h2']}")
    print(f"Itens de lista          : {stats['bullets']}")
    print(f"Paragrafos normais      : {stats['paragrafos']}")
    print(f"Tabela tatica inserida  : {'SIM' if stats['tabela_inserida'] else 'NAO'}")
    print(f"Figura 1 inserida       : {'SIM' if stats['figura_1'] else 'NAO'} (unica figura do documento)")
    print(f"Arquivo gerado          : {OUTPUT_DOCX_PATH}")
    print(f"Existe no disco?        : {os.path.isfile(OUTPUT_DOCX_PATH)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
