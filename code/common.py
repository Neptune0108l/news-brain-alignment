"""Paths and literal-preserving reading of the author's submitted spreadsheets."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import gzip
import json
import math
import re
import numpy as np
from lxml import etree as E

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
DATA = (ROOT/CONFIG["paths"]["data"]).resolve()
SOURCE_DATA = (ROOT/CONFIG["paths"]["source_data"]).resolve()
OUTPUTS = (ROOT/CONFIG["paths"]["outputs"]).resolve()
S = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def data_path(root=None):
    return Path(root).resolve() if root else DATA


def output_path(root=None):
    path = Path(root).resolve() if root else OUTPUTS
    if path.is_relative_to(ROOT):
        raise ValueError("Analysis outputs must be outside the code directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def condition(value):
    value = str(value)
    normalized = {"A":"AO","S":"SH","T":"TH","article_only":"AO","shuffled":"SH",
            "shuffled_history":"SH","true_history":"TH"}.get(
                value, "SH" if value.startswith("shuffled_history_draw_") else value)
    if normalized not in {"AO", "SH", "TH", "baseline"}:
        raise ValueError("Unknown prompting condition: "+value)
    return normalized


def model_name(value):
    """Normalize documented local-model spelling aliases in memory, not in inputs."""
    return {"qwen2.5_7b":"qwen25_7b",
            "Qwen2.5-7B-Instruct":"qwen25_7b",
            "Qwen2.5-7B":"qwen25_7b",
            "DeepSeek-R1-8B":"deepseek_r1_8b",
            "DeepSeek-R1-Distill-Llama-8B":"deepseek_r1_8b"}.get(str(value),str(value))


def normalize_prompt(prompt):
    """Place the prediction position immediately after the manuscript's Label:."""
    prompt=prompt.rstrip()
    if not prompt.endswith("Label:"):
        raise ValueError("Prompt must end with the fixed Label: response prefix")
    return prompt


def read_workbook(path):
    result = {}
    with ZipFile(path) as archive:
        book = E.fromstring(archive.read("xl/workbook.xml"))
        rels = {r.get("Id"):r.get("Target") for r in E.fromstring(
            archive.read("xl/_rels/workbook.xml.rels"))}
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = ["".join(si.xpath(".//s:t/text()",namespaces=S))
                       for si in E.fromstring(archive.read("xl/sharedStrings.xml"))]
        for sheet in book.xpath("//s:sheet",namespaces=S):
            target = rels[sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")]
            member = target.lstrip("/") if target.startswith("/") else "xl/"+target
            root = E.fromstring(archive.read(member))
            records = []
            for row in root.xpath("//s:sheetData/s:row",namespaces=S):
                values = {}
                for cell in row:
                    address = re.sub(r"\d","",cell.get("r",""))
                    typ, v = cell.get("t"), cell.find("s:v",S)
                    if typ == "s":
                        value = strings[int(v.text)]
                    elif typ == "inlineStr":
                        value = "".join(cell.xpath(".//s:t/text()",namespaces=S))
                    elif typ == "b":
                        value = v is not None and v.text == "1"
                    elif v is None:
                        value = None
                    elif typ == "e":
                        raise ValueError(f"Spreadsheet error in {path.name}/{sheet.get('name')}/{cell.get('r')}")
                    else:
                        try:
                            value = float(v.text)
                        except (TypeError,ValueError):
                            value = v.text
                    values[address] = value
                if values:
                    records.append(values)
            header = records[0]
            result[sheet.get("name")] = [
                {str(name):row.get(col) for col,name in header.items()} for row in records[1:]]
    return result


def table_for(tables, *required):
    matches = [rows for rows in tables.values() if rows and all(key in rows[0] for key in required)]
    if len(matches) != 1:
        raise ValueError(f"Expected one sheet with {required}, found {len(matches)}")
    return matches[0]


def csv_write(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path,"wt",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def finite(values):
    return np.asarray([np.nan if v is None else float(v) for v in values],dtype=float)


def shared_args(description):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--source-data",type=Path,default=SOURCE_DATA,
                        help="External final submitted workbooks; separate from archived inputs.")
    parser.add_argument("--out",type=Path,default=OUTPUTS)
    return parser
