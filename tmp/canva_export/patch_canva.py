from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

source = Path(r"D:\Uni\tcc_pipeline_simple\tmp\canva_export\base.pptx")
target = Path(r"D:\Uni\tcc_pipeline_simple\tmp\canva_export\Defesa_TCC_AMI_Canva.pptx")
ns = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}
ET.register_namespace("a", ns["a"])
ET.register_namespace("p", ns["p"])

with zipfile.ZipFile(source, "r") as zin:
    slide_names = sorted(
        (n for n in zin.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
        key=lambda n: int(re.search(r"slide(\d+)", n).group(1)),
    )
    assert len(slide_names) == 25, f"Expected 25 slides, found {len(slide_names)}"
    matrix_root = ET.fromstring(zin.read("ppt/slides/slide11.xml"))
    matrix_text = [e.text or "" for e in matrix_root.findall(".//a:t", ns)]
    assert any("Correlação entre detectores" in t for t in matrix_text)

    changed = 0
    payloads: list[tuple[zipfile.ZipInfo, bytes]] = []
    for info in zin.infolist():
        data = zin.read(info.filename)
        match = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", info.filename)
        if match and int(match.group(1)) >= 12:
            slide_number = int(match.group(1))
            root = ET.fromstring(data)
            for shape in root.findall(".//p:sp", ns):
                text_nodes = shape.findall(".//a:t", ns)
                text = "".join(node.text or "" for node in text_nodes).strip()
                offset = shape.find("p:spPr/a:xfrm/a:off", ns)
                if text.isdigit() and offset is not None:
                    x = int(offset.attrib.get("x", "0"))
                    y = int(offset.attrib.get("y", "0"))
                    if x > 10_000_000 and y > 6_000_000:
                        text_nodes[0].text = str(slide_number)
                        changed += 1
            data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        payloads.append((info, data))

with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zout:
    for info, data in payloads:
        zout.writestr(info, data)

assert changed == 14, f"Expected to adjust 14 slide footers, changed {changed}"
print(f"OUTPUT={target}")
print(f"SLIDES={len(slide_names)} FOOTERS_FIXED={changed} BYTES={target.stat().st_size}")
