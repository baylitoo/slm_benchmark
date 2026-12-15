"""Dependency-free PDF embedded-file reader and Factur-X-structured PDF writer.

Reader limits: encrypted PDFs are refused; only unfiltered and FlateDecode
streams are decoded; objects are located by scanning (``n g obj``) plus object
streams (``/ObjStm``), so a damaged cross-reference table does not matter.

Writer limits: the PDF carries the Factur-X structure (``factur-x.xml`` attached
with ``/AFRelationship /Data``, listed in the catalog ``/AF`` and the
``EmbeddedFiles`` name tree, Factur-X XMP metadata) but is not PDF/A-3: fonts are
not embedded and there is no output intent. A Factur-X file for a PDP/PA must be
produced or converted by a PDF/A-3 toolchain.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from docie_bench.platform.documents.einvoice.xmlutil import EInvoiceError

MAX_PDF_BYTES = 30 * 1024 * 1024
FACTURX_NAMES = ("factur-x.xml", "zugferd-invoice.xml", "xrechnung.xml", "order-x.xml")

_WS = b" \t\r\n\x0c\x00"
_DELIM = b"()<>[]{}/%"


@dataclass(frozen=True)
class Ref:
    num: int
    gen: int


class Name(str):
    """A PDF name (``/Foo``), kept distinct from strings."""


@dataclass
class EmbeddedFile:
    name: str
    data: bytes
    relationship: str | None = None


class _Parser:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def skip(self, pos: int) -> int:
        data = self.data
        while pos < len(data):
            ch = data[pos : pos + 1]
            if ch in (b"",) or ch not in _WS and ch != b"%":
                break
            if ch == b"%":
                while pos < len(data) and data[pos : pos + 1] not in (b"\r", b"\n"):
                    pos += 1
            else:
                pos += 1
        return pos

    def token_end(self, pos: int) -> int:
        data = self.data
        while (
            pos < len(data) and data[pos : pos + 1] not in _WS and data[pos : pos + 1] not in _DELIM
        ):
            pos += 1
        return pos

    def value(self, pos: int, depth: int = 0) -> tuple[Any, int]:
        if depth > 64:
            raise EInvoiceError("PDF object nesting too deep")
        data = self.data
        pos = self.skip(pos)
        two = data[pos : pos + 2]
        ch = data[pos : pos + 1]
        if two == b"<<":
            out: dict[str, Any] = {}
            pos += 2
            while True:
                pos = self.skip(pos)
                if data[pos : pos + 2] == b">>" or pos >= len(data):
                    return out, pos + 2
                key, pos = self.value(pos, depth + 1)
                val, pos = self.value(pos, depth + 1)
                out[str(key)] = val
        if ch == b"[":
            items: list[Any] = []
            pos += 1
            while True:
                pos = self.skip(pos)
                if data[pos : pos + 1] == b"]" or pos >= len(data):
                    return items, pos + 1
                item, pos = self.value(pos, depth + 1)
                items.append(item)
        if ch == b"(":
            return self.literal(pos + 1)
        if ch == b"<":
            end = data.find(b">", pos)
            if end < 0:
                raise EInvoiceError("unterminated hex string in PDF")
            hexed = re.sub(rb"[^0-9A-Fa-f]", b"", data[pos + 1 : end])
            if len(hexed) % 2:
                hexed += b"0"
            return bytes.fromhex(hexed.decode()), end + 1
        if ch == b"/":
            end = self.token_end(pos + 1)
            raw = re.sub(
                rb"#([0-9A-Fa-f]{2})", lambda m: bytes([int(m[1], 16)]), data[pos + 1 : end]
            )
            return Name(raw.decode("latin-1")), end
        end = self.token_end(pos)
        if end == pos:
            return None, pos + 1
        word = data[pos:end]
        if re.fullmatch(rb"[+-]?\d+", word):
            # "num gen R" is an indirect reference.
            ref = re.compile(rb"\s+(\d+)\s+R(?=[\s/<>\[\]()%]|$)").match(data, end)
            if ref:
                return Ref(int(word), int(ref[1])), ref.end()
            return int(word), end
        if re.fullmatch(rb"[+-]?(\d+\.?\d*|\.\d+)", word):
            return float(word), end
        return {b"true": True, b"false": False, b"null": None}.get(word, word), end

    def literal(self, pos: int) -> tuple[bytes, int]:
        data = self.data
        out = bytearray()
        depth = 1
        escapes = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
        while pos < len(data):
            ch = data[pos : pos + 1]
            if ch == b"\\":
                nxt = data[pos + 1 : pos + 2]
                if nxt in escapes:
                    out += escapes[nxt]
                    pos += 2
                elif nxt.isdigit():
                    octal = re.match(rb"[0-7]{1,3}", data[pos + 1 : pos + 4])
                    digits = octal[0] if octal else b"0"
                    out.append(int(digits, 8) & 0xFF)
                    pos += 1 + len(digits)
                elif nxt in (b"\r", b"\n"):
                    pos += 2
                else:
                    out += nxt
                    pos += 2
                continue
            if ch == b"(":
                depth += 1
            elif ch == b")":
                depth -= 1
                if depth == 0:
                    return bytes(out), pos + 1
            out += ch
            pos += 1
        raise EInvoiceError("unterminated string in PDF")


_OBJ = re.compile(rb"(?<![0-9])(\d+)\s+(\d+)\s+obj\b")


def _decode_stream(obj: dict[str, Any], raw: bytes) -> bytes:
    filters = obj.get("Filter")
    if filters is None:
        return raw
    for name in filters if isinstance(filters, list) else [filters]:
        if name in ("FlateDecode", "Fl"):
            try:
                raw = zlib.decompress(raw)
            except zlib.error:
                raw = zlib.decompressobj().decompress(raw)
        else:
            raise EInvoiceError(f"unsupported PDF stream filter /{name}")
    return raw


def _objects(data: bytes) -> dict[int, tuple[Any, bytes | None]]:
    parser = _Parser(data)
    objects: dict[int, tuple[Any, bytes | None]] = {}
    for match in _OBJ.finditer(data):
        try:
            value, pos = parser.value(match.end())
        except (EInvoiceError, IndexError, ValueError):
            continue
        stream: bytes | None = None
        pos = parser.skip(pos)
        if isinstance(value, dict) and data.startswith(b"stream", pos):
            start = pos + 6
            if data.startswith(b"\r\n", start):
                start += 2
            elif data[start : start + 1] in (b"\n", b"\r"):
                start += 1
            length = value.get("Length")
            end = -1
            if isinstance(length, int) and data[
                start + length : start + length + 32
            ].lstrip().startswith(b"endstream"):
                end = start + length
            else:
                found = data.find(b"endstream", start)
                if found >= 0:
                    end = found
                    while end > start and data[end - 1 : end] in (b"\r", b"\n"):
                        end -= 1
            if end >= 0:
                stream = data[start:end]
        objects[int(match[1])] = (value, stream)
    for value, stream in list(objects.values()):
        if not (isinstance(value, dict) and value.get("Type") == "ObjStm" and stream is not None):
            continue
        try:
            body = _decode_stream(value, stream)
        except EInvoiceError:
            continue
        sub = _Parser(body)
        count, first = int(value.get("N", 0)), int(value.get("First", 0))
        header = re.findall(rb"\d+", body[:first])
        for i in range(min(count, len(header) // 2)):
            num, offset = int(header[2 * i]), int(header[2 * i + 1])
            if num in objects:
                continue
            try:
                objects[num] = (sub.value(first + offset)[0], None)
            except (EInvoiceError, IndexError, ValueError):
                continue
    return objects


def _string(value: Any) -> str | None:
    if isinstance(value, bytes):
        if value.startswith(b"\xfe\xff"):
            return value[2:].decode("utf-16-be", errors="replace")
        return value.decode("latin-1")
    if isinstance(value, str):
        return str(value)
    return None


def _walk_dicts(value: Any, depth: int = 0) -> list[dict[str, Any]]:
    if depth > 32:
        return []
    if isinstance(value, dict):
        found = [value]
        for item in value.values():
            found += _walk_dicts(item, depth + 1)
        return found
    if isinstance(value, list):
        return [d for item in value for d in _walk_dicts(item, depth + 1)]
    return []


def extract_embedded_files(data: bytes) -> list[EmbeddedFile]:
    """Every file attached to the PDF (``/Filespec`` with an ``/EF`` stream)."""
    if not data.startswith(b"%PDF"):
        raise EInvoiceError("not a PDF file")
    if len(data) > MAX_PDF_BYTES:
        raise EInvoiceError("PDF exceeds 30 MB")
    if re.search(rb"/Encrypt\s*(\d+\s+\d+\s+R|<<)", data):
        raise EInvoiceError("encrypted PDFs are not supported")
    objects = _objects(data)

    def resolve(value: Any) -> tuple[Any, bytes | None]:
        seen = 0
        while isinstance(value, Ref) and seen < 16:
            value, stream = objects.get(value.num, (None, None))
            if not isinstance(value, Ref):
                return value, stream
            seen += 1
        return value, None

    files: list[EmbeddedFile] = []
    seen_streams: set[int] = set()
    for value, _ in objects.values():
        for spec in _walk_dicts(value):
            ef = spec.get("EF")
            if not isinstance(ef, dict):
                continue
            target = ef.get("UF") or ef.get("F")
            if not isinstance(target, Ref) or target.num in seen_streams:
                continue
            stream_dict, raw = resolve(target)
            if not isinstance(stream_dict, dict) or raw is None:
                continue
            seen_streams.add(target.num)
            name = _string(spec.get("UF")) or _string(spec.get("F")) or f"attachment-{target.num}"
            relationship = spec.get("AFRelationship")
            files.append(
                EmbeddedFile(
                    name=name,
                    data=_decode_stream(stream_dict, raw),
                    relationship=str(relationship) if relationship else None,
                )
            )
    return files


def find_invoice_xml(files: list[EmbeddedFile]) -> EmbeddedFile | None:
    """The Factur-X / ZUGFeRD attachment: by conventional name, else any CII-rooted XML."""
    for wanted in FACTURX_NAMES:
        for item in files:
            if item.name.lower() == wanted:
                return item
    for item in files:
        if (
            b"CrossIndustryInvoice" in item.data[:2048]
            or b"CrossIndustryDocument" in item.data[:2048]
        ):
            return item
    return None


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def _pdf_text(value: str) -> bytes:
    raw = value.encode("cp1252", errors="replace")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def _xmp(conformance: str, title: str) -> bytes:
    return f"""<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
   <dc:title><rdf:Alt><rdf:li xml:lang="x-default">{title}</rdf:li></rdf:Alt></dc:title>
  </rdf:Description>
  <rdf:Description rdf:about="" xmlns:fx="urn:factur-x:pdfa:CrossIndustryDocument:invoice:1p0#">
   <fx:DocumentType>INVOICE</fx:DocumentType>
   <fx:DocumentFileName>factur-x.xml</fx:DocumentFileName>
   <fx:Version>1.0</fx:Version>
   <fx:ConformanceLevel>{conformance}</fx:ConformanceLevel>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>""".encode()


def build_facturx_pdf(xml: bytes, *, lines: list[str], conformance: str, title: str) -> bytes:
    """A one-page PDF showing ``lines`` with ``xml`` attached as ``factur-x.xml``."""
    now = datetime.now(UTC).strftime("D:%Y%m%d%H%M%SZ")
    content = [b"BT /F1 10 Tf 50 800 Td 14 TL"]
    for index, line in enumerate(lines[:50]):
        content.append((b"" if index == 0 else b"T* ") + _pdf_text(line) + b" Tj")
    content.append(b"ET")
    page_stream = zlib.compress(b"\n".join(content))
    xml_stream = zlib.compress(xml)
    xmp = _xmp(conformance, title.replace("&", "&amp;").replace("<", "&lt;"))
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R /Metadata 7 0 R /Names << /EmbeddedFiles << /Names "
        b"[(factur-x.xml) 6 0 R] >> >> /AF [6 0 R] /PageMode /UseAttachments >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 4 0 R >> >> "
        b"/Contents 8 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /EmbeddedFile /Subtype /text#2Fxml /Filter /FlateDecode /Length "
        + str(len(xml_stream)).encode()
        + b" /Params << /Size "
        + str(len(xml)).encode()
        + b" /ModDate ("
        + now.encode()
        + b") >> >>\nstream\n"
        + xml_stream
        + b"\nendstream",
        b"<< /Type /Filespec /F (factur-x.xml) /UF (factur-x.xml) /Desc (Factur-X invoice) "
        b"/AFRelationship /Data /EF << /F 5 0 R /UF 5 0 R >> >>",
        b"<< /Type /Metadata /Subtype /XML /Length "
        + str(len(xmp)).encode()
        + b" >>\nstream\n"
        + xmp
        + b"\nendstream",
        b"<< /Filter /FlateDecode /Length "
        + str(len(page_stream)).encode()
        + b" >>\nstream\n"
        + page_stream
        + b"\nendstream",
        b"<< /Producer (ADBI AI Platform) /CreationDate (" + now.encode() + b") >>",
    ]
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info {len(objects)} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)
