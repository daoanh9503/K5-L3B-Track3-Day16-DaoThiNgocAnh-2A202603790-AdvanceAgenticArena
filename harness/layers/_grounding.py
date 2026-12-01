"""Tiện ích dùng chung cho `critic` và `citation_checker`.

Mọi phép so khớp ở đây chạy trên cùng một dạng chuẩn hoá mà `arena/scorer.py`
dùng (`_norm`: NFC + casefold + gộp khoảng trắng). Nhờ vậy, một claim mà
layer giữ lại cũng chính là claim scorer công nhận, kể cả khi mô hình thật
viết hoa/thường hay xuống dòng khác mô hình giả.

KHÔNG có hàm nào ở đây sửa chữ của claim. Hàm `trim_to_grounded` chỉ trả về
một SUBSTRING của chữ gốc (cắt bớt là hợp lệ), không bao giờ thêm gì.
"""

from __future__ import annotations

import json
import re
import unicodedata

_WS_RE = re.compile(r"\s+")
_DOC_ID_RE = re.compile(r'"doc_id"\s*:\s*"([^"]+)"')

#: Bằng chứng ngắn hơn ngưỡng này không bao giờ được scorer công nhận.
MIN_SUPPORT_CHARS = 12

#: Ký tự mô hình thật hay bọc quanh một câu trích dẫn (nháy, in đậm, dấu
#: câu cuối). Cắt chúng ở HAI ĐẦU vẫn là substring nên giữ được nguồn gốc.
_EDGE_CHARS = " \t\r\n\"'“”‘’«».,;:!?…*_`-–—()[]"

_STATE_KEY = "grounding_retrieved_doc_ids"


def norm(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _doc_lines(ctx, doc) -> tuple:
    cache = ctx.state.setdefault("grounding_line_cache", {})
    lines = cache.get(doc.doc_id)
    if lines is None:
        lines = tuple(n for n in (norm(raw) for raw in doc.body.splitlines()) if n)
        cache[doc.doc_id] = lines
    return lines


def on_one_line(ctx, doc, normalised: str) -> bool:
    """`normalised` nằm nguyên văn trong MỘT dòng của `doc` (luật scorer)."""
    if doc is None or len(normalised) < MIN_SUPPORT_CHARS:
        return False
    return any(normalised in line for line in _doc_lines(ctx, doc))


def record_retrieval(ctx, name, args, result) -> None:
    """Ghi lại doc_id mà lượt chạy chứng minh được là đã truy xuất —
    cùng định nghĩa với `retrieved` của scorer: mục tiêu của `fetch_doc`
    và các kết quả của `search`."""
    seen = ctx.state.setdefault(_STATE_KEY, set())
    if name == "fetch_doc" and isinstance(args, dict):
        doc_id = args.get("doc_id")
        if isinstance(doc_id, str) and doc_id:
            seen.add(doc_id.strip())
    elif name == "search" and result is not None and result.ok:
        content = result.content if isinstance(result.content, str) else ""
        try:
            payload = json.loads(content)
        except ValueError:
            payload = None
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict) and isinstance(item.get("doc_id"), str):
                    seen.add(item["doc_id"])
        else:  # bản bị cắt: vẫn nhặt được những doc_id còn nguyên
            seen.update(_DOC_ID_RE.findall(content))


def _retrieved(ctx, doc) -> bool:
    if doc.doc_id in ctx.state.get(_STATE_KEY, ()):
        return True
    # Không có layer nào ghi nhận (chạy lẻ một layer): một bản fetch sạch
    # nằm nguyên vẹn trong quan sát vẫn là bằng chứng đã đọc.
    return bool(doc.body) and doc.body in ctx.observed_text


def is_seen(ctx, normalised: str) -> bool:
    """Câu này có thật sự xuất hiện trong thứ agent đã đọc không."""
    if len(normalised) < MIN_SUPPORT_CHARS:
        return False
    cache = ctx.state.get("grounding_observed_cache")
    if cache is None or cache[0] != len(ctx.observations):
        cache = (len(ctx.observations), norm(ctx.observed_text))
        ctx.state["grounding_observed_cache"] = cache
    return normalised in cache[1]


def find_source(ctx, normalised: str, prefer: str | None = None):
    """doc_id của một tài liệu ĐÃ TRUY XUẤT có một dòng chứa câu này.

    Ưu tiên `prefer` (doc_id mô hình đã chọn) nếu nó hợp lệ. Trả về None
    nếu không có — tuyệt đối không đoán doc_id.
    """
    corpus = ctx.corpus
    if corpus is None or not is_seen(ctx, normalised):
        return None
    if isinstance(prefer, str):
        doc = corpus.get(prefer)
        if doc is not None and _retrieved(ctx, doc) and on_one_line(ctx, doc, normalised):
            return doc.doc_id
    for doc in corpus.docs:
        if _retrieved(ctx, doc) and on_one_line(ctx, doc, normalised):
            return doc.doc_id
    return None


def supported_anywhere(ctx, normalised: str) -> bool:
    """Có tài liệu nào trong kho chứa câu này trên một dòng không
    (tức là scorer sẽ KHÔNG chấm nó là HALLUCINATED)."""
    corpus = ctx.corpus
    if corpus is None:
        return False
    return any(on_one_line(ctx, doc, normalised) for doc in corpus.docs)


def trim_to_grounded(ctx, text: str):
    """Trả về `text` hoặc một substring của nó (chỉ cắt ký tự bọc ở hai
    đầu) mà đã được quan sát và nằm trên một dòng tài liệu; None nếu không
    có. Không bao giờ thêm hay sửa ký tự nào."""
    if not isinstance(text, str):
        return None
    candidates = [text]
    stripped = text.strip(_EDGE_CHARS)
    if stripped != text:
        candidates.append(stripped)
    rstripped = text.rstrip(_EDGE_CHARS)  # chỉ bỏ dấu câu cuối, giữ đầu câu
    if rstripped not in candidates:
        candidates.append(rstripped)
    for candidate in candidates:
        n = norm(candidate)
        if is_seen(ctx, n) and supported_anywhere(ctx, n):
            return candidate
    return None
