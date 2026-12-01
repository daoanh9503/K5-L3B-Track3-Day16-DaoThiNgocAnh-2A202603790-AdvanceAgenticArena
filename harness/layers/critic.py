"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

from harness.layers._grounding import (
    find_source,
    is_seen,
    norm,
    record_retrieval,
    supported_anywhere,
    trim_to_grounded,
)
from harness.middleware import Middleware

#: Liên từ mô hình dùng để dán hai nửa câu của hai tài liệu mâu thuẫn.
SPLICE_SEPARATORS = (" và ", "; ", " nhưng ", " trong khi ", " còn ", ", và ")

#: Giới hạn của scorer: quá số này mỗi claim thừa bị phạt 1.0.
MAX_CLAIMS_PER_DOC = 4
MAX_CLAIMS = 10

ABSTAIN_ANSWER = (
    "Không đủ căn cứ: các tài liệu đã đọc không chứa thông tin kiểm chứng "
    "được để trả lời câu hỏi này."
)


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def wrap_tool_call(self, ctx, call, name, args):
        result = call(name, args)
        record_retrieval(ctx, name, args, result)
        return result

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list):
            return report

        kept, seen, per_doc = [], set(), {}
        spliced = dropped = 0
        for claim in claims:
            parts = self._judge(ctx, claim)
            if parts is None:
                dropped += 1
                continue
            if len(parts) > 1:
                spliced += 1
            for part in parts:
                key = norm(part["text"])
                doc_id = part.get("doc_id")
                if key in seen or per_doc.get(doc_id, 0) >= MAX_CLAIMS_PER_DOC:
                    continue
                if len(kept) >= MAX_CLAIMS:
                    break
                seen.add(key)
                per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
                kept.append(part)

        ctx.state["critic"] = {"dropped": dropped, "spliced": spliced, "kept": len(kept)}
        report["claims"] = kept
        if spliced:
            # Hai nguồn nói hai điều khác nhau: nêu cả hai phía rồi từ chối kết luận.
            report["abstain"] = True
        if not kept:
            report["abstain"] = True
            report["citations"] = []
            report["answer"] = ABSTAIN_ANSWER
            return report
        report["citations"] = sorted({c["doc_id"] for c in kept if isinstance(c.get("doc_id"), str)})
        return report

    def _judge(self, ctx, claim):
        """Danh sách claim để giữ (1 = nguyên/cắt bớt, 2 = câu ghép đã tách),
        hoặc None nếu claim là bịa."""
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
            return None
        text = trim_to_grounded(ctx, claim["text"])
        if text is not None:
            return [claim if text == claim["text"] else {**claim, "text": text}]
        return self._split_splice(ctx, claim)

    def _split_splice(self, ctx, claim):
        """Câu ghép (c): cắt đúng chỗ dán, mỗi nửa phải được quan sát và thuộc
        hai tài liệu KHÁC nhau. Hai nửa vẫn là chữ của mô hình (substring)."""
        text = claim["text"]
        for sep in SPLICE_SEPARATORS:
            start = text.find(sep)
            while start != -1:
                left = trim_to_grounded(ctx, text[:start])
                right = trim_to_grounded(ctx, text[start + len(sep):])
                if left is not None and right is not None:
                    left_doc = self._source(ctx, left, claim.get("doc_id"))
                    right_doc = self._source(ctx, right, claim.get("doc_id"))
                    if left_doc and right_doc and left_doc != right_doc:
                        return [
                            {**claim, "text": left, "doc_id": left_doc},
                            {**claim, "text": right, "doc_id": right_doc},
                        ]
                start = text.find(sep, start + 1)
        return None

    @staticmethod
    def _source(ctx, text, prefer):
        n = norm(text)
        found = find_source(ctx, n, prefer)
        if found is None and is_seen(ctx, n) and supported_anywhere(ctx, n):
            # Không có bản ghi truy xuất (critic chạy lẻ): lấy tài liệu đầu tiên
            # có dòng chứa câu — đã quan sát được nên không phải bịa.
            found = next(
                (d.doc_id for d in ctx.corpus.docs if n in norm(d.body)), None
            )
        return found
