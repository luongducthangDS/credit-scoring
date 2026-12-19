"""FastAPI: chấm điểm scorecard v2 từ bảng điểm đã commit. Không lưu dữ liệu người dùng, không cần khoá API."""
import csv
import json
import io
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .scoring import ROOT, decide, load_card, load_cutoffs, score_row

app = FastAPI(title="Chấm điểm hồ sơ vay (demo)")
CARD = load_card()
CUTS, CUT_INFO = load_cutoffs()
FAIR = json.loads((ROOT / "reports" / "fairness_v2.json").read_text(encoding="utf-8"))
STATIC = Path(__file__).parent / "static"
MAX_ROWS = 2000  # ponytail: giới hạn cứng cho RAM 512 MB; tăng nếu cần
MAX_BYTES = 2_000_000
LABELS = {  # nhãn tiếng Việt cho các biến hay gặp; biến còn lại hiện tên gốc
    "EXT_SOURCE_1": "Điểm tín dụng ngoài 1 (0-1)", "EXT_SOURCE_2": "Điểm tín dụng ngoài 2 (0-1)", "EXT_SOURCE_3": "Điểm tín dụng ngoài 3 (0-1)",
    "DAYS_BIRTH": "Tuổi, tính bằng ngày âm (-12000 ≈ 33 tuổi)", "DAYS_EMPLOYED": "Thời gian đi làm, ngày âm (-1500 ≈ 4 năm)",
    "AMT_CREDIT": "Số tiền vay", "AMT_ANNUITY": "Tiền trả mỗi kỳ", "AMT_GOODS_PRICE": "Giá trị hàng hoá mua",
    "CODE_GENDER": "Giới tính", "NAME_EDUCATION_TYPE": "Học vấn", "NAME_INCOME_TYPE": "Loại thu nhập",
    "NAME_FAMILY_STATUS": "Tình trạng hôn nhân", "OCCUPATION_TYPE": "Nghề nghiệp", "ORGANIZATION_TYPE": "Loại nơi làm việc",
    "bureau_open_loans": "Số khoản vay đang mở (bureau)", "inst_late_6m": "Số kỳ trả trễ 6 tháng gần nhất",
    "inst_underpaid_ratio": "Tỷ lệ trả thiếu (0-1)", "OWN_CAR_AGE": "Tuổi xe (năm)", "DAYS_LAST_PHONE_CHANGE": "Đổi số điện thoại gần nhất, ngày âm",
    "prev_refused_ratio": "Tỷ lệ hồ sơ trước bị từ chối (0-1)", "cc_util_last": "Mức dùng hạn mức thẻ gần nhất (0-1)",
    "DAYS_ID_PUBLISH": "Ngày cấp giấy tờ tuỳ thân gần nhất, ngày âm", "DAYS_REGISTRATION": "Ngày đăng ký cư trú gần nhất, ngày âm",
    "ENTRANCES_AVG": "Số lối vào toà nhà (trung bình, chuẩn hoá)", "FLOORSMAX_MEDI": "Số tầng tối đa của toà nhà (chuẩn hoá)",
    "REGION_POPULATION_RELATIVE": "Mật độ dân số nơi ở (chuẩn hoá)", "REGION_RATING_CLIENT_W_CITY": "Xếp hạng khu vực (1-3, tính cả thành phố)",
    "REG_CITY_NOT_LIVE_CITY": "Địa chỉ đăng ký khác thành phố đang ở (0/1)", "REG_CITY_NOT_WORK_CITY": "Địa chỉ đăng ký khác thành phố làm việc (0/1)",
    "bur_debt_ratio": "Dư nợ / tổng vay ở tổ chức khác (bureau)", "bur_debt_sum": "Tổng dư nợ ở tổ chức khác (bureau)",
    "bur_gap_mean": "Số ngày trung bình giữa hai khoản vay liên tiếp", "bur_gap_min": "Số ngày ngắn nhất giữa hai khoản vay liên tiếp",
    "cc_util_max": "Mức dùng hạn mức thẻ cao nhất (0-1)", "cc_util_mean": "Mức dùng hạn mức thẻ trung bình (0-1)",
    "cc_util_trend": "Xu hướng dùng hạn mức thẻ (3 tháng gần nhất trừ trung bình)",
    "inst2_late_last5": "Số kỳ trả trễ trong 5 kỳ gần nhất", "inst2_late_rate_12m": "Tỷ lệ kỳ trả trễ 12 tháng gần nhất (0-1)",
    "inst2_late_rate_3m": "Tỷ lệ kỳ trả trễ 3 tháng gần nhất (0-1)", "inst2_max_days_late": "Số ngày trễ tối đa của một kỳ",
    "prev_amt_gap_mean": "Chênh lệch trung bình số tiền đề nghị và được duyệt", "prev_credit_ratio_mean": "Tỷ lệ được duyệt / đề nghị trung bình",
    "prev_last_refused": "Hồ sơ gần nhất trước đó bị từ chối (0/1)",
}
CORE = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "DAYS_BIRTH", "DAYS_EMPLOYED", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "inst_late_6m"]


def _read_sample():
    with open(ROOT / "data" / "sample_applicants.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


SAMPLES = _read_sample()
_ranked = sorted(SAMPLES, key=lambda r: score_row(CARD, r)["score"])
PROFILES = [{"label": l, "row": r} for l, r in zip(("Rủi ro cao", "Trung bình", "Rủi ro thấp"), (_ranked[0], _ranked[len(_ranked) // 2], _ranked[-1]))]


def _result(row, approval):
    r = score_row(CARD, row)
    r.update(decide(r["score"], CUTS, approval))
    return r


def _approval(a):
    if str(a) not in CUTS:
        raise HTTPException(422, f"approval phải thuộc {sorted(CUTS)}")
    return a


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    feats = []
    for f, c in CARD.items():
        d = {"name": f, "label": LABELS.get(f, f), "kind": c["kind"], "core": f in CORE}
        if c["kind"] == "cat":
            d["options"] = [b for b, _, _ in c["rows"] if b not in ("MISSING", "OTHER")]
        feats.append(d)
    feats.sort(key=lambda d: (not d["core"], CORE.index(d["name"]) if d["core"] else 0))
    return {"features": feats, "cutoffs": CUTS, "default_approval": 0.7, "samples": PROFILES,
            "model": {"name": "Scorecard WoE + logistic regression (v2)", "pdo": 20, "base_score": 600, "base_odds": 50,
                      "n_features": len(CARD), "valid": CUT_INFO["table_vs_model"]["valid_from_table"], "approval_table": CUT_INFO["scorecard"],
                      "bad_rate_valid": CUT_INFO["bad_rate"], "fairness": FAIR},
            "mode": "bảng điểm đã huấn luyện sẵn trên Home Credit (Kaggle 2018), không có khoá API nào được dùng"}


@app.post("/api/score")
def api_score(row: dict = Body(...), approval: float = 0.7):
    _approval(approval)
    try:
        return _result(row, approval)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/batch")
async def api_batch(request: Request, approval: float = 0.7):
    _approval(approval)
    raw = await request.body()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "file quá lớn (tối đa 2 MB)")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(422, "CSV phải mã hoá UTF-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise HTTPException(422, "CSV rỗng")
    if len(rows) > MAX_ROWS:
        raise HTTPException(413, f"tối đa {MAX_ROWS} hồ sơ")
    if not set(rows[0]) & set(CARD):
        raise HTTPException(422, "CSV không có cột nào của mô hình; xem mẫu tại /api/sample.csv")
    out = []
    for i, row in enumerate(rows, 1):
        try:
            r = _result(row, approval)
            out.append({"row": i, "score": r["score"], "pd": round(r["pd"], 5), "decision": r["decision"],
                        "reasons": "; ".join(f"{x['feature']} ({x['bin']}): -{x['lost']}" for x in r["reasons"])})
        except ValueError as e:
            out.append({"row": i, "score": None, "pd": None, "decision": "LOI", "reasons": str(e)})
    ok = [o for o in out if o["decision"] == "DUYET"]
    return {"rows": out, "summary": {"n": len(out), "approved": len(ok), "errors": sum(o["decision"] == "LOI" for o in out)}}


@app.get("/api/sample.csv")
def sample_csv():
    return FileResponse(ROOT / "data" / "sample_applicants.csv", media_type="text/csv", filename="ho_so_mau.csv")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
