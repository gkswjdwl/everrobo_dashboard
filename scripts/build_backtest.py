"""잠실 실거래가 예측 모델 백테스트 -> docs/data/backtest.json

과거 시점마다 여러 예측 모델을 다시 돌려 1·2·3개월 뒤 예측을 기록하고, 실제 월평균가와 비교한 오차 지표를 만듭니다.
(롤링 오리진 방식: 시점 t까지의 데이터만 보고 t+1, t+2, t+3개월을 예측 -> t+h 의 실제값과 비교)

사용법
  python scripts/build_backtest.py                       # 옆 폴더의 everrobo-prototype 데이터를 읽음
  python scripts/build_backtest.py --src 경로_또는_URL     # 다른 파일/주소의 transactions.json 사용
  python scripts/build_backtest.py --origins 36          # 최근 몇 개월 시점을 검증할지 (기본 36)
"""
import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = ROOT.parent / "everrobo-prototype" / "docs" / "data" / "transactions.json"
OUT = ROOT / "docs" / "data" / "backtest.json"
KST = timezone(timedelta(hours=9))

HORIZON = 3
WINDOW = 48          # 모델에 쓰는 최근 개월 수 (앱의 예측과 같은 설정)
MIN_DATA = 24        # 창 안에 실제 거래가 있는 달이 최소 몇 개여야 하는지
MAX_GAP = 3          # 거래 없는 달이 연속 이 개월을 넘으면 그 시점은 건너뜀
MIN_COMBO_MONTHS = 40  # 이 단지·크기 조합 전체에서 거래 있는 달이 이보다 적으면 제외
ARIMA_ORDERS = [(1, 1, 0), (0, 1, 1), (1, 1, 1)]

MODELS = [
    {"id": "naive", "name": "단순 유지", "desc": "마지막 월평균가가 그대로 유지된다고 봄"},
    {"id": "ma3", "name": "3개월 이동평균", "desc": "최근 3개월 평균가로 예측"},
    {"id": "ets", "name": "지수평활(ETS)", "desc": "최근 값에 더 큰 가중치, 추세는 점점 줄어드는 감쇠형"},
    {"id": "theta", "name": "Theta", "desc": "장기 추세와 단기 변동을 함께 쓰는 단순·강건한 모델"},
    {"id": "arima", "name": "ARIMA(자동)", "desc": "앱에서 쓰는 모델. 후보 3개 중 AIC가 낮은 차수 선택, 추세 없음"},
    {"id": "arima_d", "name": "ARIMA+추세", "desc": "ARIMA(1,1,0)에 일정한 상승·하락 추세(drift)를 더함"},
]


def ym_idx(ym):
    return int(ym[:4]) * 12 + int(ym[5:7]) - 1


def ym_str(i):
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


# ------------------------------------------------------------------ 모델
def _arima(y, order, trend):
    from statsmodels.tsa.arima.model import ARIMA
    return ARIMA(y, order=order, trend=trend).fit()


def f_naive(y):
    return np.repeat(y[-1], HORIZON), None


def f_ma3(y):
    return np.repeat(np.mean(y[-3:]), HORIZON), None


def f_ets(y):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    r = ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated").fit()
    return np.asarray(r.forecast(HORIZON)), None


def f_theta(y):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    r = ThetaModel(y, period=1, deseasonalize=False).fit()
    return np.asarray(r.forecast(HORIZON)), None


def f_arima(y):
    best = None
    for o in ARIMA_ORDERS:
        try:
            r = _arima(y, o, "n")
        except Exception:
            continue
        if np.isfinite(r.aic) and (best is None or r.aic < best[0].aic):
            best = (r, o)
    if best is None:
        raise RuntimeError("arima fit failed")
    r, o = best
    fc = r.get_forecast(HORIZON)
    ci = np.asarray(fc.conf_int(alpha=0.2))
    return np.asarray(fc.predicted_mean), (ci[:, 0], ci[:, 1], o)


def f_arima_d(y):
    r = _arima(y, (1, 1, 0), "t")
    return np.asarray(r.forecast(HORIZON)), None


FUNCS = {"naive": f_naive, "ma3": f_ma3, "ets": f_ets, "theta": f_theta, "arima": f_arima, "arima_d": f_arima_d}


# ------------------------------------------------------------------ 데이터
def load(src):
    if str(src).startswith("http"):
        import requests
        r = requests.get(src, timeout=60)
        r.raise_for_status()
        return r.json()
    return json.loads(Path(src).read_text(encoding="utf-8"))


def monthly(items):
    """{ym_index: (평균가, 건수)} — 이상치(out) 제외."""
    acc = {}
    for t in items:
        if t.get("out"):
            continue
        acc.setdefault(ym_idx(t["date"][:7]), []).append(t["price"])
    return {k: (sum(v) / len(v), len(v)) for k, v in acc.items()}


def window_series(mon, origin):
    """origin 월까지 최근 WINDOW 개월 로그가격(빈 달은 선형보간). 조건 미달이면 None."""
    first = origin - WINDOW + 1
    ks = sorted(k for k in mon if first <= k <= origin)
    if len(ks) < MIN_DATA:
        return None
    if max((b - a for a, b in zip(ks, ks[1:])), default=0) - 1 > MAX_GAP:
        return None
    xs = np.arange(ks[0], origin + 1)
    y = np.interp(xs, ks, [np.log(mon[k][0]) for k in ks])
    return y


def metrics(rows):
    """rows: [(예측, 실제, 기준(시점 월평균))] -> 지표 dict"""
    if not rows:
        return None
    p = np.array([r[0] for r in rows]); a = np.array([r[1] for r in rows]); b = np.array([r[2] for r in rows])
    pe = (p / a - 1) * 100
    moved = a != b
    hit = (np.sign(p - b) == np.sign(a - b))[moved]
    return {
        "n": int(len(rows)),
        "mape": round(float(np.mean(np.abs(pe))), 2),
        "mae": int(round(float(np.mean(np.abs(p - a))))),
        "rmse": int(round(float(np.sqrt(np.mean((p - a) ** 2))))),
        "bias": round(float(np.mean(pe)), 2),
        "dir": round(float(np.mean(hit)) * 100, 1) if hit.size else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--origins", type=int, default=36)
    ap.add_argument("--only", help="디버그용: 예) els:84")
    args = ap.parse_args()
    warnings.simplefilter("ignore")

    data = load(args.src)
    txs = data["transactions"]
    comp_names = {c["id"]: c["name"] for c in data["complexes"]}
    groups = {}
    for t in txs:
        groups.setdefault((t["c"], t["size"]), []).append(t)

    now = datetime.now(KST)
    # 거래 신고가 늦게 모이므로, '데이터를 받은 달'은 아직 덜 찬 달로 보고 제외한다
    base_ym = (data.get("updated") or now.isoformat())[:7]
    now_idx = ym_idx(base_ym)
    series_out, pooled = [], {m["id"]: {h: [] for h in range(1, HORIZON + 1)} for m in MODELS}
    t0 = time.time()

    for (c, size), items in sorted(groups.items()):
        if args.only and args.only != f"{c}:{size}":
            continue
        mon = {k: v for k, v in monthly(items).items() if k < now_idx}   # 진행 중인 이번 달 제외
        if len(mon) < MIN_COMBO_MONTHS:
            continue
        last = max(mon)
        origins = [k for k in sorted(mon) if k > last - args.origins and k + 1 <= last + HORIZON]
        origins = [k for k in origins if window_series(mon, k) is not None]
        preds = {m["id"]: {h: [] for h in range(1, HORIZON + 1)} for m in MODELS}
        rows = {m["id"]: {h: [] for h in range(1, HORIZON + 1)} for m in MODELS}
        for o in origins:
            y = window_series(mon, o)
            base = mon[o][0]
            for m in MODELS:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        mean, _ = FUNCS[m["id"]](y)
                except Exception:
                    continue
                for h in range(1, HORIZON + 1):
                    target = o + h
                    p = float(np.exp(mean[h - 1]))
                    preds[m["id"]][h].append([ym_str(target), int(round(p))])
                    if target in mon:                      # 실제 거래가 있는 달만 평가
                        r = (p, mon[target][0], base)
                        rows[m["id"]][h].append(r)
                        pooled[m["id"]][h].append(r)
        # 가장 최근 시점에서 본 앞으로의 예측
        y = window_series(mon, last)
        latest = None
        if y is not None:
            latest = {}
            for m in MODELS:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        mean, extra = FUNCS[m["id"]](y)
                except Exception:
                    continue
                pts = [{"m": ym_str(last + h), "p": int(round(float(np.exp(mean[h - 1]))))} for h in range(1, HORIZON + 1)]
                if extra:
                    lo, hi, order = extra
                    for h, q in enumerate(pts):
                        q["lo"] = int(round(float(np.exp(lo[h])))); q["hi"] = int(round(float(np.exp(hi[h]))))
                    latest[m["id"] + "_order"] = list(order)
                latest[m["id"]] = pts
        tx = sorted(items, key=lambda t: t["date"])
        series_out.append({
            "c": c, "cname": comp_names.get(c, c), "size": size,
            "actual": [[ym_str(k), int(round(mon[k][0])), mon[k][1]] for k in sorted(mon)],
            "pred": {mid: {str(h): v for h, v in hs.items()} for mid, hs in preds.items()},
            "metrics": {mid: {str(h): metrics(v) for h, v in hs.items()} for mid, hs in rows.items()},
            "latest": latest,
            "origins": [ym_str(o) for o in origins],
            "tx": {"d": [t["date"] for t in tx], "p": [t["price"] for t in tx],
                   "f": [2 if t.get("out") else (1 if t.get("direct") else 0) for t in tx]},
        })
        print(f"{comp_names.get(c, c)} {size}㎡: 시점 {len(origins)}개, {time.time() - t0:.0f}초 경과", flush=True)

    out = {
        "generated": now.isoformat(timespec="seconds"),
        "data_month": base_ym,
        "data_updated": data.get("updated"),
        "source_count": len(txs),
        "unit": "만원",
        "horizon": HORIZON, "window": WINDOW, "origins": args.origins,
        "outlier_rule": "같은 단지·크기의 ±120일 이웃 거래 중앙값에서 25% 넘게 벗어난 거래",
        "models": MODELS,
        "pooled": {mid: {str(h): metrics(v) for h, v in hs.items()} for mid, hs in pooled.items()},
        "series": series_out,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"저장 완료: 조합 {len(series_out)}개 -> {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB), {time.time() - t0:.0f}초")


if __name__ == "__main__":
    sys.exit(main())
