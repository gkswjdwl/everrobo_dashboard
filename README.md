# 잠실 시세 예측 모델 분석 대시보드

잠실엘스·리센츠·트리지움 실거래가 예측 모델을 과거 시점마다 검증해 비교하는 웹페이지입니다.

## 구성
- `scripts/build_backtest.py` : 여섯 가지 예측 모델을 과거 시점마다 돌려 `docs/data/backtest.json` 생성
- `docs/index.html` : 결과를 보여주는 정적 웹페이지 (GitHub Pages로 공개)
- `docs/vendor/` : 차트 라이브러리(Plotly basic, MIT)

## 데이터 새로 만들기
1. 실거래가 앱 저장소를 최신으로 받기 (`git pull`)
2. 가상환경에서 `pip install -r requirements.txt`
3. `python scripts/build_backtest.py` (기본: 옆 폴더 `everrobo-prototype`의 `docs/data/transactions.json` 사용)
   - 다른 파일/주소를 쓰려면 `--src 경로_또는_URL`
4. 변경된 `docs/data/backtest.json`을 커밋·푸시

## 공개
GitHub 저장소 Settings → Pages → Branch `main`, Folder `/docs`
