# Hệ Thống Phát Hiện Tin Giả - ML End-to-End với Transformer Experiment

Ứng dụng web phát hiện tin giả end-to-end, cho phép người dùng kiểm tra bài viết bằng cách nhập trực tiếp `title + text` hoặc nhập URL bài báo. Hệ thống kết hợp mô hình Machine Learning, URL crawling, FastAPI backend, React frontend, báo cáo đánh giá model và pipeline fact-check theo claim bằng Wikipedia/Gemini khi được cấu hình.

Project này tập trung vào việc xây dựng một hệ thống ML thực tế, không chỉ dừng ở một script train model. Nó thể hiện đầy đủ các phần: xử lý dữ liệu, huấn luyện model, đánh giá model, triển khai API, tích hợp frontend, dự đoán từ URL, Docker hóa các service và trình bày rõ giới hạn của model.

## Điểm Nổi Bật

- Xây dựng ứng dụng ML end-to-end, không chỉ là notebook hoặc script đơn lẻ.
- Hỗ trợ kiểm tra tin giả bằng cả nội dung text và URL bài báo.
- Có đầy đủ training pipeline, evaluation report, backend API, frontend UI và Docker Compose.
- So sánh nhiều baseline: `DummyClassifier`, `TF-IDF + Logistic Regression`, `TF-IDF + LinearSVC`.
- Backend chính dùng model sklearn nhẹ, dễ chạy demo; transformer được giữ như hướng thử nghiệm mở rộng.
- Tách riêng bài toán phân loại `real/fake` và fact-check theo claim.
- Trình bày rõ giới hạn về dataset bias và score chưa calibrated của LinearSVC.

## Demo

### Dự Đoán Bằng Text

![Text prediction demo](assets/demo-text.png)

### Luồng Dự Đoán Bằng URL

![URL prediction demo](assets/demo-url.png)

### Luồng Fact-check

![Fact-check demo](assets/demo-factcheck.png)

> Lưu ý: ảnh fact-check sẽ hiển thị claim-level verification đầy đủ khi `GEMINI_API_KEY` được cấu hình trong `.env`. Nếu chưa có key, hệ thống vẫn chạy classifier và trả cảnh báo rằng bước Gemini đã được bỏ qua.

## Cách Chạy Nhanh

### 1. Clone repository

```bash
git clone https://github.com/vinhnh11/Fake_news.git
cd Fake_new
```

### 2. Tạo file môi trường

Windows PowerShell:

```powershell
copy .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Nếu muốn dùng fact-check bằng Gemini, thêm key vào `.env`:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 3. Chạy bằng Docker Compose

```bash
docker compose up --build
```

Mở:

```text
Frontend:     http://localhost:5173
Backend docs: http://localhost:8000/docs
```

Nếu clone mới chưa có model trong `backend/models/`, hãy train model trước theo phần **Train Lại Model Chính** bên dưới.

## Tech Stack

| Layer | Công nghệ |
| --- | --- |
| Frontend | React, Vite, Axios, CSS |
| Backend | FastAPI, Pydantic, Uvicorn |
| Machine Learning | scikit-learn, TF-IDF, LinearSVC, Logistic Regression |
| Deep Learning Experiment | Hugging Face Transformers, PyTorch, DistilRoBERTa |
| Crawling | Crawl4AI |
| Fact-check tùy chọn | Gemini API, Wikipedia API |
| DevOps | Docker, Docker Compose |
| Testing | Python unittest, frontend build check |

## Tổng Quan Kiến Trúc

```text
Người dùng
  |
  | nhập text hoặc URL bài báo
  v
React Frontend
  |
  | gọi REST API
  v
FastAPI Backend
  |
  |-- URL crawler: trích xuất nội dung bài viết
  |-- ML predictor: phân loại real/fake
  |-- Fact-check pipeline: kiểm tra claim bằng Wikipedia + Gemini
  v
Kết quả dự đoán / báo cáo fact-check
```

Các thành phần chính:

- `frontend/`: giao diện React cho text prediction, URL prediction và fact-check report.
- `backend/`: FastAPI service xử lý validation, crawling, model inference và fact-check orchestration.
- `training/`: script train model chính bằng sklearn và pipeline transformer tùy chọn.
- `data/`: nơi đặt dataset local.
- `reports/`: metrics, model summary và confusion matrix.
- `artifacts/`: output của transformer training.
- `docker-compose.yml`: cấu hình chạy nhiều service local.

## Chức Năng Chính

- Phân loại bài báo là `real` hoặc `fake` từ `title + text`.
- Nhận URL bài báo, crawl nội dung và đưa vào classifier.
- Hiển thị confidence, fake/real score, model metadata và cảnh báo score chưa calibrated.
- Hỗ trợ fact-check theo claim bằng Gemini và evidence từ Wikipedia.
- Có Swagger UI để review và test API.
- Có training pipeline và report đánh giá model.
- Có test backend cho schema, URL validation và logic fact-check.

## Cấu Trúc Project

```text
project-root/
  backend/
    api/              API routes
    crawler/          Trích xuất nội dung từ URL
    fact_checker/     Claim extraction và claim verification
    ml/               Load model và predict
    models/           Model artifacts local
    schemas/          Pydantic schemas
    tests/            Unit tests

  frontend/
    src/              React app và components
    package.json      Frontend dependencies

  training/
    train.py          Pipeline train model sklearn chính
    train_transformer.py
                      Pipeline fine-tune DistilRoBERTa tùy chọn

  data/               Dataset local
  reports/            Model metrics và report
  artifacts/          Output deep learning
```

## Pipeline Machine Learning

Model chính dùng cho backend được train bởi:

```text
training/train.py
```

Luồng training:

1. Đọc `data/Fake.csv` và `data/True.csv`.
2. Gắn nhãn `fake` và `real`.
3. Audit dataset: missing values, label distribution, text length và duplicate rows.
4. Chia train/test bằng stratified split.
5. So sánh nhiều baseline:
   - `DummyClassifier`
   - `TF-IDF + Logistic Regression`
   - `TF-IDF + LinearSVC`
6. Chọn model tốt nhất theo F1-score.
7. Lưu model artifacts cho backend.
8. Xuất metrics và confusion matrix.

## Model Performance

Model backend hiện tại dùng `TF-IDF + LinearSVC`.

| Metric | Value |
| --- | ---: |
| Dataset size | 44,898 |
| Train size | 35,918 |
| Test size | 8,980 |
| Accuracy | 0.9963 |
| Precision | 0.9960 |
| Recall | 0.9970 |
| F1-score | 0.9965 |

Reports:

```text
reports/model_metrics.json
reports/model_summary.txt
reports/confusion_matrix.svg
```

> Lưu ý: kết quả trên dataset `Fake.csv`/`True.csv` rất cao, nhưng dataset này có thể chứa khác biệt theo nguồn, chủ đề hoặc văn phong giữa tin thật và tin giả. Vì vậy project nên được xem là một hệ thống ML end-to-end mang tính học thuật/demo, chưa phải công cụ fact-check production.

## Transformer Experiment

Ngoài model sklearn chính, project có pipeline fine-tune transformer:

```text
training/train_transformer.py
```

Pipeline này dùng Hugging Face Transformers để fine-tune sequence classification model, mặc định là `distilroberta-base`.

Chạy smoke test:

```bash
pip install -r training/requirements-transformer.txt
python training/train_transformer.py --sample-size 2000 --epochs 1
```

Output:

```text
artifacts/deep_distilroberta/
artifacts/deep_metrics.json
```

Backend hiện dùng model sklearn vì nhẹ hơn, chạy local nhanh hơn và phù hợp demo. Transformer pipeline được giữ lại như hướng thử nghiệm và mở rộng.

## Backend API

Backend được xây bằng FastAPI.

Endpoint chính:

- `GET /health`: kiểm tra trạng thái server.
- `GET /api/v1/model-info`: xem trạng thái model và metrics.
- `POST /api/v1/predict`: dự đoán từ text hoặc URL.
- `POST /api/v1/check`: classifier result kèm fact-check theo claim nếu có Gemini.
- `GET /docs`: Swagger UI.

Predict bằng text:

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d "{\"title\":\"Example title\",\"text\":\"Example article content\"}"
```

Predict bằng URL:

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d "{\"url\":\"https://example.com/article\"}"
```

## Chạy Local Khi Không Dùng Docker

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Backend:

```text
http://localhost:8000
http://localhost:8000/docs
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend:

```text
http://localhost:5173
```

## Train Lại Model Chính

Đặt dataset vào:

```text
data/Fake.csv
data/True.csv
```

Chạy training:

```bash
pip install -r training/requirements.txt
python training/train.py --output-dir backend/models
```

Artifacts được tạo:

```text
backend/models/fake_news_model.pkl
backend/models/preprocessor.pkl
backend/models/metrics.json
reports/model_metrics.json
reports/model_summary.txt
reports/confusion_matrix.svg
```

## URL Crawling Và Fact-check

URL prediction cần Crawl4AI:

```bash
docker run -p 11235:11235 unclecode/crawl4ai:latest
```

Biến môi trường:

```env
CRAWL4AI_BASE_URL=http://localhost:11235
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
```

Nếu `GEMINI_API_KEY` để trống, ML classifier vẫn hoạt động. Claim-level fact-check cần Gemini API key.

## Kiểm Tra

Backend tests:

```bash
python -m unittest discover -s backend/tests
```

Frontend build check:

```bash
cd frontend
npm run build
```

## Ghi Chú Kỹ Thuật

- Backend dùng lazy model loading để API vẫn khởi động được khi model chưa tồn tại.
- Input được validate bằng Pydantic schemas.
- API có rate limit in-memory cơ bản cho MVP.
- URL inference được tách riêng với text inference.
- Classifier được tách riêng với claim-level fact-checking.
- Model report được lưu thành artifact để reviewer có thể đánh giá nhanh thay vì chỉ xem log.

## Giới Hạn Hiện Tại

- Dataset có thể chứa bias theo nguồn, chủ đề hoặc văn phong, nên không nên overclaim metrics cao.
- `LinearSVC` không trả probability calibrated; score hiển thị là normalized decision score.
- URL crawling phụ thuộc cấu trúc trang, cơ chế chặn crawler và service Crawl4AI.
- Fact-check bằng Gemini phụ thuộc API availability và chất lượng evidence lấy được.
- Project phù hợp để demo năng lực xây dựng hệ thống ML end-to-end, chưa nên dùng như sản phẩm kiểm chứng tin tức trong production.
