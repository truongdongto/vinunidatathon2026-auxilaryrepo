# Best submission — reproducible orchestration

Pipeline này **không** copy lại logic feature/train; nó **điều phối** các script có sẵn trong thư mục cha `../` (cwd khi chạy = **`datathon-2026-round-1`**).

## Kết quả mục tiêu

- File submit tốt nhất đã báo: **`diag_submissions/submission_v46_v41b_v45_w85.csv`**  
  (= 85% `submission_v41_B_7030.csv` + 15% `submission_v45_web_review.csv`, rescale mean về v17m).  
- `v41_B` được tạo bởi `build_v41_blend.py`: **70%** ensemble test pred **v37** + **30%** ensemble test pred **v40** (sau đó mean-scale như trong script cha).

## Điều kiện tiên quyết (không có script build trong repo)

| File | Ghi chú |
|------|--------|
| `enriched_features_v2.pkl` | Base calendar/lag/exogenous; thường tạo từ notebook / quy trình cũ. |
| `enriched_features_v3_pattern.pkl` | v2 + promo **pattern projection** (+13 promo features). |

Nếu thiếu hai file trên, `python check_artifacts.py` sẽ báo MISS; **`run_features.py` sẽ thoát với code 1** cho đến khi bạn có chúng.

## Thứ tự chạy (feature → train → submit → blend)

1. **`python check_artifacts.py`** — chỉ đọc, kiểm tra artifact theo `--require`.
2. **`python run_features.py`** — chạy lần lượt trong thư mục cha:
   - `build_v5_features.py` → `build_v6_features.py` → `build_v8_features.py` → `build_v10_features.py`
3. **`python run_train.py`** — `train_v37.py`, `train_v40.py`, `train_v45.py` (lâu, tốn CPU).
4. **`python run_submissions.py`** — `build_v37_submission.py`, `build_v40_submission.py`, `build_v45_submission.py`.
5. **`python run_blend_best.py`** — `build_v41_blend.py` rồi `build_v46_v41b_grid_blend.py`.

Hoặc gộp một lần (vẫn có **confirm** trước mỗi cụm trừ khi `--yes`):

```bash
cd …/datathon-2026-round-1/best_pipeline
python pipeline.py --dry-run               # chỉ liệt kê hành vi
python pipeline.py --step train --yes       # ví dụ: chỉ chain từ train
python pipeline.py --yes                    # full chain, không hỏi (tự chịu trách nhiệm chạy nặng)
```

**Mặc định không dùng `--yes`**: mỗi script con sẽ hỏi `Execute? [y/N]`.

- `pipeline.py --blend-skip-v41`: chuyển xuống `run_blend_best.py` → bỏ qua tái sinh các file `submission_v41_*.csv` nếu không cần.

## Môi trường

- Conda env đã dùng khi huấn luyện (ví dụ `env-3.10`) với `lightgbm`, `xgboost`, `catboost`, `scikit-learn`.
- Các `train_v*.py` gốc đặt **`OMP_NUM_THREADS`** (≈ 3).

## Artifact tham khảo (sau pipeline đầy đủ)

| Stage | Outputs chính |
|-------|----------------|
| Prerequisites | `enriched_features_v2.pkl`, `enriched_features_v3_pattern.pkl` |
| Features | `enriched_features_v5/6/8/10_pattern.pkl` |
| Train | `ml_v37_pattern_preds.npz`, `ml_v40_pattern_preds.npz`, `ml_v45_pattern_preds.npz` |
| Submit | `submission_v37_cust_prod.csv`, `submission_v40_cust_prod.csv`, `submission_v45_web_review.csv` |
| Blend | `submission_v41_B_7030.csv`, `submission_v46_v41b_v45_w85.csv` (+ w75,w80,w90,w95) |

## Constants

Định nghĩa trong `config.py`: `V17M_MEAN_R`, `V17M_MEAN_C` và trọng số blend (`W41_*`, `W46_WEIGHT_V41B` để ghi nhận thiết kế).
