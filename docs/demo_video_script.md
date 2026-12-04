# Kịch bản video demo (2:30)

Chuẩn bị: mở sẵn 4 tab — Space demo, README trên GitHub, `reports/week8/results.md`,
trang Actions (badge xanh). Có sẵn 3 ảnh: 1 ảnh PlantVillage, 1 ảnh PlantDoc ngoài đồng
cùng bệnh, 1 ảnh không phải lá (elip xanh hoặc ảnh bất kỳ).

| Thời gian | Màn hình | Lời thoại (gợi ý) |
|---|---|---|
| 0:00–0:20 | README, bảng PlantVillage 99,87% vs PlantDoc 19,49% | "Model phân loại bệnh lá của tôi đạt gần 100% trên ảnh phòng lab, nhưng chỉ khoảng 20% trên ảnh chụp ngoài đồng. Vấn đề không chỉ là sai, mà là sai một cách tự tin." |
| 0:20–0:45 | Space: upload ảnh PlantVillage → **Tomato: Late blight (100%)** | "Với ảnh giống dữ liệu train, service trả nhãn bình thường." |
| 0:45–1:10 | Upload ảnh PlantDoc cùng bệnh → **Uncertain** | "Đây là ảnh thật ngoài đồng. Model vẫn đoán, nhưng service nhận ra ảnh này khác dữ liệu train và trả về *không chắc chắn* thay vì đoán bừa." |
| 1:10–1:25 | Upload ảnh không phải lá → **Uncertain** | "Ảnh không phải lá cũng bị chặn. Trước khi có bước này, model gọi hình elip xanh là đậu nành khỏe mạnh với 87% độ tin cậy." |
| 1:25–1:50 | `reports/week8`: bảng tỉ lệ uncertain (4,5% / 99,5% / 100% / 100%) | "Bộ phát hiện dùng khoảng cách Mahalanobis trên feature của chính mạng, gộp trong cùng file ONNX. Ngưỡng chọn trên tập validation." |
| 1:50–2:10 | `/api/metrics` hoặc `reports/week9`: tỉ lệ uncertain tăng, confidence đứng yên | "Ngoài thực tế không có nhãn. Tôi theo dõi tỉ lệ 'uncertain': khi tỉ lệ này tăng là dữ liệu đang drift, trong khi độ tin cậy vẫn đứng yên ở 100%." |
| 2:10–2:30 | GitHub: badge CI xanh, cấu trúc repo, Dockerfile | "Toàn bộ có CI/CD, Docker image 106 MB, chạy trên Hugging Face. Link demo và code ở mô tả." |

Mẹo quay: OBS Studio hoặc Xbox Game Bar (Win+Alt+R) để quay màn hình; phóng to trình duyệt
125% cho chữ dễ đọc; cắt bỏ thời gian chờ upload.
