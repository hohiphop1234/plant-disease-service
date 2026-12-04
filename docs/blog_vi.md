# Model 99% trên PlantVillage nhưng thất bại ngoài đồng: tôi xử lý thế nào khi deploy

*Bản nháp. Mọi con số đều lấy từ repo [plant-disease-service](https://github.com/hohiphop1234/plant-disease-service),
có báo cáo chi tiết trong thư mục `reports/`.*

## Con số đẹp đến mức đáng ngờ

Tôi train một ResNet18 trên PlantVillage, bộ dữ liệu bệnh lá cây phổ biến nhất: 54 nghìn ảnh,
38 lớp, mỗi ảnh là một chiếc lá đặt trên nền đồng màu trong phòng thí nghiệm. Sau 8 epoch,
accuracy trên tập test là **99,87%**.

Rồi tôi thử đúng model đó trên PlantDoc, bộ ảnh chụp ngoài đồng thật, cùng các loại bệnh:

| Tập dữ liệu | Accuracy |
|---|---|
| PlantVillage test (ảnh lab) | 99,87% |
| PlantDoc (ảnh ngoài đồng) | **19,49%** |

Gần như đoán mò. Đây là *domain shift* kinh điển: model học được "chiếc lá trên nền xám
trong phòng lab", không học được "bệnh mốc sương trên lá cà chua". Ngoài đồng có đất, tay
người, nhiều lá chồng nhau, ánh nắng gắt: những thứ model chưa từng thấy.

## Cái nguy hiểm không phải là sai, mà là sai một cách tự tin

Tôi đưa cho model một hình elip màu xanh tự vẽ, không phải lá. Kết quả: *"Soybean healthy,
độ tin cậy 87%"*.

Khi giả lập lượng ảnh ngoài đồng tăng dần từ 0% lên 60%, **độ tin cậy trung bình vẫn đứng yên
ở 1,000**. Nếu chỉ theo dõi confidence như nhiều hệ thống vẫn làm, bạn sẽ không bao giờ biết
model đang hỏng.

Một service tốt cho nông dân không cần biết mọi thứ. Nó cần biết **khi nào nó không biết**,
và nói *"không chắc chắn"* thay vì đoán bừa.

## Dạy model nói "tôi không chắc"

Bài toán này gọi là phát hiện dữ liệu ngoài phân phối (out-of-distribution, OOD). Tôi so sánh
ba cách phổ biến, coi PlantVillage là "quen" và toàn bộ 2.578 ảnh PlantDoc là "lạ":

| Phương pháp | Ý tưởng | AUROC | Ảnh lạ lọt qua (FPR@95%TPR) |
|---|---|---|---|
| Max softmax probability | xác suất cao nhất thấp → lạ | 0,9886 | 3,37% |
| Energy | tính từ logits | 0,9887 | 3,76% |
| **Mahalanobis trên feature** | feature ảnh mới xa mọi lớp đã học → lạ | **0,9988** | **0,43%** |

Hai điều làm tôi bất ngờ:

1. **Energy không tốt hơn softmax** như nhiều bài báo gợi ý; ở ngưỡng 95% còn kém hơn chút.
2. **Nhìn vào bên trong mạng tốt hơn hẳn nhìn vào đầu ra.** Mahalanobis đo khoảng cách từ
   vector feature 512 chiều của ảnh mới tới "đám mây" feature của từng lớp trong tập train.
   Chuẩn hóa L2 feature trước khi tính giảm số ảnh lạ lọt qua từ 3,4% (softmax) xuống 0,4%.

## Đưa vào production: chi tiết mới là phần khó

Có phương pháp tốt trên notebook mới là một nửa. Những quyết định khi deploy quan trọng không kém:

- **Một file, hai đầu ra.** Tôi gộp classifier và phần tính Mahalanobis vào *cùng một file
  ONNX* trả về cả `logits` lẫn `ood_score`. Model và bộ phát hiện không thể lệch phiên bản nhau.
- **Chọn ngưỡng đúng chỗ.** Ngưỡng được chọn trên tập *validation* để giữ 95% ảnh quen, và
  **bằng chính model INT8 sẽ deploy** (lượng tử hóa làm feature xê dịch). Ngưỡng nằm trong
  `ood_threshold.json` đi kèm model, kèm mã hash của model.
- **Lượng tử hóa có chọn lọc.** INT8 cho các lớp convolution (model nhỏ 4 lần, nhanh 2,5 lần
  so với PyTorch), nhưng giữ phần tính Mahalanobis ở FP32 để không làm lệch khoảng cách.

Kết quả trên các tập không dùng để chọn ngưỡng:

| Tập ảnh | Bị trả "uncertain" |
|---|---|
| PlantVillage test (nên được chấp nhận) | 4,5% |
| PlantDoc, ảnh ngoài đồng | 99,5% |
| Ảnh tổng hợp (nhiễu, hình khối, elip xanh) | 100% |
| CIFAR-10 (không có cây) | 100% |

Hình elip xanh giờ được trả `uncertain`.

## Theo dõi drift mà không cần nhãn

Ngoài thực tế ta không có nhãn đúng để tính accuracy hằng ngày. Nhưng ta có **tỉ lệ câu trả lời
"uncertain"**. API ghi log từng request dưới dạng JSON (không lưu ảnh, không lưu tên file) và
xuất metric Prometheus `pds_uncertain_rate`. Một script so tỉ lệ này với mức nền 5% bằng kiểm
định nhị thức và bật cảnh báo khi tăng bất thường. Trong giả lập, cảnh báo bật đúng lúc 30%
lưu lượng là ảnh ngoài đồng, trong khi độ tin cậy vẫn đứng yên ở 1,000.

## Những bài học ngoài kế hoạch

- **Load test tìm ra bug thật.** Endpoint `async def` gọi ONNX Runtime trực tiếp, chặn event
  loop, nên request bị xử lý tuần tự. Thông lượng đứng yên ~90 req/s dù tăng người dùng. Chuyển
  sang threadpool: **193 req/s**, p95 dưới 200 ms ở 32 người dùng đồng thời.
- **Ảnh tiền xử lý phải khớp tuyệt đối.** Lúc train, torchvision resize kiểu BILINEAR; code
  serving ban đầu dùng mặc định BICUBIC của PIL. Lệch nhỏ, nhưng là loại lỗi âm thầm. Tôi
  viết test so sánh trực tiếp hai đường tiền xử lý.
- **Docker gọn hơn 66 lần.** Image serving chỉ cần ONNX Runtime: 106 MB, so với 7 GB nếu
  đóng gói nguyên PyTorch.

## Hạn chế: thật thà với chính mình

- Phát hiện OOD làm service **trung thực, không làm nó chính xác hơn**. Gần như mọi ảnh ngoài
  đồng đều bị trả "uncertain", kể cả ảnh model đoán đúng.
- Một phần thứ bộ phát hiện học được là "ảnh kiểu lab vs ảnh kiểu ngoài đồng", chưa chắc là
  "ảnh dễ vs ảnh khó".
- Bước tiếp theo đúng đắn là train với dữ liệu ngoài đồng, tăng cường nền và ánh sáng, rồi đo
  lại cả accuracy lẫn OOD.

## Thử ngay

- Demo: https://huggingface.co/spaces/hovip1285/plant-disease-service
- Code, báo cáo từng tuần và cách tái lập: https://github.com/hohiphop1234/plant-disease-service

Bài học lớn nhất: một con số 99% trong notebook chưa phải là sản phẩm. Sản phẩm là thứ biết
lúc nào nên nói "tôi không chắc".
