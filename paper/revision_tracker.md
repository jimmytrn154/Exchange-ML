# Theo dõi chỉnh sửa manuscript cho EMBC 2027

File này ghi các kế hoạch chỉnh sửa `manuscript.tex` đang được thảo luận, trước khi thực hiện. Đây không phải nơi báo kết quả thí nghiệm: kết quả vẫn ở `__docs__/progress.md`. Sau khi một mục được làm xong, ghi ngày, commit và cách đã kiểm tra.

**Trạng thái:** `Mở` (đã phát hiện, chưa quyết) · `Đã quyết` (đã chọn cách làm, chưa sửa) · `Đang làm` · `Xong` · `Bỏ` (ghi lý do).

Cập nhật lần cuối ngày **14/12/2026**. Xem [bản PDF hiện tại](manuscript.pdf) và [kết quả kiểm tra](#kiểm-tra-ngày-14122026).

## Mốc thời gian

- Hạn nộp full paper EMBC 2027: **24/01/2027, 23:59 AoE**. Không gia hạn.
- Cổng nộp bài: https://cmsworkshops.com/EMBC2027/papers.php

## Tổng quan

| ID | Hạng mục | Mức độ | Trạng thái |
|---|---|---|---|
| T1 | Giới hạn 4+1 trang | Chặn nộp bài | Xong |
| T2 | Tối đa 20 references | Chặn nộp bài | Xong |
| T3 | Công bố việc dùng AI trong Acknowledgment | Chặn nộp bài | Đang làm (chờ tác giả xác nhận) |
| T4 | Tên tác giả và đơn vị | Chặn nộp bài | Mở (chờ thông tin tác giả) |
| T5 | Template IEEE conference | — | Xong (không cần sửa) |
| N1 | Câu "internal study protocol" | Nên sửa | Xong |
| N2 | Ghi chú trong reference `abbc` | Nên sửa | Xong |
| A1 | Cỡ chữ CI trong Table II | Lưu ý | Xong |
| A2 | Kiểm tra khổ giấy US letter khi build | Lưu ý | Xong |
| A3 | Reciprocal reviewer | Thủ tục nộp bài | Mở (chờ chỉ định hoặc miễn) |
| A4 | Tài liệu dự án còn ghi số trang cũ | Lưu ý | Xong |
| F0 | Cỡ chữ trong cả ba hình dưới 8 pt | Nên sửa | Đang làm (còn Fig. 1) |
| F1 | Fig. 1: panel c lặp lại phương trình; bar nhỏ khó đọc | Nên sửa, gắn với T1 | Mở (hoãn theo yêu cầu) |
| F2 | Fig. 2: bốn panel bị nén; panel a và d ít thông tin | Nên sửa, gắn với T1 | Xong |
| F3 | Fig. 3: màu mảnh xương trùng màu score; omission khó thấy | Nên sửa | Xong |
| F4 | Màu không nhất quán giữa các hình | Nên sửa | Xong |

## Kiểm tra ngày 14/12/2026

Bản làm việc trên nhánh `refine`, sau commit `ae0d8d9`. Các thay đổi ngày 14/12 chưa được commit. Chưa nộp bài.

- **T1, T2, A1, A2.** Đã build bằng Tectonic 0.17.0 và `bash paper/build.sh`. Kiểm tra cả 5 trang US Letter (612 × 792 pt). Conclusion kết thúc ở trang 4. Trang 5 chỉ gồm Acknowledgment và 20 references. Đủ 20 khóa trích dẫn, không có tham chiếu thiếu hoặc dòng tràn cột. CI trong Table II dùng cùng cỡ chữ với giá trị ước lượng. Log có cảnh báo thay font TU/ptm khi tải IEEEtran. Đã kiểm tra font nhúng trong PDF và không có Type 3. Kiểm tra lại phân trang sau khi điền tác giả.
- **N1, N2.** Methods III-D dùng “specified before held-out evaluation”, phù hợp với [config](../configs/stage3_h1_v2.json). Chưa xác minh đăng ký trước chính thức. Citation ABBC giữ repo và commit upstream, Methods ghi rõ có patch. Đã đối chiếu DOI và tên bộ dữ liệu với [Zenodo](https://zenodo.org/records/19732767).
- **F0–F4.** Fig. 1 giữ nguyên PDF do thiếu `039_1.npz`. Fig. 2 chuyển về một cột, giữ hai panel về normalization và ranking, đủ 200 điểm trên từng đường cong. Phản ứng của 452 can thiệp và các tương quan chính nằm trong Results. Fig. 3 giữ nguyên hai ca và lát cắt, đổi màu mảnh và thêm đường viền tham chiếu nét đứt cho xương cùng. Overlay vẫn lấy từ PNG lưu sẵn. Nhãn chính Fig. 2–3 dùng 8,1 pt, chỉ số dưới trong công thức nhỏ hơn. Không còn panel gán sai màu cho grouping.
- **Số liệu.** Từ gốc repo, chạy `python scripts/paper_figures/check_tables.py`. Đã tái tính 42 AURC của Table I, 3 mean risk và 15 chênh lệch của Table II, đối chiếu 30 cận CI với [CSV](../outputs/evaluator_sensitivity_v1/paired_differences.csv). Đã sửa 4 số làm tròn ở Table II. Đã kiểm tra riêng các đường cong bằng `aurc_check.py`. Với 10.000 lần bootstrap CT theo scan type, seed 20261119, CI hậu nghiệm cho grouping trừ count là [−0,00617, 0,03915], làm tròn thành [−0,006, 0,039]. Không đổi kết luận. Không chạy lại training hoặc inference.
- **A4.** Đã đồng bộ README và tài liệu hiện hành. Giữ nguyên hồ sơ lịch sử trong archive theo thời điểm lập.
- **T3, T4, A3 còn mở.** Đã ghi tác vụ của OpenAI Codex trong Acknowledgment. Nhóm tác giả cần xác nhận đầy đủ mức dùng AI trước đây, kể cả Fig. 1 và code thí nghiệm, rà soát bản thảo, điền tác giả, đơn vị và corresponding author, chỉ định reviewer đủ điều kiện hoặc khai báo miễn. [Hướng dẫn EMBC](https://embc.embs.org/2027/author-guidelines/) và [cổng nộp](https://cmsworkshops.com/EMBC2027/papers.php) được đối chiếu ngày 14/12. Cổng giới hạn mức dùng LLM, cấm giao toàn bộ một mục hoặc phần đáng kể của bài cho LLM và yêu cầu tác giả kiểm tra nội dung cùng mã nguồn. Chưa xác định hình thức ẩn danh từ các trang công khai.

## Rà soát ban đầu ngày 12/12/2026

Các mục chi tiết bên dưới ghi nhận bản 6 trang trước khi sửa. Dùng bảng tổng quan và kết quả kiểm tra phía trên để theo dõi trạng thái mới nhất.

### Template và quy định EMBC 2027

Nguồn: [Author Guidelines](https://embc.embs.org/2027/author-guidelines/), [Call for Papers](https://embc.embs.org/2027/papers/), [FAQ](https://embc.embs.org/2027/about/faqs/), truy cập ngày 12/12/2026.

### T5. Template: đúng, không cần sửa

- EMBC 2027 dẫn tới [template conference chính thức của IEEE](https://www.ieee.org/conferences/publishing/templates).
- Manuscript dùng `\documentclass[conference]{IEEEtran}`. File `IEEEtran.cls` (V1.8b) có SHA-256 trùng với class trong gói template IEEE 06/2024: `c972aca1…0f55`.
- Không có `geometry` và không chỉnh lề hay giãn dòng. Không còn guidance text của template.
- `mathptmx` chỉ đổi font toán sang Times, cùng họ font với thân bài. Rủi ro thấp; chỉ bỏ nếu muốn khớp tuyệt đối với template mẫu.

### T1. Giới hạn 4+1 trang

- **Quy định:** trang 1–4 chứa toàn bộ nội dung kỹ thuật (text, hình, bảng, phương trình). Trang 5 **chỉ** chứa acknowledgment và references. Vượt giới hạn sẽ bị desk-reject.
- **Hiện trạng:** PDF có 6 trang. Nội dung kỹ thuật kéo dài tới trang 6: phần cuối Limitations và toàn bộ Conclusion.
- **Cần cắt:** khoảng 1,3–1,5 trang nội dung kỹ thuật.
- **Không mua thêm trang được** (kiểm tra 12/12/2026): các năm trước EMBC cho nộp 4–7 trang và thu over-length fee cho mỗi trang vượt 4. Năm 2027, mọi nguồn chính thức (Author Guidelines, Call for Papers, FAQ, CFP PDF) chỉ ghi giới hạn 5 trang "strict", không nhắc tới extra page fee, và bài vượt độ dài bị desk-reject. Nếu vẫn muốn chắc chắn, hỏi secretariatembc27@embs.org.
- **Hướng đề xuất, chưa quyết:**
  - [ ] Thu Fig. 1 hoặc Fig. 2 từ hai cột xuống một cột, hoặc gộp hai hình.
  - [ ] Rút gọn Related Work.
  - [ ] Bỏ hoặc thu gọn mục RibFrac boundary check (Methods III-F và đoạn trong Results IV-F). Kết quả này không kiểm định được structural ranking.
  - [ ] Gom các phân tích hậu nghiệm (fragment count, fixed budget, enrichment) thành câu ngắn.
  - [ ] Sau khi cắt, chạy lại kiểm tra số liệu để mọi con số còn lại vẫn khớp nguồn. Bộ kiểm tra cũ là 58/58 PASS.
- **Ràng buộc khi cắt:** giữ primary criterion, các kết quả âm tính hoặc hỗn hợp (grouping-only tốt hơn $D_{\rm joint}$, femur CI cắt 0, phụ thuộc định nghĩa failure, ca bỏ sót chung) và limitations. Không đổi primary sau khi đã xem kết quả.

### T2. Tối đa 20 references

- **Hiện trạng:** 25 references. Cần bỏ ít nhất 5.
- References và acknowledgment phải nằm gọn trong trang 5.
- **Ứng viên cần thảo luận:**
  - [ ] Các reference chỉ xuất hiện ở Related Work.
  - [ ] Reference `abbc`, xem thêm N2.
  - [ ] `jin2020` (RibFrac), nếu bỏ mục RibFrac ở T1.

### T3. Công bố việc dùng AI

- **Quy định:** Acknowledgment phải nêu (i) tên tool hoặc model, (ii) **các section** có nội dung do AI tạo, (iii) phạm vi và mức độ hỗ trợ. Áp dụng cho text, hình, ảnh và code. Không khai báo bị coi là misconduct và dẫn tới reject ngay.
- **Hiện trạng:** *"Generative AI tools were used: OpenAI Codex for drafting and manuscript revision."* Thiếu (ii); (iii) chưa đủ cụ thể.
- **Cần quyết:** danh sách đầy đủ các tool AI thực sự đã dùng, section nào và cho việc gì (viết text, code phân tích, tạo hình).

### T4. Tên tác giả

- **Hiện trạng:** "Anonymous authors".
- Hướng dẫn 2027 không nói review là double-blind; EMBC 2025 là single-blind. EMBC yêu cầu khai báo tất cả tác giả (tối đa 35) và một corresponding author.
- **Cần làm:** điền tác giả và đơn vị. Kiểm tra trên cổng nộp bài xem năm 2027 review theo kiểu nào.

## Internal naming (bản 12/12)

Đã kiểm tra ngày 12/12/2026 trong `manuscript.tex`, hai file bảng, `references.bib` và chữ trong ba hình.

**Không còn mã nội bộ nào:** claim IDs (C1a…C4), experiment IDs (E1–E6), Stage, H1, G2, F1–F9, tên score nội bộ (FA-v1/v2, presence, partition-v1/v2, P1, G, Q1/Q2), v3/v4, `member_0X`, case IDs, seeds, Slurm job IDs, đường dẫn và tên manifest.

### N1. Câu "internal study protocol"

- Vị trí: `manuscript.tex`, mục III-D: *"The primary criterion, fixed in the internal study protocol before held-out evaluation, …"*
- Vấn đề: reviewer có thể hỏi protocol này nằm ở đâu. `progress.md` ghi chưa xác minh formal preregistration hoặc timestamped commit trước held-out.
- Hướng: viết lại trung tính và đúng sự thật, ví dụ "specified before held-out evaluation". Không dùng từ "preregistered".

### N2. Ghi chú trong reference `abbc`

- Vị trí: `references.bib`, entry `abbc` (reference [22] trong PDF hiện tại).
- Vấn đề: ghi chú *"project patch and environment recorded with artifacts"* trỏ tới artifacts không công khai.
- Hướng: giữ tên repo upstream và commit, bỏ hoặc sửa phần ghi chú. Liên quan T2.

### Không cần sửa

- "internal matching (IoU ≥ 0.1)" ở mục III-F: có nghĩa là khác với evaluator chính thức của RibFrac, đọc hiểu được.
- "fourth model": tên đã được diễn giải cho model Stage 2.

## Figures (bản 12/12)

Rà soát ngày 12/12/2026. Dùng checklist "VLM figure verification" của plugin academic-research-skills (mục Visual Quality và Fonts) và đọc trực tiếp ba file PDF trong `paper/figures/` cùng các script trong `scripts/paper_figures/`.

**Đã đạt:** palette Okabe-Ito an toàn cho người mù màu; font Times khớp với thân bài; chữ nhúng dạng vector (`pdf.fonttype 42`); không có 3D hay chart junk; panel letter thống nhất; mọi hình đều dựng lại được từ script và dữ liệu đã lưu.

**Điều kiện dựng lại hình:**
- Máy local chưa có `matplotlib`.
- Input của Fig. 1 (`outputs/paper_figures_v1/039_1.npz`) không có trong repo local.
- Fig. 3 đang dựng lại overlay từ các PNG của E5, nên độ phân giải thấp hơn ảnh gốc.
- CSV cho Fig. 2 có sẵn trong `outputs/stage3_h1_v2/`.
- Kết luận: Fig. 2 sửa được ngay ở local sau khi cài matplotlib. Fig. 1 và Fig. 3 nên dựng lại trên server, hoặc chép input về trước.

### F0. Cỡ chữ dưới 8 pt (cả ba hình)

- `style.py`: font chung 7.5 pt, tick 7 pt, legend 6.8 pt.
- Nhiều nhãn còn nhỏ hơn: chú thích phụ 6.2 pt, các ô ma trận ở Fig. 1c 5.3 pt, nhãn thước "30 mm" 5.8 pt.
- Checklist của plugin đánh fail với chữ dưới 8 pt; IEEE khuyến nghị khoảng 8–10 pt.
- Hướng: nâng sàn lên khoảng 7.5–8 pt. Muốn vậy phải bớt nội dung trong hình, không thể chỉ phóng to chữ (xem F1, F2).

### F1. Fig. 1 (concept, rộng hai cột)

- Panel c là sơ đồ khối nhắc lại Eq. (1)–(3) ở Methods, chiếm khoảng 30% bề ngang. Ma trận contingency 5.3 pt không đọc được.
- Bốn bar chart nhỏ dưới panel b: giá trị 0 không có bar, nên phải đọc số. Màu $wQ_{\rm vox}$ (vermilion) và $wQ_{\rm joint}$ (amber) khá gần nhau.
- Dòng chữ xám "terms vs. reference, computed on the whole 3D bone" đứng lẻ dưới panel a, thứ bậc thị giác yếu.
- **Phương án:**
  - (i) Bỏ panel c và để phương trình đảm nhận. Panel a–b khi đó giảm chiều cao, hoặc chuyển về rộng một cột.
  - (ii) Thay bốn bar chart bằng một bảng nhỏ 3×4 hoặc dot plot chung trục.

### F2. Fig. 2 (evidence, rộng hai cột)

- Bốn panel nằm trong khoảng 2 inch chiều cao, khá chật. Legend của panel c chen giữa panel c và d.
- Panel a là bảng nhị phân 0%/100%. Toàn bộ nội dung đã nằm trong một câu Results ("all 452 interventions…"), nên mật độ thông tin thấp.
- Panel d có 5 bar mỗi nhóm, không có legend riêng ("colors as in (c)"), không có giá trị số. Các giá trị ρ cũng đã có trong text ở mục IV-E.
- Panel c là kết quả chính. Đoạn đầu đường cong (vài bone đầu tiên) dao động mạnh, nhất là mean entropy; trực quan dễ gây nhiễu nhưng đúng dữ liệu, không được cắt.
- **Phương án:**
  - (i) Bỏ panel a và d, chuyển nội dung vào text. Giữ b và c thành một hình rộng một cột; tiết kiệm nhiều nhất cho T1.
  - (ii) Giữ đủ bốn panel nhưng đổi d thành dot plot có nhãn trực tiếp và dời legend của c vào trong vùng vẽ.

### F3. Fig. 3 (ví dụ, rộng một cột)

- Fragment overlay dùng xanh dương và tím. Đây cũng là màu của coverage $A$ và $D_{\rm vox}$ trong Fig. 1–2, nên người đọc có thể nhầm ý nghĩa màu.
- Panel b (omission): vùng bị bỏ sót không được đánh dấu. Người đọc phải tự so với Reference. Có thể thêm viền nét đứt của reference trên các member, giống cách Fig. 1 vẽ "Removal".
- Có khoảng trắng thừa giữa hai hàng. Ảnh hơi mờ vì overlay được dựng lại từ PNG.

### F4. Màu không nhất quán

- Ở Fig. 1 và Fig. 2c, vermilion là $wQ_{\rm vox}$ và amber là $wQ_{\rm joint}$.
- Ở Fig. 2a, cột $wQ_{\rm joint}$ lại tô vermilion.
- Hướng: một score dùng đúng một màu trong mọi hình.

### Ràng buộc khi sửa hình

- Không đổi dữ liệu, không cắt bớt đường cong, không chọn lại ví dụ: các ví dụ được chọn theo rule định trước.
- Sau khi dựng lại, kiểm tra AURC trong legend khớp Table I (`aurc_check.py`) và cập nhật caption cho khớp hình mới.

## Lưu ý khác (bản 12/12)

- **A1.** CI trong Table II dùng `\scriptsize`. Không vi phạm template nhưng khó đọc khi in; không giảm cỡ chữ thêm khi thu gọn.
- **A2.** IEEEtran mặc định dùng US letter. Kiểm tra khổ giấy khi build bằng `bash paper/build.sh`.
- **A3.** Mỗi bài phải chỉ định một tác giả đủ điều kiện làm reciprocal reviewer cho EMBC 2027, hoặc khai báo được miễn.
- **A4.** `__docs__/progress.md` ghi PDF 5 trang, `paper/README.md` ghi 6 trang, và archive dùng quy định cũ của EMBC 2025 (4–7 trang). Cập nhật các tài liệu này sau khi chốt bản 4+1.

## Nhật ký quyết định

| Ngày | Mục | Quyết định | Người quyết |
|---|---|---|---|
| 12/12/2026 | T5 | Giữ template hiện tại; class trùng với gói IEEE 2024 | — |
| 14/12/2026 | T1, T2 | Giữ RibFrac ở dạng ngắn, rút Related Work và các phân tích phụ. Giữ toàn bộ 12 scores và count hậu nghiệm. | Bản chỉnh sửa của Codex |
| 14/12/2026 | F1 | Hoãn dựng lại Fig. 1 | Tác giả |
| 14/12/2026 | F2, F3, F4 | Fig. 2 theo phương án (i), Fig. 3 giữ hai ví dụ đã chọn | Bản chỉnh sửa của Codex |
