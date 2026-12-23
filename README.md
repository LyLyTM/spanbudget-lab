# spanbudget-lab — Throughput với ngân sách span (active time)

Mô phỏng chính xác quy mô nhỏ (thư viện chuẩn Python, `Fraction`) cho bài
toán trong abstract arXiv:2612.36657, *On Throughput with a Span Budget*
(Adrian Calinescu, Gruia Calinescu, nộp 22/12/2026). Chỉ abstract được
đọc, nên các kết quả của bài báo (không preemption: NP-hard + thuật toán
pseudo-polynomial + FPTAS; có preemption tại biên slot nguyên: APX-hard +
xấp xỉ hằng số thời gian đa thức theo nK — khẳng định của tác giả, chưa
tái lập) **không** được cài lại; lab tái dựng tường minh mô hình và đo
các đối tượng xung quanh bằng oracle chính xác.

## Mô hình tái dựng

- Thời gian chia thành slot đơn vị `0..T-1`. Máy xử lý song song không
  giới hạn số job nhưng chỉ được bật tối đa `K` slot (ngân sách span).
- Mỗi job có release `r`, deadline `d` (dùng slot `r..d-1`), thời gian
  xử lý `p`, gain `w`. Job nhận gain khi xếp được trong tập slot bật
  `S`, `|S| ≤ K`:
  - **preemptive**: `|S ∩ [r, d)| ≥ p`;
  - **nonpreemptive**: `[r, d)` chứa một đoạn `p` slot bật liên tiếp.
- **OPT chính xác** bằng liệt kê tập slot bật, đối chiếu oracle độc lập
  (liệt kê tập con job + span tối thiểu của tập con).
- **LP relaxation** `max Σ w_j y_j` với `Σ x_t ≤ K`, `0 ≤ x_t ≤ 1`,
  `p_j y_j ≤ Σ_{t∈[r_j,d_j)} x_t`, `0 ≤ y_j ≤ 1`, giải chính xác bằng
  simplex `Fraction` (Bland) kèm kiểm chứng khả thi trước khi trả về.
  Bản tăng cường đặt `y_j = 0` khi `p_j > K`.
- Heuristic: greedy biên từng slot, greedy lấp đầy ngân sách, local
  search hoán đổi 1-1, random restart; trường hợp mọi `p = 1` có DP
  khoảng chính xác theo slot bật gần nhất.

## Phát hiện chính (số đo của lab, không phải của bài báo)

- **f(K) gần như không bao giờ lõm**: đường OPT theo ngân sách vi phạm
  tính lõm ở 119/120 instance preemptive và 116/120 nonpreemptive
  (T=10, n=10). Ví dụ tối thiểu f = [0, 1, 12]: slot thứ hai đáng giá
  gấp 11 lần slot đầu vì job gain 10 cần đủ 2 slot — hiệu ứng ngưỡng
  `p ≥ 2` phá vỡ trực giác diminishing returns của bài toán phủ.
- **Greedy biên sụp đổ đúng ở ngưỡng đó**: greedy chỉ thêm slot khi
  biên dương dừng ngay ở tập rỗng nếu mọi job cần `p ≥ 2` (tỉ lệ 0,000
  ở nhiều ô đo; TB chỉ 0,255 khi slack ≤ 6, p ≥ 2). Greedy lấp đầy
  (thêm slot biên lớn nhất kể cả khi biên = 0) cứu một phần
  (0,661 cùng ô) nhưng vẫn xa OPT. Local search 1-swap từ nghiệm
  greedy rỗng cũng kẹt tại chỗ (0,256) vì không một slot đơn lẻ nào
  cho gain dương — cần nhảy qua thung lũng. Random restart 10 lần +
  local search thì gần như chạm OPT trên instance ngẫu nhiên
  (TB 0,995–1,000, min 0,848).
- **Bẫy greedy không bị chặn, và restart cũng thua khi K ≥ 3**: một job
  cần đủ K slot gain M, unit job trả 1 trong cửa sổ của nó và 2 ngoài
  cửa sổ. Greedy và greedy+local đều lấy 2K, OPT = M + K, tỉ lệ
  OPT/greedy tới 250,5 (K=2, M=1000) và tăng tuyến tính theo M.
  Random restart 20 lần tìm được OPT ở K=2 nhưng thua hoàn toàn ở
  K = 3, 4, 5: xác suất một restart rơi đúng tập K slot của job lớn
  quá nhỏ và 1-swap không leo qua được thung lũng gain 0.
- **Premium của preemption cần slack**: khi mọi job tight
  (cửa sổ = p) hai biến thể trùng nhau tuyệt đối (premium đúng 1,000
  mọi instance — job xếp được khi và chỉ khi cả cửa sổ được bật).
  Slack ≤ 2 cho premium TB 1,023, max 1,243; slack ≤ 6 TB 1,028,
  max 1,222. Xây dựng tường minh (unit job trên slot chẵn + một job
  cần K slot bất kỳ gain K) cho premium đúng
  2K/(K + ⌈K/2⌉): bằng 4/3 khi K chẵn, tiến tới 4/3 từ dưới khi K lẻ
  (1,200 tại K=3, 1,273 tại K=7) vì đoạn liên tục dài K chứa tối đa
  ⌈K/2⌉ slot chẵn, còn preemption gom đủ K slot chẵn rời rạc.
- **LP yếu trả tiền cho job bất khả thi, gap không bị chặn**: job
  `p = K+1` không bao giờ xếp được nhưng LP yếu vẫn trả tới `K/p` gain
  của nó; m job như vậy cho LP yếu = 1 + 0,8m so OPT = 1
  (m=100: 81 so 1). Chỉ một ràng buộc tăng cường `y_j = 0` khi
  `p_j > K` đã cắt gap trên instance tight ngẫu nhiên từ TB
  1,80–1,90 (max 3,41) xuống TB 1,41–1,47 (max 2,22).
- **Gap LP tăng cường co theo slack**: slack ≤ 0: TB 1,243, max 1,607
  (hai biến thể bằng nhau); slack ≤ 2: 1,186/1,456 preemptive,
  1,235/1,747 nonpreemptive; slack ≤ 6: 1,081/1,268 và 1,105/1,312.
  Ví dụ gap cổ điển T=3, K=2, hai job tight dài 2 chồng nhau: LP = 3/2
  chính xác, OPT = 1, và nghiệm LP tối ưu không duy nhất
  ((1/2,1,1/2), y=(3/4,3/4) và đỉnh (1,1,0), y=(1,1/2) đều tối ưu).
- **Trường hợp p = 1 giải chính xác bằng DP khoảng**: chọn slot t sau
  slot s chỉ phủ mới các job có `r > s` và `r ≤ t < d` (cửa sổ là
  khoảng nên job chứa t với `r ≤ s` đã chứa s). DP khớp liệt kê mọi
  instance kiểm tra và chạy T=120, n=300, K=30 trong 0,23 giây, nơi
  liệt kê C(120,30) bất khả thi. Ngay cả ở p = 1 greedy vẫn dưới tối
  ưu ở 11/100 instance (xấu nhất 0,943) — bài toán phủ khoảng cần DP,
  không cần greedy.
- **Quy mô liệt kê**: active set T=18, K=9 là C(18,9) = 48.620 tập,
  1,84 giây; oracle tập con job n=12 là 4.096 tập con kèm bài toán
  min-span mỗi tập, 0,14 giây. Hai oracle khớp nhau trên mọi instance
  kiểm tra (25 instance × mọi K × hai biến thể).

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test, ~12 giây
python3 -m benchmarks.bench             # 8 bảng, ~42 giây
```

## English summary

Exact small-scale reconstruction of throughput maximization under a span
(active-time) budget, from the abstract of arXiv:2612.36657 only.
Optima by active-set enumeration cross-checked against a job-subset /
minimum-span oracle; the fractional relaxation solved exactly with a
Fraction simplex. Findings: the OPT-versus-budget curve is non-concave
on 119/120 random instances (threshold effect of jobs needing p >= 2
slots); marginal greedy collapses to zero when every job needs at least
two slots, and a one-job trap makes its ratio unbounded while 1-swap
local search and random restarts also fail for K >= 3; the preemption
premium is exactly 1 for tight jobs, averages about 1.03 with slack,
and reaches 4/3 in an explicit construction; the naive LP pays
impossible p > K jobs and has unbounded gap, while one strengthening
constraint cuts the tight-instance gap from about 1.85 to about 1.45;
the unit-processing case admits an exact interval DP (T=120, n=300,
K=30 in 0.23s) where greedy is still suboptimal on 11/100 instances.

## Giấy phép

MIT.
