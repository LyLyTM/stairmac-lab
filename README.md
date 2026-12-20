# stairmac-lab — Công thức tích từng cặp xen dấu cho đa thức Macdonald bậc thang

Mô phỏng chính xác bài báo **Ziyang Jiang, Naihuan Jing, "Alternating pair
product formulas for staircase Macdonald polynomials"** (arXiv:2612.27794,
nộp 17/12/2026).

Với `δ_N = (N−1, …, 0)` và kernel thuần nhất `K(x, y)` bậc `m+1`, đặt

```
G_N(K) = Alt_N(∏_{i<j} K(x_i, x_j)) / ∏_{i<j} (x_i − x_j).
```

Bài báo phân loại mọi đường cong `C` trong mặt phẳng `(q, t)` và mọi kernel
`K` (với `[x^{m+1}]K = 1`) sao cho `G_N(K) = c_N · P_{mδ_N}|_C` với mọi
`N`, trong đó `P` là đa thức Macdonald monic:

- **Đường cong**: `t = q` và `t = 1` với mọi `m`; thêm `t = −1` và
  `qt³ = 1` khi `m = 1`; thêm `D_m` (`t²q^{m−1} = 1` nếu `m` chẵn,
  `tq^{(m−1)/2} = −1` nếu `m` lẻ) khi `m ≥ 2` (Theorem 1.1).
- **Kernel**: trên `t = q` và `D_m`, `K_{e,β} = ((x−y)p(x,y)/(x^e−y^e))·(x^e−βy^e)`
  với `p` là tích từng cặp của `P` trên đường cong đó, `e | m+1` (tương ứng
  `e | gcd(2, m+1)`), `β = 1` hoặc `β` không phải căn đơn vị; trên `t = 1`
  kernel duy nhất `x^m(x−y)`; trên `qt³ = 1` hai kernel
  `(x−ty)(x−t^{−2}y)` và `(x−t^{−1}y)(x−t²y)` (bảng (1.6)).
- **Hệ số**: `c_N = C_N(d) = ∏_{j=1}^N Σ_{h<j} (−d)^h` với `d = [y^{m+1}]K`
  (Lemma 2.3); điều kiện ở hạng `N = 2,3,4,5` đã đủ và hạng 5 là cần
  (Theorem 1.2).
- **Tính nguyên**: trên mỗi đường cong có tham số `u` sao cho
  `P_{mδ_N}|_C ∈ Z[u+u^{−1}][X]` (Theorem 1.3).
- **Phân hoạch đích tùy ý**: chỉ các bậc thang dịch chuyển
  `λ_i^{(N)} = (m−2a)(N−i) + a(N−1)` với `a` lớn nhất sao cho `(xy)^a | K`
  (Corollary 1.4).

## Cài đặt và chạy

Chỉ dùng thư viện chuẩn Python ≥ 3.10.

```bash
python3 -m unittest discover -s tests -v   # 22 test (~54 giây)
python3 benchmarks/bench_stairmac.py        # 15 bảng benchmark (~83 giây)
```

## Nội dung

`stairmac_lab/core.py` cài đặt số học chính xác trên ba vành hệ số:
`Fraction`, vành Laurent `Z[u, u^{−1}]` (lớp `Laurent`) và trường bậc hai
`Q(√−2)` (lớp `Quad`, cho ví dụ hạng 5 của bài báo):

- đa thức nhiều biến, phản đối xứng hoá `Alt_N`, chia đúng cho Vandermonde;
  khai triển Schur của `G_N(K)` đọc trực tiếp từ đơn thức của tích từng cặp
  (`[x^{λ+δ_N}] Alt_N(∏K)` là hệ số của `s_λ`), không cần khai triển
  phản đối xứng hoá đầy đủ;
- mọi họ kernel trong bảng (1.6): `K_{e,β}` trên `t = q` và `D_m`
  (tham số hoá `(q,t) = (u², u^{1−2k})` / `(u, −u^{−s})`), `x^m(x−y)` trên
  `t = 1`, hai kernel trên `qt³ = 1` (`t = u`, `q = u^{−3}`);
- phương trình riêng Macdonald `M_1 f = E_λ f`: kiểm chứng dạng đồng nhất
  thức đa thức chính xác ở cỡ nhỏ và tại điểm hữu tỉ chính xác ở hạng 5,
  nên Lemma 2.1 nhận diện `f` với `P_{mδ_N}|_C`;
- công thức một hàng (2.2) `P_{(m)}(x,y;q,t)`, phân rã rẽ nhánh Lemma 2.3,
  bậc thang dịch chuyển Corollary 1.4.

Kiểm chứng Laurent-chính xác chạy ở hạng `N ≤ 4`; hạng 5 trên `D_m` kiểm
tại điểm hữu tỉ chính xác `u = 2` của đường cong (cùng một đồng nhất thức
đa thức, chuyên biệt hoá).

## Phát hiện chính (benchmark 15 bảng)

- **Mọi họ kernel liệt kê khớp tuyệt đối**: 184 đồng nhất thức `(e, β, N)`
  trên `t = q` (`m ≤ 5`), 48 trên `D_m` Laurent-chính xác, hạng 5 tại
  `u = 2` cho `m ≤ 4`, hai kernel `qt³ = 1` cho cùng một `P_{δ_N}|_C`
  `N ≤ 5`, hệ số Schur/monomial đều thuộc `Z[u+u^{−1}]` từng hệ số một.
- **Ví dụ hạng 5 tái lập tuyệt đối**: kernel của bài báo với
  `d = (1+2√−2)/3` thỏa `G_N = C_N(d)m_{δ_N}` ở `N = 2,3,4`, sai ở `N = 5`
  với đúng 3 hạng Schur và `[s_{(3,3,2,1,1)}] = −36/11` như bài báo; ở
  `N = 6` hiệu đã có 13 hạng.
- **Hạng thấp một mình không đủ**: quét lưới nửa nguyên `K = x²−Axy+By²`
  chống đích `t = 1`: hạng 3 cho 3 nghiệm `(A,B) = (−2,0), (1,0), (1,3/2)`,
  chỉ `(1,0)` (tức `x(x−y)`) sống sót qua hạng 4 — hai kernel giả mạo bị
  loại đúng như tinh thần Theorem 1.2.
- **Cản trở tích từng cặp trên `t = 1` phình nhanh**: tỉ số
  `2^{C(N,2)}/N!` tại điểm `(1,…,1)` là 1,33 / 2,67 / 8,53 / 45,5 / 416
  ở `N = 3..7` — công thức tích từng cặp cho `P` (Theorem 3.1) chết ngay
  từ hạng 3 và chết ngày càng xa.
- **Kernel liệt kê cô lập**: nhiễu một hệ số của kernel `t = q` (`m=2`,
  `N=4`) cỡ `ε` gây lệch Schur L1 ≈ `1074ε` (tuyến tính, hằng số lớn);
  ngoài tham số `β` không có họ liên tục nào quanh kernel đúng.
- **`C_N(d)` triệt tiêu đúng lúc căn đơn vị**: `β = 1` cho `N!`, `β = −1`
  cho 0 từ `N = 2`; `β = 2` tăng siêu giai thừa (1, 3, 21, 315, 9765, …).
- **Hệ số Schur phình theo `m` chẵn**: trên `D_m`, `max |hệ số|` là
  15/16/22 ở `(m,N) = (2,4)/(3,4)/(5,3)` nhưng 756 ở `(4,4)` và 250 ở
  `(6,3)`; trên `qt³ = 1` số hạng Schur là 1, 2, 4, 9 ở `N = 2..5`,
  hệ số lớn nhất 38 — tính nguyên `Z[u+u^{−1}]` giữ nguyên dù hệ số lớn.
- **Phương trình riêng phân biệt đường cong**: dư `M_1 f − E f` bằng 0 tại
  mọi điểm hữu tỉ kiểm tra trên `D_m` (`m ≤ 4`, hạng 5), nhưng bằng
  `2867/2` tại một điểm ngoài `D_2` — tích từng cặp chỉ là hàm riêng
  đúng trên đường cong đã phân loại.

## English summary

Exact simulation of Jiang–Jing (arXiv:2612.27794): classification of
curves and kernels giving alternating pair product formulas
`G_N(K) = c_N P_{mδ_N}|_C` for staircase Macdonald polynomials. All listed
kernel families (`t=q`, `t=1`, `D_m`, `qt³=1`) are verified exactly over
`Fraction`, the Laurent ring `Z[u,u⁻¹]`, and `Q(√−2)`; the paper's
rank-5-necessity counterexample is reproduced with
`[s_{(3,3,2,1,1)}] = −36/11`, integrality in `Z[u+u⁻¹]` is checked
coefficient by coefficient, and the Macdonald eigen-equation identifies
the pair products with the restricted Macdonald polynomials. Standard
library only; 22 tests, 15 benchmark tables.
