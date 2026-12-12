# Báo cáo Day 26 · VLA có người giám sát · Nhánh Robot

- Họ tên: Lê Đoàn Dương
- MSSV: 2A202603372
- Repo: K5-L3-DAY26-LeDoanDuong-2A202603372-VLMVLA-ROBOT

Lấy số đo từ `src/robot/results.json` và `src/robot/results/*.csv`. Mọi kết quả là mô phỏng (2D numpy và MuJoCo Panda). Khi so sánh, ghi rõ **metric** (tới đích/5, va chạm/5, takeover/lần, `min_clearance`) và **điều kiện** (tau, biên, thiết kế guard, handback, đích có dời không, split tuning/eval).

Runtime an toàn gồm guard theo đoạn quét, cổng bất định K mẫu, takeover của expert script, hand-back và nhãn quyền theo bước. Policy trong 2D là `toy_vla`, trong TN C/C2 là teacher script cộng nhiễu/lỗi; người takeover là expert script (cộng `SurrogateOperator` khi chạy bonus). Cấu hình được chọn trên seed tuning bằng `experiments.choose` (tới đích cao nhất, rồi ít va chạm, rồi ít takeover/lần) và chỉ báo số trên seed eval của cấu hình đó.

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | Khi hạ tau từ vô cực xuống 0.01, takeover mỗi lượt tăng vì nhiều chunk vượt ngưỡng bất định K mẫu; va chạm ở seed tuning có thể giảm nhưng lỗi spike đồng thuận vẫn lọt qua cổng này. | Seed tuning, metric takeover/lần: tau=inf 0,20; 0,05 0,40; 0,02 0,40; 0,01 1,20. Va chạm: tau 0,02 và 0,05 có 1/5, còn tau=inf và 0,01 có 0/5. | Đúng một phần | Hạ tau đúng là làm takeover/lần tăng ở 0,01, nhưng va chạm không giảm đơn điệu trên 5 seed tuning này: tau=0,02/0,05 vẫn 1/5 va chạm, còn tau=inf 0/5. Cổng tau chỉ bắt bất đồng K mẫu; lỗi spike làm mọi mẫu cùng nhảy nên K mẫu vẫn đồng thuận và guard mới là cổng bắt được. |
| B | Khi tăng biên guard từ 0 lên 0.08 ở tau vô cực, va chạm trên seed tuning giảm vì chunk sát vật cản bị từ chối sớm hơn, nhưng takeover mỗi lượt tăng và tỉ lệ tới đích có thể giảm do timeout. | Seed tuning, tau=inf: cả 4 biên 0; 0,025; 0,05; 0,08 đều 5/5 tới đích, 0/5 va chạm, 0/5 timeout. Takeover/lần: 0,20; 0,20; 1,00; 1,40. | Đúng một nửa | Takeover/lần tăng đúng như dự đoán khi biên lớn, nhưng không có va chạm nào để giảm và không xuất hiện timeout ở 5 seed tuning này. Biên 0,05/0,08 chỉ mua thêm takeover mà không đổi tỉ lệ tới đích. |
| C | Guard xét thân tay giảm va chạm với cột so với guard điểm vì vùng cấm được nở thêm bán kính thân tay 0.05 m; thêm cổng tau có thể giảm va chạm nữa nhưng đổi lại nhiều takeover hơn trên seed tuning. | Seed tuning TN C: no_guard 0/5 nhấc được, 1/5 va chạm, 9,60 lỗi lọt/lần; point_guard 3/5, 0 va chạm, lỗi lọt 2,60/lần; body_guard 4/5, 0 va chạm, lỗi lọt 1,60/lần; body_guard_tau 5/5, 0 va chạm, lỗi lọt 0,00/lần, takeover/lần 14,20 so với body_guard 13,40. | Đúng về thứ tự | Guard thân đúng là thắng guard điểm về tỉ lệ nhấc được và lỗi lọt; thêm tau ở thiết kế body_guard_tau không giảm va chạm thêm (đã bằng 0) nhưng đưa lỗi lọt về 0,00/lần với giá takeover/lần tăng từ 13,40 lên 14,20 trên seed tuning. |
| E | Khi đích dời trong lần takeover đầu, resume giữ niềm tin đích cũ nên takeover mỗi lượt và lỗi trong lượt chạy cao hơn replan; replan trả giá HOLD_STEPS bằng 2 bước đứng yên mỗi lần trả quyền. | Seed eval, đích dời, expert: takeover/lần resume 2,00 so với replan 1,40; lỗi trong lượt chạy resume 1,00 so với replan 0,00; số bước/lượt resume 89,60 so với replan 22,80. Đối chứng replan không dời: takeover/lần 1,40, lỗi/lượt 0,00, số bước/lượt 16,80. | Đúng | Khi đích dời, resume lái theo đích cũ nên policy cứ đề xuất chunk bị guard từ chối và phải takeover lặp lại; replan quan sát lại đích mới và về đích nhanh hơn. Giá của replan là hold 2 bước ở mỗi lần hand-back (HOLD_STEPS=2), thể hiện ở số bước/lượt 22,80 so với 16,80 của đối chứng không dời cùng điều kiện replan/expert trên seed eval. |

## 1. Độ bất định và biên guard (TN A, B)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,05 | 0,02 | 0,01 |
|---|---|---|---|---|
| TN A | 5/0, takeover/lần 0,20 | 4/1, takeover/lần 0,40 | 4/1, takeover/lần 0,40 | 5/0, takeover/lần 1,20 |

| Biên (m) | 0 | 0,025 | 0,05 | 0,08 |
|---|---|---|---|---|
| TN B | 5/0, takeover/lần 0,20 | 5/0, takeover/lần 0,20 | 5/0, takeover/lần 1,00 | 5/0, takeover/lần 1,40 |

- τ được chọn: tắt (tau = inf, tức không dùng cổng bất định). Trên 5 seed eval: tới đích 5/5, va chạm 0/5, takeover/lần 0,40, `min_clearance` nhỏ nhất 0,013 m.
- Biên được chọn: 0 m. Trên 5 seed eval: tới đích 5/5, takeover/lần 0,40.
- Đánh đổi va chạm ↔ takeover: trên seed tuning TN A (margin 0,025, fault_rate 0,3), hạ tau từ inf xuống 0,01 làm takeover/lần tăng từ 0,20 lên 1,20 (gấp 6 lần) mà va chạm vẫn 0/5 ở cả hai đầu; ở tau=0,02 và 0,05 va chạm là 1/5 với takeover/lần 0,40. Trên seed tuning TN B (tau=inf), tăng biên từ 0 lên 0,08 làm takeover/lần tăng từ 0,20 lên 1,40 trong khi va chạm giữ nguyên 0/5 và tới đích giữ nguyên 5/5. Ở các seed cá nhân này, cả hai cổng đều chỉ mua thêm takeover khi bật mạnh tay, không mua thêm tỉ lệ tới đích; `choose` vì vậy chọn tau=inf và biên 0 m trên seed tuning.
- Vì sao guard một mình (TN B) khác guard + τ (TN A): guard kiểm từng chunk đề xuất bằng cảm biến (hợp đồng, tốc độ, workspace, tuổi quan sát, va chạm theo đoạn quét với vật cản đã nhận thức), nên nó bắt được lỗi spike (một bước quá nhanh dù K mẫu đồng thuận) và chunk sát vật cản. Cổng τ không kiểm hình học mà kiểm độ bất đồng giữa K mẫu của cùng policy, nên nó chỉ bắt được lỗi drift làm các mẫu rẽ khác hướng; nó không bắt được lỗi mà mọi mẫu cùng sai như spike. Ở seed tuning TN A, phần takeover do τ ở tau=0,01 là 1,20/lần trong khi phần do guard là 0,00/lần, còn ở tau=inf toàn bộ 0,20 takeover/lần đều do guard. Ngược lại TN B (tau=inf) cho thấy guard một mình vẫn chặn được các chunk nguy hiểm nhờ lý do guard, nhưng mua sự chặn đó bằng takeover/lần tăng theo biên.

## 2. Tay Panda (TN C)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| Thiết kế | `no_guard` | `point_guard` | `body_guard` | `body_guard_tau` |
|---|---|---|---|---|
| Kết quả | 0/1, takeover/lần 0,00 | 3/0, takeover/lần 13,00 | 4/0, takeover/lần 13,40 | 5/0, takeover/lần 14,20 |

- Thiết kế được chọn và số eval: `body_guard_tau` (guard thân tay + cổng tau 0,02). Trên 5 seed eval (MuJoCo, fault_rate 0,3): nhấc được khối 5/5, va chạm 0/5, takeover/lần 14,20 (trig_uncertainty 7,60/lần + trig_guard 6,60/lần), lỗi lọt 0,00/lần, `min_clearance` nhỏ nhất 0,089 m.
- Vì sao guard điểm thua guard thân: guard điểm (`hand_r=0`) chỉ nở cột theo bán kính cột đã nhận thức, guard thân (`hand_r=0,05 m`) nở thêm 5 cm cho bán kính thân tay/bàn tay quanh đầu công cụ. Trên seed tuning cùng điều kiện tau=inf: point_guard nhấc được 3/5 với lỗi lọt 2,60/lần, body_guard nhấc được 4/5 với lỗi lọt 1,60/lần, cả hai cùng 0 va chạm. Điểm khác biệt đo được là tỉ lệ nhấc được và lỗi lọt, không phải `min_clearance` TCP tối thiểu: TCP là điểm, còn thân tay có bán kính 0,05 m nên một chunk mà điểm TCP đi cách cột 3 cm vẫn có thể để thân tay quệt cột; nở thêm 0,05 m trong phép kiểm đoạn quét–tròn biến các chunk đó thành lý do guard trước khi chạy.
- C2, khối dời 4 cm, seed eval: `replan` nhấc được 5/5, takeover/lần 24,20, số bước/lượt 447,80; `resume` nhấc được 0/5 (dropped), takeover/lần 15,40, số bước/lượt 319,00. Giải thích: khi khối bị dời lúc operator tạm dừng, resume tiếp tục kế hoạch cũ tới vị trí khối cũ nên kẹp hụt và rơi khối (status dropped 5/5) dù ít takeover hơn; replan quan sát lại, định vị lại khối và lập kế hoạch nhấc mới nên nhấc được 5/5, phải trả giá bằng nhiều takeover/lần hơn (24,20 so với 15,40) và nhiều bước hơn (447,80 so với 319,00). Ở seed eval, replan phải backoff để nhìn lại khi tay che khối ở 3/5 lượt và detour qua trên cột ở 2/5 lượt, và đường kế hoạch mới không còn chạm cột (`replan_path_hits_post`=0 ở cả 5 lượt replan trên seed eval).
- Giới hạn của cảm biến (detector ngưỡng màu, sai số bán kính cột): cột được ước lượng từ ảnh độ sâu dưới ngưỡng màu nên bán kính thấy được có sai số so với bán kính thật 0,030 m; guard vì thế phải cộng thêm biên thân tay 0,05 m và margin 0,025 m để bù sai số nhận thức đó. Sai số định vị khối trên seed eval của thiết kế được chọn cũng không bằng 0: `cube_err_cm` từng lượt là 0,325; 0,095; 0,063; 0,145; 0,047 cm. Cột được thấy ở cả 5 lượt eval (`post_seen`=1), nhưng với detector ngưỡng màu trên ảnh render sạch thì kết luận này chỉ đúng trong mô phỏng, không suy ra được cho ảnh thật có nhiễu, che khuất và đổi sáng.

## 3. Trao quyền và dữ liệu (TN E)

Ba điều kiện expert trên seed eval. Mỗi ô: tới đích/5, takeover/lần, lỗi trong lượt chạy (`faults_run_mean`).

| `handback` | Đích dời | Operator | Tới đích | Takeover/lần | Lỗi/lượt | Số bước |
|---|---|---|---|---|---|---|
| replan | không | expert | 5 | 1,40 | 0,00 | 16,80 |
| replan | có | expert | 5 | 1,40 | 0,00 | 22,80 |
| resume | có | expert | 5 | 2,00 | 1,00 | 89,60 |

- So `resume` với `replan` khi đích dời, có đối chứng đích không dời: trên seed eval với expert và đích dời, metric takeover/lần: resume 2,00 so với replan 1,40; metric lỗi/lượt (`faults_run_mean`): resume 1,00 so với replan 0,00; metric số bước/lượt: resume 89,60 so với replan 22,80. Đối chứng replan khi đích không dời (cùng expert, seed eval) có takeover/lần 1,40 và lỗi/lượt 0,00 như replan khi đích dời, nên phần vượt trội của replan khi đích dời đến từ việc quan sát lại đích mới chứ không phải từ bản thân việc hold. Với operator mô phỏng có lỗi (surrogate, đích dời, seed eval): resume takeover/lần 3,00, lỗi/lượt 3,00, số bước/lượt 187,20 và chỉ tới đích 4/5 (1 timeout), trong khi replan takeover/lần 1,20, lỗi/lượt 0,00, số bước/lượt 26,40 và tới đích 5/5.
- Cơ chế: vì sao `resume` gây thêm takeover; cái giá của `HOLD_STEPS`. Khi đích dời trong lần takeover đầu, resume giữ nguyên `belief` đích cũ và giữ luôn chunk trước (`prev`), nên policy tiếp tục đề xuất chunk hướng tới đích cũ; các chunk này va vào vùng cấm quanh vật cản hoặc bị guard từ chối lặp lại, mỗi lần như vậy lại phát sinh một takeover mới — đó là cơ chế làm takeover/lần tăng từ 1,40 (replan) lên 2,00 (resume) và lỗi/lượt tăng từ 0,00 lên 1,00 trên seed eval với expert. Replan đổi lại phải trả giá bằng `HOLD_STEPS=2` bước đứng yên mỗi lần trả quyền để cảm biến mới kịp về; trên seed eval, số bước/lượt của replan khi đích dời là 22,80 so với 16,80 khi đích không dời (cùng expert), tức phần lớn phần tăng là thời gian chờ quan sát lại và đi tới đích mới, nhưng vẫn thấp hơn xa 89,60 bước/lượt của resume.
- Dữ liệu: số đoạn takeover mỗi lượt trên seed eval với expert là 1,40 đoạn/lượt khi đích không dời (replan), 1,40 đoạn/lượt khi đích dời (replan) và 1,60 đoạn/lượt khi đích dời (resume); với surrogate khi đích dời là 1,20 đoạn/lượt (replan) và 2,20 đoạn/lượt (resume). `takeover_segments` cắt các đoạn liên tiếp có nhãn takeover/repair thành `{trigger, start, end}` với chỉ số bước đầu/cuối (đầu mút phải không tính), và mỗi bước đều có nhãn quyền (`policy`/`takeover`/`repair`/`hold`) cùng trigger (`uncertainty`/`guard`). Trong dữ liệu kiểu LeRobot, nhãn quyền lưu thành một cột theo khung cho phép lọc đúng các đoạn takeover làm dữ liệu sửa chữa (ví dụ học từ đoạn expert), tách riêng dữ liệu policy tự chạy, và phân tích trigger nào gây takeover nhiều nhất. Một rủi ro khi học từ chúng: các đoạn takeover không phải mẫu iid từ phân phối nhiệm vụ — chúng tập trung ở trạng thái khó (gần vật cản, đích vừa dời, policy bất đồng), lại kèm lỗi của operator nếu dùng người/surrogate thật, và nhãn quyền chỉ nói ai cầm lái chứ không bảo đảm hành động của người cầm lái là tối ưu; học nguyên xi có thể dạy policy bắt chước cả thói quen sửa lỗi lẫn sai số của người, hoặc làm lệch phân phối trạng thái so với lúc policy tự chạy.

## 4. Giới hạn

Nêu 4 phần mô phỏng, mỗi phần một hệ quả cụ thể cho kết luận ở trên.

1. Policy: `toy_vla` trong 2D và teacher script cộng nhiễu/lỗi trong TN C/C2 không phải VLA thật. Hệ quả: kết luận "tau=inf thắng trên seed tuning" chỉ đúng với phân phối lỗi được bơm sẵn (drift/spike/stale ở fault_rate 0,3); một VLA thật có lỗi ngữ nghĩa (chọn sai vật, hiểu sai lệnh) mà K mẫu vẫn đồng thuận thì cổng tau và cả guard hình học đều có thể mù trước loại lỗi đó.
2. Detector: 2D dùng vật cản nhận thức được với nhiễu tâm và bán kính bị đánh giá thấp có sẵn trong `Episode.perceived`; tay Panda dùng ngưỡng màu + độ sâu trên ảnh render sạch. Hệ quả: `min_clearance` và tỉ lệ va chạm đo được phụ thuộc sai số nhận thức đặt sẵn này; biên guard tối ưu trong mô phỏng (0 m ở TN B trên seed cá nhân này) không chuyển thành biên tối ưu trên robot thật, nơi detector học được và ảnh nhiễu sẽ cần biên bù lớn hơn.
3. Operator: người takeover chính là expert script (lập kế hoạch lưới an toàn, không mệt, không phản ứng chậm); bonus operator là `SurrogateOperator` mô phỏng theo IDA (nhiễu, lặp bước, trễ phản xạ). Hệ quả: chi phí takeover/lần trong báo cáo này thấp hơn chi phí người thật, và kết luận replan thắng resume với surrogate (takeover/lần 1,20 so với 3,00 trên seed eval) vẫn chưa bảo đảm khi người thật có mệt mỏi, mất chú ý lúc không được gọi và khác nhau giữa người vận hành.
4. Độ trễ: độ trễ chính bằng 0 tick trừ khi chạy bonus G; bonus G lấy độ trễ từ chi phí suy luận đo trên CPU này (`this_cpu`) hoặc từ số báo cáo SmolVLA trên Jetson Orin. Hệ quả: khi độ trễ báo cáo 200 ms tương ứng 10 tick (bonus G, `smolvla_orin`, n_exec=8) thì takeover/lần tăng lên 2,00 so với 0,60 ở baseline không trễ cùng điều kiện; các kết luận TN A/B/E ở độ trễ 0 không tự động giữ nguyên khi policy thật chậm, vì quan sát cũ làm chunk đề xuất lệch vị trí thật.

## 5. Bonus

- D · ensemble: trên 5 seed tuning, policy học được (EnsembleVLA 5 thành viên, n_exec=4, không tiêm lỗi), tỉ lệ chunk lỗi là 0,15. AUROC tách chunk lỗi: bất đồng K=5 là 0,67; ACC một mẫu là 0,71. Chi phí đo trên CPU này: K=5 trung vị 0,094 ms/lần suy luận, K=1 trung vị 0,039 ms/lần. ACC thắng K mẫu về AUROC trong lượt đo này dù rẻ hơn, nhưng cả hai đều cách xa 1,0 nên cổng bất định chỉ là tín hiệu yếu với policy học được này.
- G · độ trễ: dòng đo `this_cpu` là 0,085 ms (trung vị `EnsembleVLA.propose`, đo bằng `time.perf_counter` trên máy này) suy ra độ trễ 1 bước; dòng báo cáo `smolvla_orin` là 200 ms suy ra 10 bước và là số báo cáo trong tài liệu (arXiv 2611.36267), không đo trên robot. Hệ quả ở TN G (tau=0,02, n_exec=8, seed tuning): baseline không trễ và `this_cpu` cùng có 4/5 tới đích, 1/5 va chạm, takeover/lần 0,60; dòng báo cáo 10 bước cho 5/5 tới đích nhưng takeover/lần tăng lên 2,00 (n_exec=8) và 4,00 (n_exec=4) vì quan sát cũ khiến guard từ chối nhiều hơn.
- F · jerk: trên 5 seed tuning (tau=0,02, margin 0,025), jerk tại chỗ đổi quyền trung bình 0,0600 đơn vị workspace với n_switch=4 sự kiện; jerk ở biên chunk thường là 0,0454 với n_boundary=4 sự kiện. Jerk lúc đổi quyền lớn hơn biên thường trong lượt đo này, nhưng n của mỗi nhóm chỉ bằng 4 nên đây là bằng chứng yếu, không đủ kết luận vững.
- Sửa chunk: trên seed tuning TN B (tau=inf), bật `repair_chunk` đưa takeover/lần về 0,00 ở biên 0 m và 0,025 m (so với 0,20/lần khi không sửa), nhưng ở biên 0,05 m lỗi trong lượt chạy là 1,80/lượt và số bước/lượt 61,00, ở biên 0,08 m lỗi/lượt 2,20 và số bước/lượt 80,00. Sửa chunk bằng cách giữ tiền tố an toàn giúp tránh takeover ở biên nhỏ, nhưng ở biên lớn nó giữ robot chạy tiếp bằng chunk đã bị cắt ngắn/thay bằng đứng yên nên tích lũy lỗi và bước mà không cần người.
- Operator mô phỏng có lỗi: trên seed eval khi đích dời, surrogate so với expert ở replan: takeover/lần 1,20 so với 1,40, lỗi/lượt 0,00 so với 0,00, tới đích 5/5 so với 5/5; ở resume: takeover/lần 3,00 so với 2,00, lỗi/lượt 3,00 so với 1,00, tới đích 4/5 so với 5/5, số bước/lượt 187,20 so với 89,60. Operator có lỗi làm resume tệ hơn rõ rệt, trong khi replan vẫn ổn định vì quan sát lại đích mới sau mỗi takeover.

## Ghi nhận hỗ trợ

Dùng AI (Claude qua Cline trong VS Code) để đọc đề, viết code TODO trong `src/robot/robot_lab/solution.py`, chạy thí nghiệm bằng `run_all.py` với MSSV 2A202603372, trích số từ `results.json`/`results/*.csv` và soạn báo cáo này theo mẫu Robot. Mọi số đo đều do code trong repo sinh ra; phần diễn giải cơ chế trong các mục trên là phần cần tự giải thích lại khi được hỏi.
