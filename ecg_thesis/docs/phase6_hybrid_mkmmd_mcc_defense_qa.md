# Phase 6 Hybrid MK-MMD + MCC: Câu Hỏi Và Trả Lời Bảo Vệ

Tài liệu này chứa các câu trả lời theo phong cách bảo vệ thesis cho những
câu hỏi "tại sao" mang tính phản biện xoay quanh run Phase 6 chính thức:

```text
notebooks/fcba_latefusion_rr_nsv_hybrid_mkmmd_mcc_all_domains_kaggle.ipynb
```

Phong cách trả lời mong muốn là chính xác nhưng không over-claim: giải thích
lựa chọn thiết kế, nêu rõ trade-off, và khi cần thì trỏ đến ablation hoặc
protocol tương ứng.

## Vấn Đề Và Thiết Kế Thí Nghiệm

### 1. Tại sao bài toán này cần unsupervised domain adaptation thay vì chỉ train trên source, fine-tune, hoặc calibration bằng target labels?

Vì bối cảnh triển khai giả định rằng ta có dữ liệu ECG source có nhãn, nhưng dữ liệu ECG target không có nhãn. Fine-tuning hoặc calibration bằng target labels sẽ biến bài toán thành supervised hoặc semi-supervised adaptation, trong khi thesis tập trung vào trường hợp chặt chẽ và thực tế hơn: target annotation không khả dụng trong quá trình adaptation. Source-only training là một baseline quan trọng, nhưng nó không chủ động xử lý các dịch chuyển cross-database về morphology, thống kê nhịp, thiết lập thu nhận tín hiệu, quần thể bệnh nhân và class priors.

### 2. Tại sao chọn ECG classification ở mức beat-level thay vì record-level hoặc patient-level diagnosis?

Pipeline và bộ nhãn được triển khai ở mức beat-level, nên mô hình đánh giá trực tiếp mỗi beat thuộc lớp `N`, `S`, hay `V`. Cách này phù hợp để nghiên cứu morphology của beat rối loạn nhịp và rhythm context dưới domain shift. Giới hạn là hiệu năng beat-level không đồng nghĩa với chẩn đoán lâm sàng hoàn chỉnh; các quyết định ở mức record-level hoặc patient-level sẽ cần thêm bước tổng hợp và clinical validation.

### 3. Tại sao map label về `N/S/V` thay vì giữ các subclass MIT-BIH/AAMI chi tiết hơn?

Mapping `N/S/V` tạo ra một không gian nhãn chung giữa DS1, DS2, INCART và SVDB, đồng thời giảm tình trạng thưa thớt cực đoan của các subclass hiếm. Điều này giúp cross-domain adaptation ổn định và dễ so sánh hơn. Trade-off là độ phân giải chẩn đoán thấp hơn: mô hình đánh giá các nhóm rối loạn nhịp rộng thay vì các beat type chi tiết.

### 4. Tại sao chọn năm scenario `DS1->DS2`, `DS1->INCART`, `DS1->SVDB`, `MITBIH->INCART`, và `MITBIH->SVDB`?

Chúng bao phủ cả within-database shift và cross-database shift. `DS1->DS2` kiểm tra một source-target split theo phong cách MIT-BIH, trong khi INCART và SVDB tạo ra các external database shift mạnh hơn. Việc dùng cả DS1 và MIT-BIH làm source cũng kiểm tra xem phương pháp có phụ thuộc quá mạnh vào một định nghĩa source cụ thể hay không.

### 5. Tại sao không đưa thêm các scenario ngược như `INCART->MITBIH` hoặc `SVDB->MITBIH`?

Run hiện tại được thiết kế quanh các source-pretrained checkpoint Phase 6 sẵn có và protocol thesis đã chọn. Các chiều ngược rất có giá trị, nhưng đó là một mở rộng thí nghiệm riêng vì cần train source và kiểm tra protocol validation cho các database đó. Vì vậy, kết luận hiện tại nên được phát biểu là bằng chứng trên các scenario source-to-target đã chọn, không phải là chứng minh phổ quát cho mọi chiều chuyển miền.

### 6. Tại sao việc dùng target validation logits trong Ericsson V-Measure không bị xem là target-label leakage?

Code adaptation load target validation bằng `DAEACTargetUnlabeledDataset`, dataset này có chủ đích không expose target labels. Ericsson V-Measure dùng source validation labels và target validation logits/predictions như một tín hiệu monitoring không giám sát; nó không so sánh target predictions với target ground truth. Điều này vẫn có nghĩa là phương pháp dùng phân phối target validation không nhãn để chọn checkpoint, nên target test cuối cùng phải được giữ riêng biệt, và notebook đã làm điều đó.

### 7. Tại sao dùng các file NPZ train/val/test đã chuẩn bị sẵn thay vì tạo first-5-minute split ngay trong notebook?

Prebuilt splits làm Kaggle launcher deterministic và dễ reproduce hơn: notebook copy một bundle đã biết, validate class names và shape RR, rồi chạy cùng các scenario configs. Rủi ro là logic tạo split nằm upstream của notebook, nên manifest và preprocessing scripts phải được document rõ. Trong thesis, cần mô tả đây là việc consume các record splits đã chuẩn bị, không phải là notebook tự động tạo first-5-minute protocol.

## Kiến Trúc: FCBA + RR Late Fusion

### 8. Tại sao dùng FCBA thay vì CBAM, SE, hoặc attention thông thường?

FCBA thêm frequency descriptor thông qua các DCT-style modes trước khi thực hiện channel và spatial recalibration. Điều này có ý nghĩa với ECG vì morphology của rối loạn nhịp không chỉ phụ thuộc vào biên độ hoặc channel; các mẫu temporal-frequency cũng có thể thay đổi giữa các beat và các domain. SE chỉ bắt channel recalibration, còn CBAM thêm spatial attention nhưng không có explicit frequency descriptor như FCBA.

### 9. Tại sao dùng late fusion cho RR features thay vì concatenate RR trực tiếp vào morphology input?

RR features và waveform morphology có ý nghĩa và thang đo khác nhau. Late fusion cho phép convolutional branch học morphology từ beat window, trong khi một MLP nhỏ xử lý rhythm features, sau đó kết hợp chúng ở mức representation. Cách này tránh việc giả định rằng các scalar RR features là các dòng waveform bổ sung, và cũng làm cho ablation `No RR` sạch hơn.

### 10. Tại sao 7 RR features là đủ?

Vector RR 7 chiều là một tóm tắt rhythm gọn nhẹ, không phải một mô hình rhythm đầy đủ. Nó cung cấp cho classifier ngữ cảnh timing mà một beat window đơn lẻ có thể không chứa. Tôi sẽ không khẳng định nó luôn luôn đủ; đây chính là lý do thesis có ablation `No RR` và báo cáo xem explicit RR context có cải thiện hiệu năng trên target domain hay không.

### 11. Tại sao dùng `morphology_only: true` nếu model vẫn có RR branch?

Ở đây `morphology_only: true` nghĩa là convolutional input chỉ giữ dòng morphology từ tensor kiểu DAEAC. Thông tin RR không bị loại khỏi toàn bộ model; nó được đưa riêng qua `rr_features` vào late-fusion branch. Sự tách biệt này là có chủ đích: waveform morphology và rhythm context được mô hình hóa qua hai đường khác nhau.

### 12. Tại sao đặt dropout bằng `0.0` trong bối cảnh domain shift?

Run này giữ nguyên kiến trúc FCBA RR NSV hiện tại và hành vi source-pretraining, trong đó regularization chủ yếu đến từ weight decay, class weighting, pseudo-label thresholds nghiêm ngặt, và checkpointing dựa trên validation. Dropout có thể hữu ích trong một số setting, nhưng thêm dropout sẽ thay đổi kiến trúc và cần một ablation riêng. Tôi sẽ trình bày `dropout=0.0` như một lựa chọn thiết kế có kiểm soát, không phải một khẳng định rằng dropout không bao giờ hữu ích.

### 13. Tại sao chọn `feature_dim=256`, `initial_channels=4`, và dilations `[1, 6, 12, 18]`?

Các giá trị này theo DAEAC-style multi-scale feature extractor được dùng trong project. Với bốn dilation branches, mở rộng channel cho `4 * 4^3 = 256`, khớp với final feature dimension trong config. Các dilation cung cấp nhiều temporal receptive fields, hữu ích vì ECG beat morphology chứa cả các thành phần cục bộ sắc nhọn và các mẫu waveform rộng hơn.

### 14. Nếu RR late fusion cải thiện hiệu năng, làm sao biết nó không chỉ học dataset-specific rhythm statistics?

Đây là một rủi ro thực sự, nên claim phải được hỗ trợ bằng kết quả cross-domain và ablation `No RR`, không dựa vào trực giác. Nếu RR giúp ổn định trên nhiều target, điều đó gợi ý rhythm context hữu ích. Nếu nó chỉ giúp một domain hoặc làm hại domain khác, kết luận phải yếu hơn: RR có lợi trong một số domain shifts nhưng cũng có thể mã hóa domain-specific priors.

## Hybrid MK-MMD + MCC

### 15. Tại sao kết hợp MK-MMD và MCC thay vì chỉ dùng một trong hai?

Chúng xử lý các failure modes khác nhau. MK-MMD giảm source-target feature distribution mismatch, trong khi MCC giảm các target predictions mơ hồ và dễ nhầm lẫn lẫn nhau. Hybrid objective được thúc đẩy bởi ý tưởng rằng aligned features là chưa đủ nếu target decision structure vẫn bị nhầm lẫn, và confident target decisions cũng chưa đủ nếu features vẫn tách biệt theo domain.

### 16. Tại sao MK-MMD không bị trùng vai trò với DAEAC center alignment?

DAEAC center alignment là class-conditional và phụ thuộc vào accepted pseudo labels. MK-MMD được áp dụng lên các representation layers bằng các batch source-target không nhãn và không cần target pseudo labels để tạo class centers. Vì vậy, MK-MMD cung cấp distribution alignment rộng hơn, còn center losses cung cấp class-structured alignment ở nơi pseudo labels đáng tin cậy.

### 17. Tại sao dùng MK-MMD thay vì adversarial alignment như DANN/CDAN hoặc metric đơn giản hơn như CORAL?

MK-MMD có tính deterministic và tránh bất ổn min-max của adversarial training, điều hữu ích trong một setup ECG adaptation nhỏ. So với CORAL, MK-MMD với nhiều Gaussian kernels có thể match các khác biệt phân phối phong phú hơn so với chỉ match covariance bậc hai. DANN/CDAN và CORAL vẫn là các baseline hợp lệ, nhưng MK-MMD là một lựa chọn ổn định và dễ diễn giải cho pipeline này.

### 18. Tại sao áp dụng MK-MMD tại `gap_embed` và `late_fusion_hidden`, với trọng số `0.5` và `1.0`?

`gap_embed` biểu diễn morphology features trước ảnh hưởng fusion cuối, trong khi `late_fusion_hidden` biểu diễn representation đã kết hợp morphology-plus-RR gần classifier hơn. Trọng số lớn hơn ở `late_fusion_hidden` phản ánh rằng final target predictions phụ thuộc vào fused representation. Giữ trọng số nhỏ hơn ở `gap_embed` giúp morphology branch không bị bỏ qua.

### 19. Tại sao dùng 33 kernels và `kernel_mul = sqrt(2)`?

Nhiều kernels cho phép MK-MMD so sánh các phân phối trên một dải bandwidth thay vì phụ thuộc vào một scale duy nhất. `sqrt(2)` tạo ra một bandwidth ladder dày, và 33 kernels cung cấp độ bao phủ rộng quanh median distance. Ít kernels hơn có thể bỏ lỡ các scale liên quan; quá nhiều kernels làm tăng chi phí tính toán và có thể thêm các bandwidth nhiễu hoặc trùng lặp.

### 20. Tại sao dùng `fixed_median_subset` cho gamma thay vì cập nhật gamma động theo từng batch?

Fixed gamma tạo một reference scale ổn định cho toàn bộ quá trình adaptation. Gamma động theo batch có thể làm objective alignment di chuyển liên tục, đặc biệt khi mini-batches bị class imbalance hoặc pseudo-label coverage không ổn định. Subset median là một thỏa hiệp: phụ thuộc vào dữ liệu, nhưng không quá nhạy với mỗi batch.

### 21. Tại sao tối ưu kernel beta bằng QP thay vì dùng uniform kernel weights?

Uniform weights giả định rằng mọi kernel bandwidth đều quan trọng như nhau. QP update cho phép phương pháp nhấn mạnh các kernels tách source-target discrepancy tốt hơn, đồng thời tôn trọng các ràng buộc positivity và normalization. Điều này làm MK-MMD adaptive hơn mà không cần chọn thủ công một bandwidth duy nhất.

### 22. Tại sao MCC temperature được đặt là `2.5`?

Trong implementation, MCC áp dụng softmax cho `logits / temperature`, sau đó xây dựng entropy-weighted class-confusion matrix và phạt off-diagonal mass. Temperature lớn hơn 1 làm mềm predictions, nên MCC làm việc với cấu trúc class-confusion thay vì chỉ với các argmax rất sắc. Giá trị `2.5` nên được trình bày như một hyperparameter có kiểm soát và được dùng nhất quán trên hybrid và ablations, không phải một hằng số tối ưu phổ quát.

### 23. Tại sao chọn `lambda_mmd = 0.05` và `mcc.mu = 0.05`?

Chúng giữ cho các hybrid losses có ảnh hưởng nhưng không lấn át DAEAC base objective: source classification, center alignment, separation và compaction vẫn là tín hiệu training chính. Cách bảo vệ tốt nhất là chỉ ra rằng cùng các trọng số này được giữ cố định trên tất cả scenarios và ablations, nên cải thiện không đến từ per-domain tuning. Một giới hạn là hyperparameter search rộng hơn có thể kiểm tra thêm sensitivity.

### 24. MCC có thể làm lỗi tệ hơn nếu model tự tin sai trên target không?

Có. MCC khuyến khích target predictions có độ confusion thấp, nên nếu model đang tự tin sai, MCC có thể củng cố cấu trúc sai đó. Pipeline giảm rủi ro này bằng cách giữ supervised source classification, MK-MMD alignment, pseudo-label thresholds nghiêm ngặt cho center losses, và unsupervised checkpoint monitoring; tuy vậy, đây chính là lý do cần có MCC-only và hybrid ablations.

## Pseudo-Labels Và Center Losses

### 25. Tại sao pseudo-label thresholds lại cao như vậy: `N=0.999`, `S=0.99`, `V=0.99`?

Center alignment nhạy cảm với pseudo-label noise vì pseudo labels sai sẽ trực tiếp di chuyển class centers. Threshold cao ưu tiên precision hơn coverage, điều này an toàn hơn trong unsupervised adaptation. Threshold cao hơn một chút cho `N` có thể bảo vệ được vì normal beats thường là majority class, nên false normal pseudo labels rất dễ chi phối center updates.

### 26. Threshold cao có làm hại minority classes vì chọn quá ít target samples không?

Có thể. Trade-off nằm giữa pseudo labels nhiễu và pseudo labels thưa thớt. Implementation log pseudo-label coverage, active classes, per-class counts, confidence, entropy, và center availability để kiểm tra xem có class nào đang biến mất hay không; nếu coverage quá thấp, kết quả cần được diễn giải thận trọng.

### 27. Tại sao freeze pseudo labels trong một epoch và chỉ refresh ở epoch boundary?

Freezing tạo một training target ổn định cho epoch đó. Nếu pseudo labels thay đổi theo từng batch, center memory và các compaction/alignment losses có thể đuổi theo một mục tiêu di chuyển và trở nên nhiễu. Refresh ở epoch boundary vẫn cho phép pseudo labels cải thiện khi model thay đổi.

### 28. Nếu refreshed pseudo-label set rỗng và snapshot cũ được giữ lại, training có bị stale không?

Có, nhưng giữ snapshot hợp lệ gần nhất an toàn hơn việc train center losses trên một target set rỗng hoặc không hợp lệ. Code cũng log snapshot origin, nên việc tái sử dụng pseudo-label stale sẽ thấy được trong history. Nếu điều này xảy ra thường xuyên trong một run thực, đó là dấu hiệu cảnh báo rằng thresholds hoặc source initialization có thể quá nghiêm ngặt với target đó.

### 29. Nếu model ban đầu bị bias về class `N`, center alignment có thể kéo target features sai hướng không?

Có, pseudo-label bias là một trong những rủi ro chính của class-conditional UDA. Thiết kế giảm rủi ro bằng high thresholds, supervised source loss, per-class pseudo diagnostics, và validation monitoring, nhưng không thể loại bỏ hoàn toàn. Đây là lý do per-class F1 và confusion matrices quan trọng hơn accuracy đơn thuần.

### 30. Tại sao dùng margin separation `5.0`?

Separation loss đẩy mixed class centers cách nhau theo một margin cấu hình trong embedding space. Vai trò của nó là tránh collapsed class centers trong khi alignment và compaction kéo source và target samples lại gần nhau. Giá trị cụ thể này là một hyperparameter kế thừa từ cấu hình Phase 6 DAEAC, nên tôi sẽ bảo vệ vai trò và tính nhất quán của nó, đồng thời thừa nhận margin sensitivity là một ablation tương lai có thể thực hiện.

## Validation, Checkpointing, Và Metrics

### 31. Tại sao dùng Ericsson V-Measure để checkpointing thay vì source validation loss, target entropy, hoặc source macro-F1?

Source-only validation có thể chọn một model vẫn tốt trên source nhưng thích nghi kém với target distribution. Target entropy đơn lẻ có thể thưởng cho overconfident collapse. Ericsson V-Measure kết hợp source validation supervision với target validation logits để monitor xem logit structure có còn nhất quán theo class hay không mà không dùng target labels.

### 32. Tại sao V-Measure nên phản ánh target-test generalization?

Nó chỉ là proxy, không phải final metric. Logic là một adapted model hữu ích nên tạo ra logits có clustering structure tương thích với source class structure, đồng thời sắp xếp target predictions một cách coherent. Vì nó không dùng target ground truth, final target-test macro-F1 và per-class F1 vẫn cần thiết để xác nhận proxy có chọn checkpoint tốt hay không.

### 33. Tại sao dùng `min_epochs=20`, `patience=10`, và `min_delta=0.0001`?

`min_epochs=20` ngăn việc dừng quá sớm trước khi adaptation có đủ thời gian cập nhật features và pseudo labels. `patience=10` tránh dừng do nhiễu ngắn hạn trong tín hiệu monitoring không giám sát. `min_delta=0.0001` ngăn các thay đổi số học rất nhỏ bị xem là checkpoint improvements thật sự.

### 34. Tại sao report macro-F1 thay vì accuracy làm kết quả chính?

ECG beat datasets bị class imbalance, nên accuracy có thể cao chỉ vì ưu tiên majority normal class. Macro-F1 gán trọng số bằng nhau cho `N`, `S`, và `V`, làm các minority arrhythmia classes hiện rõ hơn. Accuracy vẫn hữu ích, nhưng không nên là tiêu chí chính.

### 35. Nếu macro-F1 tăng nhưng F1 của class `V` giảm, model có tốt hơn không?

Không nhất thiết. Macro-F1 là metric tổng hợp; sự suy giảm ở một class quan trọng về mặt lâm sàng như `V` có thể lớn hơn một mức tăng trung bình nhỏ. Tôi sẽ report kết quả này là mixed và kiểm tra per-class F1 cùng confusion matrix trước khi claim cải thiện.

### 36. Nên dùng confusion matrices trong thesis như thế nào?

Chúng cho thấy các class nào đang bị nhầm lẫn, không chỉ cho thấy model cải thiện bao nhiêu. Trong bài toán này, `S` và `V` có thể khó vì minority classes có ít mẫu hơn và morphology/rhythm có thể dịch chuyển giữa các database. Confusion matrices cũng cho thấy adaptation chỉ đơn giản làm tăng dự đoán normal hay thật sự cải thiện khả năng phân biệt arrhythmia.

## Ablations Và Claims

### 37. Tại sao ablations bao gồm `MCC only`, `MK-MMD only`, `No RR`, `CBAM`, và `SE`?

Mỗi ablation kiểm tra một giả thuyết riêng. `MCC only` và `MK-MMD only` tách riêng hai thành phần hybrid loss. `No RR` kiểm tra rhythm features có quan trọng hay không. `CBAM` và `SE` kiểm tra FCBA có thêm giá trị so với các lựa chọn attention tiêu chuẩn trong cùng UDA protocol hay không.

### 38. Nếu Hybrid MK-MMD + MCC chỉ giúp một vài domain, nên diễn giải contribution như thế nào?

Kết luận trung thực là có điều kiện, không phổ quát. Phương pháp có thể hiệu quả với một số source-target shifts nhất định nhưng không đảm bảo cho mọi ECG database. Điều đó vẫn có giá trị khoa học vì các domain adaptation methods thường phụ thuộc vào loại và độ nghiêm trọng của domain shift.

### 39. Nếu `No RR` gần bằng hoặc tốt hơn RR late fusion, điều đó có nghĩa gì?

Điều đó có nghĩa explicit rhythm features không phải lúc nào cũng có lợi trong protocol này. Chúng có thể bị dư thừa với morphology, bị nhiễu, hoặc mang tính domain-specific với một số target. Trong trường hợp đó, thesis không nên claim RR hữu ích phổ quát; nên thảo luận khi nào RR giúp và khi nào RR có thể gây hại.

### 40. Nếu FCBA không vượt rõ CBAM hoặc SE, contribution còn lại là gì?

Contribution vẫn có thể đứng vững như một UDA pipeline được đánh giá chặt chẽ, kết hợp kiến trúc FCBA/RR, Hybrid MK-MMD + MCC adaptation, multi-scenario evaluation, và không có target-label leakage. Nhưng claim cụ thể "FCBA tốt hơn CBAM/SE" sẽ cần được làm yếu đi. Ablation tồn tại chính là để ngăn over-claim.

## Độ Tin Cậy Và Giới Hạn

### 41. Tại sao bắt đầu adaptation từ source-pretrained checkpoint?

UDA cần một source classifier hợp lý trước khi target pseudo labels và center alignment trở nên có ý nghĩa. Bắt đầu từ đầu sẽ tạo pseudo labels không đáng tin và source class structure yếu. Source checkpoint cung cấp representation ban đầu để adaptation tinh chỉnh tiếp.

### 42. Kaggle notebook hỗ trợ reproducibility như thế nào?

Nó assert có đúng một record-split bundle, kiểm tra các NPZ files bắt buộc, validate `class_names == ["N", "S", "V"]`, xác minh shape của `rr_features`, copy đúng các source checkpoints cần thiết, validate mọi scenario config, và package metrics, checkpoints, histories, predictions, confusion matrices, cùng all-domain summary CSV.

### 43. Record-level splitting có đủ để tránh leakage không?

Record-level splitting là cần thiết vì các beat trong cùng một record có tương quan với nhau. Bundle đã chuẩn bị và source validation protocol được thiết kế để tránh overlap giữa fit/validation ở mức record. Tuy nhiên, tính độc lập lâm sàng thật sự sẽ mạnh hơn nếu có patient-level metadata và external validation; điều này nên được nêu là giới hạn nếu patient identity không đầy đủ.

### 44. Phương pháp xử lý tốt nhất loại domain shift nào, và khó nhất với loại nào?

Phương pháp được thiết kế cho feature-distribution shift và decision-boundary confusion: morphology shift, rhythm-statistic shift, và logit ambiguity. Nó yếu hơn khi định nghĩa nhãn khác nhau, khi target class priors thay đổi nghiêm trọng, hoặc khi một class có quá ít confident pseudo labels. Những trường hợp này có thể tạo pseudo-label bias hoặc class collapse.

### 45. Cần validate những gì trước khi triển khai lâm sàng?

Cần validate toàn bộ chuỗi: preprocessing, R-peak/RR extraction, beat segmentation, label mapping, hành vi target-domain adaptation, per-class error profile, và aggregation ở mức record hoặc patient. Kết quả thesis hỗ trợ các thí nghiệm cross-database beat classification, nhưng triển khai lâm sàng cần external prospective validation và safety analysis.
