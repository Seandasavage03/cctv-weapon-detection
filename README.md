<div align="center">

# 監視器安全 AI
### 持械 · 蒙面 · 遺留物：在攻擊發生前就發出警報

**CCTV Security AI: Armed Person, Masked Person & Abandoned Object Detection**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-111F68)
![SigLIP2](https://img.shields.io/badge/SigLIP2-4285F4?logo=google&logoColor=white)
![SAM 2.1](https://img.shields.io/badge/SAM%202.1-0467DF?logo=meta&logoColor=white)
![VLM](https://img.shields.io/badge/VLM-Claude%20%26%20Qwen-D97757)

<img src="images/demo.gif" width="760">

<sub>真實監視器畫面：持刀者亮刀約 1 秒內就被鎖定並報警（上線模型實際輸出，人臉已打碼）</sub>

</div>

---

## 亮點

| 指標 | 成果 |
|---|---|
| 🔪 **刀械漏報率** | **67% → 23%**（沒參與訓練的新錄影片） |
| 📈 **F1** | **0.67 → 0.88**，誤報幾乎沒增加 |
| 🎒 **遺留物誤報** | 公開資料集 11 支影片 **46 次 → 0 次** |
| 🎭 **蒙面辨識** | 誤報 2% 下召回 **90–96%**，AUC **0.994** |
| ⚡ **即時推論** | 直接接監視器 RTSP 串流，單張 GPU 約 3 GB 顯示記憶體 |

## 我做了什麼
從零到可上線的完整流程：

- **定義問題**：跟需求方訂出類別、報警規則、驗收指標（例如「寧可誤報也不漏報」、門檻怎麼定）。
- **資料**：整合多個公開資料集、自己錄製監視器測試影片，並清洗標註、設計困難負例。
- **模型**：設計「偵測人 → 判斷人 → 再確認」的多階段架構，一路迭代到第 10 版。
- **評測**：建立不參與訓練的新錄測試集，用漏報率、誤報率、F1 追蹤每一版。
- **工具**：自己做自動標註平台、驗證平台，把「標資料 → 訓練 → 考試」的循環縮短。

> 本專案為任職期間的公司專案，程式碼、模型權重與資料不公開。此頁只介紹做法與成果，畫面中人臉與可辨識地點已打碼。

| 專案 | 偵測內容 |
|---|---|
| [持械人員偵測](#1-持械人員偵測) | 手持刀械、棍棒、槍械的人 |
| [可疑人員偵測](#2-可疑人員偵測蒙面) | 頭套、面具、安全帽、圍巾等刻意遮臉 |
| [遺留物偵測](#3-遺留物偵測) | 物主離開後被留下的行李箱、背包、手提包 |
| [周邊平台](#周邊平台) | 自動標註、驗證、錄影切片 |

---

## 1. 持械人員偵測

<p>
<img src="images/weapon_knife.jpg" height="230">
<img src="images/weapon_gun.jpg" height="230">
<img src="images/weapon_stick.jpg" height="230">
</p>

### 難點
- **武器很小**：監視器裝在高處，刀在畫面裡常只有幾十個像素，又常被手和身體擋住。
- **容易誤報**：手機、水壺、雨傘、遙控器在低畫質下都很像武器。
- **監視器視角的資料很少**：公開資料集大多是近距離照片，跟真實監視器畫面差很多。
- **模型會學錯東西**：自己錄的持械片段只有少數演員，模型會記住人的外型，不是記住武器。

### 架構
![架構](images/architecture.png)

- **框人，不框武器**：輸出持械者的人框、武器類別和信心分數。判斷整個人比直接找小武器穩定。
- **凍結大模型＋輕量分類頭**：用 SigLIP2 抽影像特徵，只訓練最後的分類頭。資料少也能練，迭代很快。
- **過門檻後再三道確認**：武器定位、放大複查、持有者鎖定，壓低手機、水壺造成的誤報。
- **連續幀投票**：同一個人最近 8 次判讀有 2 次過門檻才報警，避免單幀誤判。
- **門檻用真實負例定**：在上萬張真實監視器空手畫面上，把誤報控制在 0.1% 以下。

### 資料
- 整合多個公開資料集，加上自己錄製的持械影片，訓練樣本約 12.7 萬筆（含畫質劣化版本）。
- **模擬監視器畫質**：縮小、模糊、雜訊、JPEG 壓縮，讓模型適應低畫質。
- **清洗標註**：用 5 折交叉驗證找出 396 筆可疑標註，移除後重練。
- **成對反例**：自錄持械畫面配上同一個人空手的畫面，避免模型認人不認武器。

### 成果
在新錄製、**沒有參與訓練**的監視器影片上測試（198 段，含持刀、持槍和空手）：

![成績](images/metrics.png)

| 指標 | 改版前 | 目前 |
|---|---|---|
| 漏報率 | 48.8% | **18.6%** |
| 誤報率 | 0.6% | 1.3% |
| 正確率 | 88.9% | **94.9%** |
| F1 | 0.67 | **0.88** |

- 刀的召回率從 33% 提升到 77%，誤報只從 1 段變 2 段（空手片段共 155 段）。
- 武器定位加入困難負例重練後，把一般物品誤框成武器的比例從 45% 降到 9%。
- 放大複查讓一般物品被判成武器的比例從 14% 降到 2%。

---

## 2. 可疑人員偵測（蒙面）

<img src="images/mask.jpg" width="48%">

- **定義**：頭套、面具、圍巾遮臉都算；車站裡戴安全帽也算；只戴口罩不算，但口罩＋墨鏡＋帽子遮住整張臉算。
- **做法**：沿用持械偵測的架構，偵測人 → 用姿勢關鍵點定位頭部 → 裁切頭部 → SigLIP2 特徵＋分類頭 → 連續幀投票。
- **資料**：正例必須確認遮臉物真的戴在頭上（頭部關鍵點落在遮臉物框內），手上拿著安全帽的當困難負例；人工審過 3,000 多人份的真實搶案監視器畫面。
- **成果**：誤報 2% 下，頭套／面具召回 96%、圍巾 91%、安全帽 90%（AUC 0.994）。
- **發現並修正的捷徑**：模型曾學到「戴眼鏡＝正常」，因為訓練資料裡戴眼鏡的幾乎都是負例。

---

## 3. 遺留物偵測

<img src="images/left_object.jpg" width="48%">

- **目標**：防範車站爆裂物。行李箱、背包、手提包在物主離開約 1.5 公尺後持續 15 秒，就報「遺留物」。
- **做法**：物件偵測＋追蹤找出物品和攜帶者 → 背景比對確認物品真的靜止 → SigLIP2 驗證是不是包 → 用人的身高當比例尺估距離，判斷物主有沒有離開。
- **規則細節**：影片一開始就在、沒被移動過的物品不報（座位區行李）；物主被擋住幾秒內仍算有人看管；路人經過不會被當成物主。
- **成果**：ABODA 公開資料集 11 支影片的誤報從 46 次降到 0 次。

---

## 周邊平台
為了加快資料迭代，另外做了一套內部平台：

- **自動標註平台**：多個偵測模型投票找框，視覺語言模型（VLM）判讀，人只審有疑慮的部分；設定檔驅動，可套用到其他偵測任務。
- **標註模型持續訓練**：人工審過的框拿來重練，新版考贏才換上。最近一輪找到率 52%→61%、框對率 48%→70%。
- **驗證平台**：選一個資料夾一鍵跑完整套流程，產出召回率、漏報、誤報和每支鏡頭的成績。
- **錄影與切片工具**：多路監視器同步錄影、切成測試片段。

## 技術
Python · PyTorch · Ultralytics YOLO11（偵測、姿勢）· SigLIP2 · Grounding DINO · SAM 2.1 · VLM（Claude、Qwen）· OpenCV · FFmpeg

## English Summary
Three real-time CCTV alert models for crowded public spaces such as train stations:
- **Armed person detection** (knife / stick / gun): person detection, then a frozen SigLIP2 encoder with a lightweight classification head, then weapon localization, zoom-in verification and holder locking. On newly recorded, unseen footage, the knife miss rate fell from 67% to 23% and F1 rose from 0.67 to 0.88.
- **Masked person detection**: pose-guided head crops plus a SigLIP2 head; recall of 90–96% at 2% false positive rate, AUC 0.994.
- **Abandoned object detection**: tracking plus background modeling plus owner-distance rules; false alarms on the ABODA benchmark fell from 46 to 0.
- **In-house tooling**: a multi-model voting auto-labeling platform with VLM review, and a one-click evaluation platform.

## 圖片來源
- 持械：刀、槍為本人在公司內部監視器前的測試畫面；棍棒為網路公開監視器影片。
- 蒙面：YouTube 公開監視器影片。
- 遺留物：ABODA 公開資料集。
