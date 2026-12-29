<div align="center">

**English** | [繁體中文](README.zh-TW.md)

# CCTV Security AI
### Armed person · Masked person · Abandoned object: alert before an attack happens

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-111F68)
![SigLIP2](https://img.shields.io/badge/SigLIP2-4285F4?logo=google&logoColor=white)
![SAM 2.1](https://img.shields.io/badge/SAM%202.1-0467DF?logo=meta&logoColor=white)
![VLM](https://img.shields.io/badge/VLM-Claude%20%26%20Qwen-D97757)

<img src="images/demo.gif" width="760">

<sub>Real CCTV footage. People holding a gun or a knife are locked onto and an alert fires as soon as the weapon appears. This is the output of the production model; faces are blurred.</sub>

</div>

---

## Highlights

| Metric | Result |
|---|---|
| 🔪 **Knife miss rate** | **67% → 23%** on newly recorded footage not used in training |
| 📈 **F1** | **0.67 → 0.88** with almost no increase in false alarms |
| 🎒 **Abandoned-object false alarms** | **46 → 0** on 11 videos of a public benchmark |
| 🎭 **Masked-person recognition** | **90–96%** recall at 2% false positive rate, AUC **0.994** |
| ⚡ **Real-time inference** | Runs directly on CCTV RTSP streams, about 3 GB of VRAM on a single GPU |

## What I did
The full path from zero to a deployable system:

- **Problem definition**: agreed classes, alert rules and acceptance metrics with stakeholders (e.g. "a false alarm is better than a miss", and how thresholds are set).
- **Data**: combined several public datasets, recorded my own CCTV test videos, cleaned the labels and designed hard negatives.
- **Models**: designed a multi-stage "detect the person → classify the person → verify" architecture, iterated to version 10.
- **Evaluation**: built a newly recorded test set kept out of training, and tracked miss rate, false alarm rate and F1 for every version.
- **Tooling**: built my own auto-labeling and evaluation platforms to shorten the label → train → test loop.

> These are company projects from my employment. Source code, model weights and data are not public; this page describes only the approach and results. Faces and identifiable locations are blurred. Some figures and platform screenshots are in Traditional Chinese.

| Project | Detects |
|---|---|
| [Armed person detection](#1-armed-person-detection) | People holding knives, sticks or guns |
| [Masked person detection](#2-masked-person-detection) | Deliberate face covering: balaclavas, masks, helmets, scarves |
| [Abandoned object detection](#3-abandoned-object-detection) | Suitcases, backpacks and handbags left behind by their owner |
| [Supporting platforms: data flywheel](#supporting-platforms-the-data-flywheel) | Auto-labeling, continuous training, one-click evaluation, recording and clipping |

---

## 1. Armed person detection

<p>
<img src="images/weapon_knife.jpg" height="170">
<img src="images/weapon_gun.jpg" height="170">
<img src="images/weapon_stick.jpg" height="170">
</p>

### Challenges
- **Weapons are tiny**: cameras are mounted high, so a knife is often only a few dozen pixels and frequently hidden by hands and the body.
- **Easy to false-alarm**: phones, water bottles, umbrellas and remotes all look like weapons at low resolution.
- **Little CCTV-view data**: public datasets are mostly close-up photos, very different from real surveillance footage.
- **Models learn the wrong thing**: self-recorded weapon clips feature only a few actors, so a model can memorize the person instead of the weapon.

### Architecture
![Architecture](images/architecture.png)

- **Box the person, not the weapon**: the output is the holder's person box, the weapon class and a confidence score. Judging the whole person is more stable than finding a small weapon directly.
- **Frozen foundation model + lightweight head**: SigLIP2 extracts image features and only the classification head is trained, so it learns from little data and iterates fast.
- **Three confirmations after the threshold**: weapon localization, zoom-in re-check and holder locking suppress false alarms from phones and bottles.
- **Temporal voting**: an alert fires only when 2 of a person's last 8 classifications pass the threshold, which avoids single-frame errors.
- **Thresholds set on real negatives**: on tens of thousands of real empty-handed CCTV frames, false alarms are kept below 0.1%.

### Data
- Several public datasets plus self-recorded weapon videos, about 127k training samples including degraded copies.
- **Simulated CCTV quality**: downscaling, blur, noise and JPEG compression make the model robust to low-quality video.
- **Label cleaning**: 5-fold cross-validation flagged 396 suspicious labels, which were removed before retraining.
- **Paired negatives**: each self-recorded armed frame is paired with the same person empty-handed, so the model can't recognize the person instead of the weapon.

### Results
Tested on newly recorded CCTV clips **not used in training** (198 clips with knives, guns and empty hands):

![Metrics](images/metrics.png)

| Metric | Before | Now |
|---|---|---|
| Miss rate | 48.8% | **18.6%** |
| False alarm rate | 0.6% | 1.3% |
| Accuracy | 88.9% | **94.9%** |
| F1 | 0.67 | **0.88** |

- Knife recall rose from 33% to 77%, while false alarms went only from 1 clip to 2 (of 155 empty-handed clips).
- Retraining the weapon localizer with hard negatives cut ordinary objects boxed as weapons from 45% to 9%.
- The zoom-in re-check cut ordinary objects classified as weapons from 14% to 2%.

---

## 2. Masked person detection

<img src="images/mask.jpg" width="48%">

### Definition
- Balaclavas, masks and scarves over the face all count, and so does **wearing a helmet inside a station** (motorcycle helmets are a common disguise in robberies).
- A surgical mask alone doesn't count, but **mask + sunglasses + cap covering the whole face** counts as deliberate covering.
- When the person faces away from the camera, only helmets are judged; everything else is "undetermined" rather than a guess.

### Approach
- Same structure as armed-person detection: detect the person → **locate the head with pose keypoints** → crop the head → SigLIP2 features + classification head (helmet / balaclava-mask / scarf) → temporal voting.
- When heads are tiny (about 30 px as people walk in), raising the pose model's input resolution from 640 to 1280 keeps distant people tracked, and **the alert comes earlier, at 5 s instead of 8.4 s**.

### Data
- Several public datasets plus extra motorcycle-helmet data. At most 250 frames per helmet video, with validation split by video so seen scenes don't leak into the test.
- **Positives must actually be worn**: the head keypoints must fall inside the covering's box, and a helmet held in the hand is a hard negative.
- **Manually reviewed 3,124 people in real robbery CCTV footage** to fix false negatives in public data where only the person, not the covering, had been labeled.

### Results
- At 2% false positive rate: balaclava/mask recall **96%**, scarf **91%**, helmet **90%** (AUC **0.994**).
- Adding motorcycle-helmet data raised helmet recall from 80% to 90%.
- **Found and fixed a model shortcut**: testing showed that balaclava wearers with glasses scored low. The cause was that almost everyone wearing glasses in the training data was a negative, so the model had learned "glasses = normal".

---

## 3. Abandoned object detection

<img src="images/left_object.jpg" width="48%">

### Rules (based on the PETS 2006 benchmark definition)
- A suitcase, backpack or handbag triggers "abandoned object" when **the owner moves about 1.5 m away** for **15 s**. Both time and distance are configurable.
- **Distance is estimated with human height as the scale**, so no camera calibration is needed.
- The owner is only "a person who actually carried the item", so passers-by are never taken for the owner. If the owner is occluded for a few seconds, the item still counts as attended.
- Items present from the start that never move are not reported (e.g. passengers' luggage in a seating area).

### Approach
- Object detection + tracking finds items and carriers → **background comparison** confirms the item is really stationary, not detection jitter → SigLIP2 verifies it is a bag → distance and time rules decide.
- After every rule change I re-ran the full test set and reviewed the alert frames of every video: 4 rounds, more than ten versions.

### Results
- ABODA public dataset, 11 videos: false alarms **46 → 0**.
- **Scheduled recording of 6 airport-lounge streams** from YouTube live feeds, sent automatically into the labeling pipeline as future training data.

---

## Supporting platforms: the data flywheel

Accurate models come from data, and plenty of data comes from **not labeling every image by hand**. I turned "record → label → train → evaluate" into a loop that keeps itself turning:

<p align="center"><img src="images/flywheel.png" width="560"></p>

### Auto-labeling platform
<img src="images/platform.jpg" width="100%">

<sub>Left: review screen, where each box shows how many models voted for it and the VLM's verdict. Right: project settings, with one config file for the pipeline and one per class.</sub>

- **Multi-model voting for boxes**: YOLO, Grounding DINO, YOLOE and remote detection services can be combined freely. A box is auto-accepted only when several models find it with high enough scores.
- **VLM as judge**: Claude, a local Qwen, or any OpenAI-compatible service (e.g. vLLM). Confidence is computed from **logprobs** rather than the text answer alone, and results are cached so nothing is paid for twice.
- **Actively hunting missed labels**: e.g. person-centric checks (is an item each person should carry missing a box?) and asking the VLM to count targets in the frame, with mismatches sent to human review. Small objects are tiled and upscaled automatically.
- **Quality control**: stratified sampling per class, with **error rate and miss rate measured separately**. Batches over the threshold are sent back for relabeling, and every human correction (delete, add, change class, adjust box) is logged.
- **Review UI**: one click generates a box with SAM 2.1; items can be marked as validation (kept out of training); filter by "why does this need review".
- **Prompt test page**: tests VLM prompts on human-reviewed data, finds the threshold giving < 2% false acceptance, and writes it back to the config in one click.
- **Config-driven and general-purpose**: one pipeline config per project and one config per class, with three templates (general objects, PPE compliance, small CCTV objects). Packaged as a one-click install so colleagues can run it on their own machines.

### Continuous training of the labeling model
- For photos the model missed, several images are tiled into one and sent in batches for Claude to point out the locations: **324 of 389 images boxed, for about US$7.8 in 15 minutes**.
- Retrained after 2,800+ human-reviewed images and tested on a fixed exam. **The new model is swapped in only if it wins**, so quality never regresses.
- Two training rounds: find rate 29% → 56%, then 52% → 61%; correct-box rate 18% → 65%, then 48% → 70% (the second round used a larger exam).

### Evaluation platform
- Pick a folder (subfolder names are the labels) and **run the full production pipeline in one click**, on photos or video clips.
- Reports recall, miss rate, precision, false alarm rate, per-camera scores and alert latency.
- **Every miss comes with a reason** (e.g. "the localizer didn't box the weapon"), showing what data the next round needs.

### Recording and clipping
- Synchronized multi-camera recording, cut into test clips that can go straight to evaluation: record → clip → evaluate in one flow.

## Tech
Python · PyTorch · Ultralytics YOLO11 (detection, pose) · SigLIP2 · Grounding DINO · SAM 2.1 · VLMs (Claude, Qwen) · OpenCV · FFmpeg

## Image sources
- Armed person: the knife and gun shots are my own tests in front of internal company cameras; the stick shot is from public CCTV footage online.
- Masked person: public CCTV videos on YouTube.
- Abandoned object: the ABODA public dataset.
