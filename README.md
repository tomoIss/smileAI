# Smile Detector（リアルタイム笑顔検出 Webシステム）

Webカメラの映像から顔を検出し、リアルタイムで「笑顔度（Smile Probability）」を判定・可視化するクライアントサイドAIシステムです。  
サーバーへの画像送信は一切行わず、**MediaPipe**（顔検出）と独自学習した軽量モデル **MobileNetV3-Small / ONNX**（笑顔判定）をブラウザ上の WebAssembly（SIMD）で高速に実行します。

## ライブデモ

ブラウザからすぐに動作を試せます（カメラ権限を許可してご利用ください）。  
👉 **https://tomoiss.github.io/smileAI/**

## 主な特徴

- **完全ブラウザ完結（サーバーレス推論）**: カメラ映像は端末内のみで処理され、外部サーバーへ送信されません。
- **複数人の同時判定に対応**: 検出されたすべての顔（20×20px以上）に対して笑顔判定を行い、バウンディングボックスと確率（`SMILE` / `NEUTRAL`）をリアルタイム描画します。
- **軽量バンドル＆高速起動**: ONNX Runtime Web は WASM 軽量版（`ort.wasm.min.js`）のみを読み込み、さらに Cache API + `localStorage` による **12時間TTLモデルキャッシュ** で2回目以降の起動を高速化しています。
- **リアルタイム操作・計測UI**:
  - **笑顔判定しきい値スライダー**: `0.10` 〜 `0.95`（デフォルト `0.50`）の範囲でリアルタイム調整可能
  - **前面 / 背面カメラ切替**: 前面カメラ時は映像をミラー表示しつつ、ラベル文字は反転補正して読みやすく描画
  - **パフォーマンス計測表示**: リアルタイムの `FPS` と `推論時間 (ms)` を画面下部に表示

## システム構成・処理フロー

前処理（ImageNet正規化）と出力変換（Sigmoid）を ONNX モデル内部に内包しているため、ブラウザ側のテンソル生成を最小限の負荷に抑えています。

```text
[Webカメラ映像 (640×480 ideal, 80ms間隔 / 最大約12.5fps)]
       │
       ▼
[MediaPipe FaceDetector] ── BlazeFace (float16) により顔バウンディングボックスを取得
       │                    └─ 幅・高さ 20px 未満の微小検出はスキップ
       ▼
[顔領域クロップ・前処理] ── 長辺基準 + 上下左右20%パディングで正方形切り抜き
       │                    └─ 128×128 RGB にリサイズ & [0.0, 1.0] 正規化 (NCHW)
       ▼
[ONNX Runtime Web (WASM)] ── `smile_detector 2.onnx` 推論（実行後に Tensor を自動解放）
       │                    └─ モデル内部で ImageNet正規化 → MobileNetV3-Small → Sigmoid
       ▼
[結果描画・UI更新] ────── しきい値判定（`SMILE`: 緑 `#22c55e` / `NEUTRAL`: 橙 `#f59e0b`）
                            └─ ミラー時のラベル反転補正・FPS / 推論時間(ms)の更新
```

## ファイル構成

```text
.
├── index.html               # UIレイアウト・ONNX Runtime Web 読み込み
├── style.css                # スタイルシート（ステージ・ミラー反転・コントロールUI）
├── app.js                   # カメラ制御・モデルキャッシュ・MediaPipe & ONNX推論ループ
├── smile_detector 2.onnx    # 学習済み笑顔判定モデル（Web推論用）
├── train_smile_detector.py  # モデル学習・ONNXエクスポート用スクリプト
└── LICENSE                  # MIT License
```

## 技術スタック・モデル仕様

### フロントエンド（推論）
- **言語 / 構成**: HTML5 / CSS3 / Vanilla JavaScript（ES Modules、ビルドツール不要）
- **顔検出**: `@mediapipe/tasks-vision@0.10.18`（`blaze_face_short_range.tflite`, CPU Delegate, `minDetectionConfidence: 0.5`）
- **笑顔推論**: `onnxruntime-web@1.23.2`（`ort.wasm.min.js`, WASM / SIMD有効, シングルスレッド）
- **キャッシュ制御**: Cache API（`smileai-models-v1`）+ `localStorage`（TTL: 12時間）

### 笑顔判定モデル（ONNX）

| 項目 | 仕様 |
| :--- | :--- |
| **ベースモデル** | MobileNetV3-Small（ImageNet 事前学習済み重み `IMAGENET1K_V1`） |
| **学習データセット** | Hugging Face `tpremoli/CelebA-attrs`（`Smiling` 属性） |
| **入力テンソル** | `input`: `float32`, shape `[batch_size, 3, 128, 128]`, 値域 `[0.0, 1.0]` |
| **出力テンソル** | `smile_prob`: `float32`, shape `[batch_size, 1]`, 値域 `[0.0, 1.0]` |
| **ONNX Opset** | 17（単一ファイル形式 / 外部データなし） |

## クイックスタート（ローカル実行）

カメラ API（`navigator.mediaDevices.getUserMedia`）および Cache API を動作させるため、**HTTPS 環境（GitHub Pages 等）または `localhost`** で配信してください（`file://` 直開きでは動作しません）。

1. **リポジトリのクローン**
   ```bash
   git clone https://github.com
   cd smileAI
   ```

2. **ローカルサーバーで起動**
   ```bash
   # Python を使用する場合
   python -m http.server 8000

   # Node.js (npx) を使用する場合
   npx serve .
   ```

3. **ブラウザでアクセス**
   `http://localhost:8000` を開き、ステータスが「準備完了」になったら **「カメラ開始」** をクリックします。

## モデルのトレーニング手順

Google Colab などの GPU 環境で笑顔判定モデルを再学習し、ONNX ファイルを生成する手順です。

### 1. 実行環境・依存パッケージ

- Python 3.10+（GPU / CUDA 環境推奨）
- 依存ライブラリのインストール:
  ```bash
  pip install torch torchvision datasets onnx numpy
  ```

### 2. データセットと学習設計のポイント

- **クラスバランス調整**: `tpremoli/CelebA-attrs` から笑顔（`1`）・非笑顔（`0`）を同数ずつサンプリングし、ラベルの偏りを防いでいます（デフォルト: 学習 80,000枚 / 検証 4,000枚）。
- **MediaPipe 切り抜きズレへの耐性（Data Augmentation）**: Web推論時のバウンディングボックスのズレや照明変化に対応するため、学習時に以下の拡張を適用しています。
  - `RandomResizedCrop(128, scale=(0.65, 1.0), ratio=(0.85, 1.15))`
  - `RandomHorizontalFlip(p=0.5)` / `RandomRotation(degrees=12)`
  - `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2)`
- **推論パイプラインのモデル内包**: `SmileNet` 内に ImageNet 平均・標準偏差による正規化バッファを組み込み、エクスポート時に `SmileNetInference` で `torch.sigmoid` を結合することで、JS側の前処理・後処理を最小化しています。

### 3. 学習・ONNXエクスポートの実行

```bash
python train_smile_detector.py
```

**主なハイパーパラメータ（スクリプト上部で変更可能）:**

| パラメータ | デフォルト値 | 説明 |
| :--- | :--- | :--- |
| `IMG_SIZE` | `128` | 入力画像サイズ（128×128） |
| `BATCH_SIZE` | `64` | バッチサイズ |
| `EPOCHS` | `8` | 学習エポック数（AdamW + CosineAnnealingLR） |
| `LR` | `3e-4` | 初期学習率（`weight_decay=1e-4`） |
| `TRAIN_SAMPLES` | `80000` | 学習サンプル総数（最大約16万枚まで拡張可能） |

**出力ファイル・差し替え手順:**
- `smile_detector_best.pth`: 検証精度（Validation Accuracy）が最高だった PyTorch 重み
- `smile_detector.onnx`: Web推論用の単一 ONNX モデル（Google Colab 実行時は自動ダウンロードされます）
- モデルを差し替える場合は、出力された `.onnx` ファイルをルートディレクトリに配置し、`app.js` 内の `SMILE_MODEL_URL` を新しいファイル名に合わせて更新してください（キャッシュを即座に反映したい場合は `MODEL_CACHE_NAME` のバージョンを更新します）。

## 注意事項・制限事項

- **動作環境要件**: セキュアコンテキスト（HTTPS または `localhost`）および WebAssembly 対応ブラウザが必要です。
- **認識精度の限界**: 学習データ（CelebA）の特性上、極端な横顔、マスクや手による口元の遮蔽、極端な暗所では判定精度が低下することがあります。

## ライセンス

- **ソースコード**: [MIT License](https://opensource.org)（著作権表示および本許諾表示を記載することを条件に、自由な使用・複製・改変・再配布・商用利用が認められます）
- **学習データセット**: CelebA データセットの利用規約（非商用研究目的等）に準拠します。学習済みモデルを再配布・商用利用される場合は、元データセットの規約もあわせてご確認ください。
- **使用ライブラリ**: MediaPipe Tasks Vision（Apache License 2.0） / ONNX Runtime Web（MIT License）
