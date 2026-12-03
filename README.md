# smileAI

## 作成環境
- Python3以降(Python3.11以降推奨)
- google colab(gpu加速のために使用Nvidiaチップ×6GB以上のVRAM搭載PCあればそれでも可能)
- PyTorch(モデルのトレーニング使用)
- 主なライブラリ: `opencv-python`, `onnxruntime`
- データセット: `celebA`
- 顔検出補助利用

です。」

## 主な機能・システム構成

- **顔検出（Detection）**: 画像内の顔領域の切り出し（MediaPipe）
- **笑顔の検出・識別（Recognition）**: MobileNetV3をベースにトレーニングされたonnxモデルによって笑顔の確率0〜1の範囲で判別
- **システム連携**: ブラウザ側でカメラ情報を取得して、**顔検出**を利用して切り出した顔部分を**笑顔の検出**に渡し、返ってきた結果をカメラ画面内に表示、画面下部のスライドバーで指定した閾値を超えた際は笑顔と認識して顔の周りの囲みが緑色になる

```text
[カメラ / 入力画像]
       │
       ▼
[MediaPipe 顔検出] ── 顔領域のバウンディングボックス抽出・切り抜き
       │
       ▼
[リサイズ・正規化] ── 128×128 RGB / 画素値 [0.0, 1.0]（NCHW形式）
       │
       ▼
[smile_detector.onnx] ── モデル内部で ImageNet正規化 → MobileNetV3 → Sigmoid
       │
       ▼
[判定結果出力] ── 笑顔確率 `smile_prob`（0.0 〜 1.0）を画面表示・連携
```
## モデル仕様（`smile_detector.onnx`）

| 項目 | 仕様 |
| :--- | :--- |
| **ベースモデル** | MobileNetV3-Small（ImageNet 事前学習済み重み） |
| **学習データセット** | Hugging Face `tpremoli/CelebA-attrs`（`Smiling` 属性） |
| **入力テンソル** | `input`: `float32`, shape `[batch_size, 3, 128, 128]`, 値域 `[0.0, 1.0]` |
| **出力テンソル** | `smile_prob`: `float32`, shape `[batch_size, 1]`, 値域 `[0.0, 1.0]` |
| **ONNX Opset** | 17（単一ファイル形式 / 外部データなし） |

## モデルのトレーニング方法(学術・非商用)
1. VScodeなどのIDEやcolabなどのPythonが実行可能な環境でターミナルに下のコマンドを打ち必要なライブラリをダウンロードする  
```bash
!pip install -q datasets onnx 
```
3. このリポジトリ内のmodelフォルダ下にあるtraning.pyコードをコピーして実行する   
(上記のコードにはデータセットの自動取得・モデルのトレーニング・トレーニングモデルのonnx形式でのエクスポートまでが含まれており、トレーニングが完了したモデルが出力される)
4. 出力されたonnxモデルを読み込み画像の判定を行う

## すぐに利用する場合
このリポジトリにはgithubpagesが設定されており、事前にトレーニングされたモデルと実行環境を使って動作の確認が可能です
