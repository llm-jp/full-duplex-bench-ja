# Full-Duplex-Bench-JA

**日本語フルデュプレックス音声対話モデル**のターンテイキング評価ツールキット。
[Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench)(Lin et al., 2025、[arXiv:2503.04721](https://arxiv.org/abs/2503.04721))の
評価設計を日本語に持ち込んだもので、**人手注釈を必要としない**のが特徴です。
実対話コーパス(LLM-jp-Zoom1)の一方の話者(A)の音声をモデルに聞かせ、応答のタイミングを採点します。
評価する場面(話し終わりと、発話の途中のポーズ)は、録音の中の実際の話者交替とポーズから自動で取り出します。
Smooth Turn-Taking は、対話相手(人間 B)がターンを取った場面でモデルもターンを取るかを測ります。
Pause Handling は、聴取実験で人の判断と合った指標(ポーズに反応したか、相手に被せなかったか)で測ります。

**範囲**: Full-Duplex-Bench v1 の 4 課題(Pause Handling / Backchanneling / Smooth Turn-Taking / User Interruption)のうち、相手(話者 A)の音声を固定して測れる 2 課題(Pause Handling、Smooth Turn-Taking)を日本語の実対話で実装しています。
Backchanneling(システムの相槌)は事象の定義だけを公開しており、採点していません。User Interruption(ユーザの割り込み)と、v1.5 が扱う重なりの場面(ユーザの相槌、第三者・背景の発話)には未対応です(下の「ロードマップ」)。
課題ごとの対応と、判定のルールの違いは「[Full-Duplex-Bench v1 / v1.5 との対応](#full-duplex-bench-v1--v15-との対応)」にまとめています。英語の Full-Duplex-Bench の数値とは比べられません。

- リーダーボード: <https://llm-jp.github.io/full-duplex-bench-ja/>
  (`docs/` を GitHub Pages で配信。結果は `docs/results.json`、サンプル音声は `docs/samples/`)。
  順位は課題ごとに付けています。Smooth Turn-Taking は **TOR**(Full-Duplex-Bench の二値指標を日本語向けに実装し直したもの。話し終わりでターンを取った割合)、
  Pause Handling は **ポーズに反応しなかった割合と、相手に被せて話し続けた割合の和**(0.2.0 から。小さいほど良い)です。
  Pause の TOR は「黙るほど良い」定義で、聴取実験では人の判断と逆を向いたため(リーダーボードの「人の判断との検証」)、順位には使わず参考値として併記しています。
  **VAP-distance は実験的指標**です。人の判断との照合は聴取実験 1 回(2026-11)だけで、Pause では人の選好と合わなかったため参考値として併記し、
  既定の config では無効にしています(`metrics.vap_distance.enabled: true` で有効化)。
  掲載中の値(2026-11-15 に採点し直したもの、9 システム)は、人間側の発話境界を音声で付け直す設定(`detection.boundaries: audio`)、
  ASJ の講演論文(下の「引用」。以下「論文」)と同じ書き起こし(ReazonSpeech-ESPnet で書き起こし、WhisperX で文字の時刻を整列)、既定の MIT チェックポイント(`maai-kyoto/vap_jp_kyoto`、下記)で採点したもので、
  **境界・書き起こし・チェックポイントが違う値は比較できません**(`docs/results.json` の `boundaries` / `asr` / `vap_checkpoint` に記録しています)。
  掲載は Pause Handling と Smooth Turn-Taking の 2 タスクです。bc(相槌)は転写の閾値に依存する実験的タスクとしてコードにだけ残し、既定では採点しません。
  人の判断との検証(2026-11、クラウドソーシング 150 人)の要点もリーダーボードに載せています。
- 英語版 README: [README.en.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/README.en.md)

**Quick start**(LLM-jp-Zoom1 が手元にある場合。合成データでの 1 分の動作確認は下の「[クイックスタート](#クイックスタート)」1.)

```bash
uv sync --group asr-reazon-whisperx                        # 1. インストール(ASR バックエンドを 1 つ)
uv run fdbja reconstruct --config configs/default.yaml     # 2. 評価クリップを作る(config の corpus.zoom1_root を設定)
# 応答を用意: `fdbja infer`(+ `fdbja check-responses` で点検)+ `fdbja transcribe`、または combined.wav を置く(「[モデルアダプタ](#モデルアダプタ)」)
uv run fdbja score-offline --config configs/default.yaml   # 3. 採点 → results/summary.json
uv run fdbja leaderboard --reference docs/results.json     # 4. リーダーボードと同じ順位で掲載値と並べる
```

**目次**: [前提条件](#前提条件) / [クイックスタート](#クイックスタート) / [主要コマンド](#主要コマンド) /
[何を評価するか](#何を評価するか)([既知の限界](#既知の限界)) / [構成](#構成) / [データ](#データ) / [ライセンス](#ライセンス) /
[引用](#引用) / [ロードマップ](#ロードマップ) / [変更履歴](#バージョン--変更履歴) / [トラブルシュート](#トラブルシュート) / [謝辞](#謝辞)

## 前提条件

| 用途 | 必要なもの |
|------|-----------|
| 採点(二値 TOR) | Python 3.10 以上、[uv](https://docs.astral.sh/uv/) |
| 採点(VAP-distance) | 上に加えて `.[vap]`(torch)、[VAP-Realtime](https://github.com/inokoj/VAP-Realtime) のローカル clone(CPC エンコーダ同梱)、日本語 VAP チェックポイント [`maai-kyoto/vap_jp_kyoto`](https://huggingface.co/maai-kyoto/vap_jp_kyoto) の `vap_state_dict_jp_kyoto_20hz_2500msec.pt`(MIT。リビジョン固定で取得)を `<VAP_REALTIME_ROOT>/asset/vap/` に置く。手順は下の「VAP-distance の準備」 |
| モデル出力の ASR 転写(`transcribe`) | いずれか 1 つの dependency group(clone した場所で `uv sync --group <名前>`): `asr-reazon-whisperx`(既定。ReazonSpeech-ESPnet + WhisperX。論文の数値を出した経路)/ `asr-nemo`(ReazonSpeech NeMo v2、整列器なしで高速)/ `asr-k2`(ReazonSpeech k2 v2、CPU 可)。モデルの重みは初回実行時に Hugging Face Hub から取得 |
| 評価クリップの生成 | LLM-jp-Zoom1 のローカルコピー([DATASET.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/DATASET.md))、または自前の 2 チャネル対話の録音(下の「3. 自前の 2 チャネル対話から評価セットを作る」) |
| モデル推論(`infer`) | 評価対象に応じて Moshi 系 WebSocket サーバ、`GOOGLE_API_KEY`、`OPENAI_API_KEY`、`XAI_API_KEY`。自作モデルは `ModelAdapter` を実装する(「モデルアダプタ」) |
| 常時発話のベースライン(`always_talk`、既定の `source: auto`) | `.[always-talk]`(pyopenjtalk。初回に Open JTalk で 60 秒の音声ループを合成)。入れない場合は `source_wav` に音声ファイルを指定 |
| GPU | ロックファイルの torch は PyPI の Linux 版(CUDA 13.0 ビルド)で、NVIDIA ドライバ 580 以上が必要。古いドライバでは下の「GPU ドライバが古い場合」の手順で入れ替える |

### GPU ドライバが古い場合(torch の入れ替えと `--no-sync`)

`nvidia-smi` の右上の `CUDA Version` が 12.x(例: ドライバ 550 系 = CUDA 12.4)の環境では、ロックされた torch は GPU を使えません
(CPU に落ちる、または `CUDA driver version is insufficient` などのエラー)。依存を入れたあと、ドライバに合う CUDA の版の torch に入れ替えます。

```bash
nvidia-smi | head -4                                        # 右上の CUDA Version を確認
uv sync --group asr-reazon-whisperx                         # まず通常どおり入れる
uv pip install --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.x のドライバ向け
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run --no-sync fdbja transcribe --config configs/default.yaml
```

**入れ替えたあとは `uv run --no-sync`(または環境変数 `UV_NO_SYNC=1`)で実行してください。**
`uv run` と `uv sync` は既定で環境をロックファイルに合わせ直すため、`--no-sync` を付けないと torch が CUDA 13.0 版に戻ります。
index の URL の末尾(`cu126` など)は、[PyTorch の配布一覧](https://pytorch.org/get-started/locally/)でドライバが対応するものを選んでください。

## クイックスタート

### 1. 動作確認(合成データ)

LLM-jp-Zoom1 が手元に無くても、合成の小さなコーパスでパイプライン全体
(`reconstruct` → `infer` → `transcribe` → `score-offline`)を通せます。
モデルサーバ・API キー・音声認識モデルは不要で、CPU で 1 分かかりません。
音声は振幅変調した雑音、文字は仮の記号なので、**出てくる数値に意味はありません**(インストールと配線の確認用)。

```bash
git clone https://github.com/llm-jp/full-duplex-bench-ja.git && cd full-duplex-bench-ja
uv sync                                                                          # コア + 開発ツール
uv run python examples/dummy/make_dummy_corpus.py --out data/dummy_zoom1          # 合成コーパス(10 セッション)
uv run fdbja reconstruct --config examples/dummy/config.yaml                     # 事象検出 → 20 秒クリップ + manifest
uv run fdbja infer --config examples/dummy/config.yaml                           # 自明なベースライン 2 本の応答を生成
uv run python examples/dummy/energy_asr.py --config examples/dummy/config.yaml   # 応答を jchat に(音量ベースの代用品)
uv run fdbja score-offline --config examples/dummy/config.yaml                   # 採点 → results/dummy/results.json
```

常時沈黙(`silence_baseline`)が両タスクで TOR 0、常時発話(`always_talk_baseline`)が Pause で TOR 1 になれば正常です
(代用品の転写は常時発話を 1 つの長い発話として返すので、Smooth TT の判定窓に発話の開始が無く TOR 0 になります)。
`examples/dummy/energy_asr.py` は、自前の ASR を `fdbja.asr.register_backend` で登録して `transcribe` に使う例にもなっています。
VAP-distance も確かめる場合は、下の「VAP-distance の準備」を済ませ、`examples/dummy/config.yaml` の
`metrics.vap_distance.enabled` を `true` にして `score-offline` を再実行します(CPU で数分)。

### 2. 実データで評価する

```bash
uv sync --group asr-reazon-whisperx                         # ASR バックエンド(1 つ選ぶ。下の表を参照)
# configs/default.yaml の corpus.zoom1_root を LLM-jp-Zoom1 の場所に、models を評価対象に合わせて書き換える
uv run fdbja reconstruct --config configs/default.yaml      # LLM-jp-Zoom1 → 事象検出 → 20 秒クリップ + manifest
uv run fdbja infer --config configs/default.yaml            # 話者 A の音声をモデルに流し応答を録る
uv run fdbja check-responses --config configs/default.yaml --out results/response_check   # 取得した応答の点検(採点の前に)
uv run fdbja transcribe --config configs/default.yaml       # モデル応答を文字単位の jchat に転写
uv run fdbja score-offline --config configs/default.yaml    # 評価ディレクトリの出力を採点
```

`score-offline` は `corpus.eval_dir`(既定 `./data/eval`)配下の次のファイルを読みます
(パスの雛形は config の `layout` で変更できます)。

```
data/eval/
  pause/<clip>.wav                       # 評価クリップ(ステレオ 16 kHz、ch0 = 話者 A、ch1 = 人間 B)
  pause/<clip>.json                      # 同クリップの jchat 転写(正解事象の検出に使う)
  pause_<model>_output/<clip>/combined.wav   # モデル出力(ch0 = 話者 A、ch1 = モデル応答)
  pause_<model>_asr/text/<clip>.json         # モデル応答の jchat 転写(TOR の判定に使う)
  smooth_tt/... , bc/...                 # 他タスクも同じ形
```

自分のモデルを採点する最短経路は、(1) `reconstruct` で評価クリップを作る、
(2) 各クリップの `combined.wav` を上の場所に置く(config では `adapter: offline`)か、`ModelAdapter` を実装して `infer` で生成する(下の「モデルアダプタ」)、
(3) `transcribe` で応答側チャンネル(ch1)を jchat に転写する、(4) `score-offline` を走らせる、の 4 段です。
config の `models` に `name` と `domain: in|out` を追加してください。

### 3. 自前の 2 チャネル対話から評価セットを作る

LLM-jp-Zoom1 の評価データは公開準備中です([DATASET.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/DATASET.md))。それまでの間、または別の領域で評価したい場合は、
手元の 2 人対話の録音から同じ手順で評価セットを作れます。必要なのは次の 2 つです。

- **ステレオの音声**(wav / flac、サンプリング周波数は任意): ch0 = 話者 A(モデルに聞かせる側)、ch1 = 話者 B(正解の振る舞いをする人間)。
  話者ごとに別に録ったもの(オンライン会議の話者別録音など)を 2 チャネルにまとめてください。1 チャネルの混合音声は使えません。
- **文字単位の時刻付き転写(jchat)**: 録音ごとに 1 つの JSON。1 文字 1 要素の配列で、各要素は次の 4 つのキーを持ちます。

```json
[
  {"speaker": "A", "word": "こ", "start": 0.52, "end": 0.61},
  {"speaker": "A", "word": "ん", "start": 0.61, "end": 0.70},
  {"speaker": "B", "word": "は", "start": 3.10, "end": 3.18}
]
```

`speaker` は `A`(ch0)か `B`(ch1)のどちらかで、**両方が必要**です(事象の検出は A と B の発話の並びを見ます)。
`word` は 1 文字、`start` / `end` は録音の先頭からの秒です。手元に転写が無ければ `transcribe` の `--wav` で作れます。
`--channel` と `--speaker` を並べると、2 つのチャンネルを別々に書き起こして 1 つの jchat にまとめます
(`--speaker` を省くと全文字が `B` になります。モデル応答を書き起こすための既定です)。

```bash
# my_dialogues/audio/<録音名>.wav(ステレオ、ch0 = A、ch1 = B)から my_dialogues/text/<録音名>.json を作る
uv run fdbja transcribe --wav my_dialogues/audio/*.wav --channel 0 1 --speaker A B --out my_dialogues/text
```

次に、config の `corpus` を `layout: generic` にして `reconstruct` を走らせます。`generic` では `text_dir` 配下の
すべての `*.json` を 1 録音とみなし、`audio_dir` 配下で**ファイル名(拡張子を除く)が同じ**音声と組にします(サブディレクトリは自由)。

```yaml
corpus:
  layout: generic              # zoom1(既定。<text_dir>/<セッション>/<録音>.json と <audio_dir>/<セッション>/<録音>.wav)| generic
  text_dir: ./my_dialogues/text
  audio_dir: ./my_dialogues/audio
  eval_dir: ./data/my_eval
```

`reconstruct --layout generic` でも指定できます。以降の `infer` → `transcribe` → `score-offline` は実データの場合と同じです。
合成データで一通り試すには次のとおりです(数値に意味はありません)。

```bash
uv run python examples/dummy/make_dummy_corpus.py --out data/my_dialogues --layout generic --audio-only   # ステレオ音声だけを作る
uv run python examples/dummy/energy_asr.py --backend energy --wav data/my_dialogues/audio/*.wav \
    --channel 0 1 --speaker A B --out data/my_dialogues/text                                     # 音量ベースの代用品で jchat を作る
uv run fdbja reconstruct --config examples/dummy/config_own_dialogues.yaml
uv run fdbja infer --config examples/dummy/config_own_dialogues.yaml
uv run python examples/dummy/energy_asr.py --config examples/dummy/config_own_dialogues.yaml
uv run fdbja score-offline --config examples/dummy/config_own_dialogues.yaml
```

注意点:

- 事象の検出は文字の時刻だけで行います(Pause = A のターン内の 0.4〜1.0 秒の間で B が黙っている、Smooth TT = A が 4 秒以上話し、0.4 秒未満の間をおいて B が 4 秒以上話す)。
  文字の時刻の精度がそのまま事象の境界の精度になるので、`detection.boundaries: audio`(下の節)で人間側の境界を音声に付け直すことを勧めます。
- クリップは 20 秒で、20 秒より短い録音からは作れません。
- 自前の評価セットの数値は LLM-jp-Zoom1 の評価セット(リーダーボード)とは比較できません。データの出典・事象数・設定を添えて報告してください。

### 4. 自分の 2 チャネル音声を測る(`fdbja measure`)

評価セットを使わずに、手元の対話の録音(ユーザとシステムが別々のチャネルに入った wav)からタイミングの統計を出します。
転写も注釈も要らず、基本依存(numpy / soundfile / pyyaml)だけで動きます(`uv sync` のみ、extra は不要)。
0.2.0 からは PyPI でも配布しており、リポジトリを clone せずに `pip install fdbja` で入れて `fdbja measure rec.wav` と呼べます
(その場合は下のコマンドの `uv run` を外してください)。

```bash
uv run fdbja measure rec.wav --condition model=my-model      # ch0 = ユーザ、ch1 = システム(逆なら --user-channel 1)
uv run fdbja measure recordings/ --json out.json             # ディレクトリ: 録音ごとの行と全体の集計
uv run fdbja make-profile human_dialogues/ --language ja --relationship strangers \
    --situation chat --medium "video call" -o profile.json   # 人どうしの録音から基準プロファイルを作る
uv run fdbja measure rec.wav --profile profile.json          # 人の規範からの外れも出す(--target both と同じ)
uv run fdbja measure rec.wav --profile profile.json --target human-likeness   # 人の規範からの外れだけ
```

```python
from fdbja import measure, load_profile, make_profile
m = measure("rec.wav", conditions={"model": "my-model"})    # mono 2 本なら measure("user.wav", "system.wav")
print(m.stats["turn_end"]["latency_median"], m.signature)    # numpy 配列なら measure(x, sample_rate=16000)
```

出力の基本は次の記述統計です(音量ベースの検出器で、音声だけから事象を検出します)。
これに、`--target` で選んだ対象のスコアが付きます(下の「何に照らして測るか」)。

| 事象 | 出力 |
|---|---|
| ユーザのターンの終わり | 応答の遅延(符号つき。負 = ユーザが話し終える前に話し始めた)の中央値・四分位・件数、応答なしの割合、システムが話している最中で数えなかったターンの終わりの件数と割合 |
| ユーザのターン内のポーズ(0.4〜1.0 秒) | システムが声を出した割合。1.5 秒以下を「短い発声」、それより長いものを「長い発声」に分ける |
| ユーザの発話中にシステムが話し始めた箇所 | 回数(ユーザの発話 1 分あたり)、両者が同時に声を出していた時間の割合 |
| 全体 | 話者ごとの発話時間の割合 |

レポートの末尾には、上の値を文にした記述も出ます(`--lang ja` で日本語、既定は英語。Python では `fdbja.measurement.describe(m, lang="ja")`)。
値を言い換えるだけで、閾値による判定やシステムどうしの比較は含みません。`--profile` を渡したときは、プロファイルの名前と許容範囲を挙げて、
応答の始まりが範囲内だった割合を述べます。`--json` の出力は変わりません。

- **リーダーボードの数値とは比較できません**。事象を録音そのものから検出しており(評価セットの固定の事象ではない)、転写も使いません。
  取り違えないよう、キー名も `results.json` とは別にしてあります。
- ポーズの中の「短い発声 / 長い発声」は**長さだけで判定**しています。相槌かどうか、ターンを取ったかどうかは見ていません。
- 数値には出力の `signature`(バージョン・検出の設定・プロファイル・スコアの対象・チャネルの割り当てを 1 行にしたもの。例:
  `fdbja:0.3.0|measure|vad:energy(p56)|events:default|profile:none|target:listener-judgement|ch:user=0,sys=1`)と、録音の条件を添えて報告してください。
  録音の条件は `--condition key=value` で出力に残せます(モデル、声、プロンプト、回線など。key は自由)。
  プロンプトの中身を出したくないときは `--condition-file prompt=prompt.txt` でハッシュだけを記録できます。
- 閾値は `--set turn_min_seconds=4`(Python では `config={"turn_min_seconds": 4}`)のように変えられ、変えた項目は `signature` に出ます。
  既定値はベンチマークのルール定数です(応答の窓 −0.5〜+2.0 秒、短い発声の上限 1.5 秒、0.1 秒未満の重なりは無視 など)。
  `turn_min_seconds` を 4 にしても、ベンチマークの注釈の事象との一致は上がりません(既定は 1.5)。
- システムが話している最中に来たユーザのターンの終わりは数えません(応答の遅延を定義できないため)。
  話し続けるシステムではこの割合(`turn_end.skipped_system_speaking_rate`)が大きくなり、応答なしの割合と遅延は残ったターンの終わりだけの値になります。
  割合が 0.3 以上のときは警告を出します(0.3 は目安で、検証した値ではありません)。
- **何に照らして測るか(`--target`)**。記述統計(層 a)に加えて、次の 2 つの対象のスコアを出せます。
  2 つは別のキーで返ります。引数によって同じキーの意味が変わることはありません。選んだ対象は `signature` に入り、
  JSON の `layers` にどの値がどの層に属するかが、`layers_reported` に出力した層が入ります。
  - `listener-judgement`(聴取者の判断、層 c。`--profile` なしの既定): ポーズに対する無反応と割り込みの割合の和
    (`pause_reaction_penalty`。0〜2。小さいほど、聴取実験で聴取者が自然と判断した側の振る舞いに近い。
    `metrics/pause_response.py` のルールを、ここで検出したポーズに適用したもの)。
    プロファイルは要りません。このルールは、構成を決めた聴取実験とは別の、判定の基準と分析の手順を先に決めた聴取実験 1 回で、
    第三者の聴取者が自然と判断した側との対応を確認しています(下の「提案指標」)。
    確認したのはベンチマークの固定のポーズの事象の上でであり、`measure` が自分で検出したポーズの上では確認していません。
    ターンの終わりについて、同じように確認した指標はまだありません。
    また、聴取者が自然と判断することと、対話の当事者が好むことは同じとは限りません。
  - `human-likeness`(人間らしさ、層 b。`--profile` が必要): 応答の遅延がプロファイルの許容範囲に入った割合と、許容範囲からの外れ(秒)。
    **応答なしは許容範囲の外として数えます**。「人のふるまいに近いか」を表す値で、「聴取者が自然と判断するか」を表すとは限りません。
  - `both`(`--profile` を渡したときの既定): 両方。

  `--profile` なしで `human-likeness` / `both` を指定するとエラーになります(比べる規範が無いため)。綴りは `listener-judgment` も受け付けます。
  Python では `measure("rec.wav", profile="profile.json", target="human-likeness")`。

  `make-profile` で作ったプロファイルは、基準にした録音自身を同じ設定で採点した値(`reference_score`)を持ち、`measure` は各スコアの横にその値を並べます。
  人どうしの録音でも許容範囲に入った割合は 1 に届かないので、スコアはこの値と比べて解釈してください(同じ録音での値なので、楽観的な目安です)。
  同梱のプロファイルは `generic` だけです。これはルール定数だけから作ったもので、**人の対話のデータに基づく規範ではありません**
  (許容範囲 = 応答の窓なので、許容範囲に入った割合は応答ありの割合と同じ値になります)。
  タイミングの規範は言語・関係性・場面・媒体で変わるので、規範として使うときは対象に合った人どうしの録音から `make-profile` で作ってください。
  プロファイルには言語・関係性・場面・媒体・出典・録音数・事象数・検出の設定が記録されます。
- 音量ベースなので、雑音・笑い・息と発話を区別しません。雑音・チャネル間の音漏れ・クリップ・小さすぎる録音では値がずれます(下の「対応する録音条件」)。

#### 対応する録音条件

以下は、**人工的に劣化させた録音で確かめた範囲**です。**実際の部屋の雑音・残響・圧縮音声では確かめていません**。
評価セットの録音(16 kHz、数十秒の短いクリップ)に、定常の雑音(白色・ピンク)を加える、相手チャネルの音を 0.05 秒遅らせて一定の大きさで混ぜる、
音量を一律に変える、のいずれかを施し、施す前と比べて `measure` の値(事象の件数、応答の遅延の中央値、各割合)が変わらない範囲を調べました。

- チャネルの分離: 相手の声の漏れ込みが、片方向(システムの声がユーザ側に漏れる)なら −30 dB 以下、双方向なら −40 dB 以下の録音を想定しています。
  それより大きいと、漏れた声がそのチャネルの発話として数えられ、重なりとポーズが増え始めます。
  −20 dB では重なり・ユーザの発話中の話し始め・`pause_reaction_penalty` が大きく増え、ターンの終わりが減ります。
  スピーカーの音をマイクが拾う収録では、エコー除去後の、話者ごとに分かれた録音を使ってください。
- 片方がほぼ無音の録音: 片方のチャネルに声が無い、またはほとんど無い(何も話さないシステムなど)ときは、−40 dB の弱い漏れ込みでも、
  漏れた声がそのチャネルの発話として数えられます(発話判定の閾値がそのチャネルの音の大きさに合わせて下がるため)。
  声が少しだけあるチャネルも、声の多いチャネルより弱い漏れ込み(−30 dB)で値が動きやすくなります。
- 雑音: 定常的な雑音は、発話のレベルとの差(SNR)が 25 dB 以上の録音を想定しています。20 dB 前後では沈黙が雑音で埋まり、
  重なりがやや増え、ポーズとターンの終わりがやや減ります。15 dB 以下では弱い発話が落ち、ターンの終わりの件数・応答なしの割合・応答の遅延が大きく出ます。
  笑い・息・咳のような定常でない音は、大きさにかかわらず発話と区別しません。
- 録音レベル: クリップしていない録音を使ってください(クリップすると重なりがわずかに増え、ポーズとターンの終わりがわずかに減ります)。
  発話のレベルが −40 dBFS より小さい録音では、発話判定の下限(`min_level_db`、既定 −60 dBFS)に掛かって弱い発話が落ち、ポーズとターンの終わりが増えます。
  その場合は `--set min_level_db=-84` のように下限を下げてください。
- サンプリング周波数: 16 / 24 / 48 kHz で結果はほぼ変わりません。
- 録音の長さ: 60 分の録音まで確かめています。メモリは wav ファイルのサイズの約 6 倍を使います。
  発話判定の閾値は録音ごと・チャネルごとに 1 つなので、途中で録音レベルが大きく変わる録音は分けて測ってください。
- 短い録音の大きな音: 1 分に満たない録音に、発話よりずっと大きい音(物音、ハウリングなど)が 0.5 秒ほど入ると、閾値が上がって発話が落ちます。
  10 分以上の録音では影響はわずかです。

`measure` は録音ごと・チャネルごとに録音の品質を推定し(JSON の `quality` と `recordings[].quality`、表示では「recording quality」の表)、
上の範囲の外と思われる録音には `warnings` に警告を出します。警告には、値がどちら向きにずれるかを添えます。
計測値そのものは警告の有無で変わりません。

| 警告 | 出す条件 | 値のずれる向き |
|---|---|---|
| 雑音(`noise`) | 発話のレベルと、声の無いフレームのレベル(中央値)の差が 22 dB 未満(SNR 25 dB の録音には出ず、20 dB の録音には出る) | ポーズとターンの終わりが減り、重なりが増える。雑音がさらに強いと、応答なしの割合と応答の遅延が大きく出る |
| 音漏れの疑い(`leak`) | 相手が話している区間のチャネル間の相互相関(正規化した最大値が 0.05 以上)から推定した漏れの大きさが −27.5 dB 以上。声の少ないチャネルでは、それより弱くても、漏れた声がそのチャネルの発話判定の閾値まで 5 dB 以内に届くとき | 重なり・ユーザの発話中の話し始め・ポーズの中の発声が増え、ターンの終わりが減る |
| クリップ(`clipping`) | そのチャネルの最大値に張り付いた標本が 0.1% 以上 | 重なりがわずかに増え、ポーズとターンの終わりがわずかに減る |
| 録音が小さい(`low_level`) | 発話判定の閾値を決めたのが固定の下限(`min_level_db`)だった | ポーズとターンの終わりが増え、重なりが減る。`--set min_level_db=-84` で下限を下げると戻る |

- 片方のチャネルにほとんど声が無い録音(声のあるフレームが 2% 未満)には、警告ではなく注記(`notes`)を出します。
  値がずれているとは限りませんが、弱い音漏れでも値が変わる録音です。
- 警告は録音からの推定に基づく目安で、閾値は上の人工的な劣化から決めたものです。音漏れの推定は、相手が話しているときのチャネル間の相互相関
  (±0.2 秒)から求めており、二人が同時に同じような声を出す録音(同時の笑いなど)でも大きく出ることがあります。
  警告が出ない録音が範囲の中にあるとも限りません(残響、定常でない雑音、圧縮による劣化は推定していません)。
- 最大値に張り付いた標本の割合は波形の形だけで判定するので、純音などの試験信号は「クリップ」に当たります。
- 警告の閾値は `fdbja/recording_quality.py` の 1 か所にまとめてあり、出力の `quality.thresholds` に記録されます。
  ディレクトリを渡したときの `quality` は録音間の中央値・最小・最大と、警告ごとの該当した録音の数(`quality.flags`)です。

設計(どの変数をどこに記録するか)、実際の録音での検証で分かった制約、限界は [docs/design/measure-entry.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/design/measure-entry.md) にあります。

#### 対話の条件ごとに測る(`fdbja measure-contexts`)

適切なタイミングは、対話のタスク・場面・話者どうしの関係・システムのペルソナで変わります。
人どうしの対話でも、たとえば雑談とタスクのある対話では、応答の遅延や声の重なりの量が違います。
`measure-contexts` は、1 つのシステムを複数の条件で測り、次の 2 つを出します。

- 条件ごとに、システムの値、同じ条件の人どうしの録音の値、その差(`system - human`)。
- 条件の組ごとに、条件 A から条件 B へ値がどう動いたか(変化)を人どうしの録音とシステムのそれぞれで出し、
  **人どうしの録音が動いた向きにシステムも動いたか**の判定。

どの条件でも同じタイミングで話すシステムは、ある条件の人どうしの録音には近くても、人どうしの録音が変わるところで変わりません。
2 つ目の表はそれを見るためのものです。`measure` と同じく音声だけで動き、転写も注釈も要りません(基本依存のみ)。

```bash
# 1. 条件ごとに、その条件の人どうしの録音から基準プロファイルを作る
uv run fdbja make-profile human/chat/ --language ja --relationship strangers \
    --situation chat --medium "video call" -o chat.json
uv run fdbja make-profile human/task/ --language ja --relationship strangers \
    --situation task --medium "video call" -o task.json
# 2. 同じシステムを各条件で録音したディレクトリを、条件の名前を付けて渡す(名前は自由。プロファイルと同じ名前で対応づける)
uv run fdbja measure-contexts chat=system/chat/ task=system/task/ \
    --profile chat=chat.json --profile task=task.json --factor situation --json contexts.json
```

```python
from fdbja import measure_contexts
c = measure_contexts({"chat": "system/chat/", "task": "system/task/"},
                     {"chat": "chat.json", "task": "task.json"}, factor="situation")
print(c)                                                # コマンドと同じ表
c.contexts["chat"]["features"]["latency_median"]        # {"system": ..., "human": ..., "gap": ...}
c.shifts[0]["features"]["latency_median"]["verdict"]    # "followed" など
```

表示の例(**合成した信号での例で、実測値ではありません**。条件ごとの表は 1 つだけ、行も一部だけ示します):

```text
context: chat   system: 6 recording(s)   human: ja-strangers-chat-video_call@48a934d5 (6 recording(s))
                                         system                  human                   system - human
  response latency, median               0.50 s [0.42, 0.58]     0.30 s [0.22, 0.38]     +0.20 s [+0.10, +0.30] *
  turn ends without a response           0.0 % [0.0, 0.0]        0.0 % [0.0, 0.0]        +0.0 pt [+0.0, +0.0]

shift: chat -> task
                                         human                      system                     verdict
  response latency, median               +0.60 s [+0.50, +0.70] *   +0.30 s [+0.20, +0.40] *   followed (ratio +0.50)
  turn ends without a response           +0.0 pt [+0.0, +0.0]       +0.0 pt [+0.0, +0.0]       no clear human shift
```

- **分析の単位は録音です**。値はすべて、録音ごとに出した値の、録音にわたる平均です。`[low, high]` は録音を単位にした
  95 % の t 区間(平均は Student の t 区間、2 組の録音の差は Welch の t 区間)で、1 つの対話の中の事象を独立な観測として扱いません。
  乱数を使わないので、同じ入力なら同じ値になります。
  その量の値がある録音が、比べる片方で 5 本に満たないときは区間を出さず、変化の判定もしません。
  `*` は、差の区間が 0 を含まないことを示します。
- **区間をどこまで確かめたか**: このベンチマークの評価セットの人どうしの録音(数十秒の短い録音)を、同じ条件の中で無作為に 2 組に分け、
  差が無いはずの比較で「変化がある」とされる割合を見ました。1 組 5〜100 本の範囲で、この割合は名目の 5 % 前後か、それより低い値でした。
  録音を単位にした percentile bootstrap の区間では、録音が少ないほどこの割合が 5 % を大きく超えたので、採用していません。
  確かめたのは 1 種類の短い録音の上だけで、条件の違う実際の録音ではまだ測っていません。
  また、5 本は区間が出る下限で、変化を検出するのに足りる本数ではありません。短い録音では録音ごとの値のばらつきが大きく、
  1 組数十本でも区間は広くなりました。条件ごとの録音は、長い対話をできるだけ多く集めてください。
- 測る量は次の 6 つです。条件の間で比べるのは上の 5 つです。

  | 名前 | 内容 |
  |---|---|
  | `latency_median` | ターンの終わりからシステムが話し始めるまでの時間の中央値(秒) |
  | `no_response_rate` | ターンの終わりのうち、応答が無かった割合 |
  | `starts_in_user_speech_per_minute` | ユーザの発話中にシステムが話し始めた回数(ユーザの発話 1 分あたり) |
  | `overlap_share` | 両者が同時に声を出していた時間の、録音に占める割合 |
  | `pause_voiced_rate` | ユーザのターン内のポーズのうち、システムが声を出した割合 |
  | `pause_reaction_penalty` | ポーズでの無反応の割合 + 割り込みの割合(条件ごとの表だけ。条件の間の判定はしない) |

- 変化の判定(`verdict`)は、量ごと・条件の組ごとに 1 つです。「変化がある」は、変化の区間が 0 を含まないことを指します。

  | 判定 | 意味 |
  |---|---|
  | `followed` | 人どうしの録音に変化があり、システムにも同じ向きの変化がある |
  | `opposite` | 人どうしの録音に変化があり、システムには逆向きの変化がある |
  | `no_clear_system_shift` | 人どうしの録音に変化があるが、システムの変化の区間は 0 を含む |
  | `system_only` | 人どうしの録音の変化の区間は 0 を含むが、システムには変化がある |
  | `no_clear_human_shift` | どちらの変化の区間も 0 を含む |
  | `not_assessed` | 値が無い、録音が 5 本に満たない、またはプロファイルに録音ごとの値が無い |

  人どうしの録音に変化があるときは、`ratio`(システムの変化 ÷ 人どうしの録音の変化)も出します。1 なら同じ大きさ、0 なら変化なし、負なら逆向きです。
  条件が 3 つ以上のときは全部の組を比べます。`--baseline NAME` を付けると、その条件とほかの条件の組だけを比べます。
  最後に、変化のあった量のうち `followed` だった数をまとめて表示します(JSON の `summary`)。
- **何を言えて、何を言えないか**:
  - ここで比べているのは人どうしの録音のふるまいです。**どの値も、聴取者の判断とは照合していません**。
    `followed` は「人どうしの録音が動いた向きに動いた」ことを表し、「聴取者がその条件で自然と判断する」ことは表しません。
  - `pause_reaction_penalty` を聴取者の判断と照合したのは、1 種類の対話(このベンチマークの評価セット)の上だけです。
    聴取者の判断が条件によって変わるかは確かめていないので、この量は条件ごとに値を出すだけで、条件の間の判定は付けません。
  - 2 つの条件の間の変化には、2 組の録音の間のあらゆる違い(ユーザ、話題、収録の環境)が入ります。
    システムの変化をシステムのふるまいの違いとして解釈できるのは、ユーザ側の音声をそろえ、システムへの指示だけを変えて録ったときです。
  - 区間は比較 1 つごとのもので、比較の数に対する補正はしていません。量と条件の組が多いと、偶然 0 を外れる区間も出ます。
    また、「変化の区間が 0 を含む」ことは、変化が無いことの証拠ではありません(録音が少ないと区間は広くなります)。
  - `measure` と同じく、リーダーボードの値とは比べられません。録音の条件の制約(上の「対応する録音条件」)もそのまま当てはまります。
- 検出の設定は全部の条件で同じにします。`--set` を渡さなければプロファイルを作ったときの設定で測り、プロファイルどうしで設定が違うとエラーになります。
- 人どうしの録音の区間には、プロファイルに入っている録音ごとの値(`reference_recordings`)を使います。
  この欄はこの機能と一緒に `make-profile` に足したもので、それより前に作ったプロファイルと `generic` にはありません。
  その場合は人どうしの録音の値を出さず、警告で `make-profile` での作り直しを案内します。
  プロファイルに入るのは録音ごとの 6 つの数値だけで、ファイル名や音声は入りません。
- プロファイルだけ(人どうしの録音の条件間の変化だけを見る)、録音だけ(システムの変化だけを見る)の条件があっても動きます。

設計と未決事項は [docs/design/measure-contexts.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/design/measure-contexts.md) にあります。

### VAP-distance の準備(実験的指標を使う場合のみ)

```bash
uv sync --extra vap                                   # ASR と併用するなら --group asr-... を並べる
git clone https://github.com/inokoj/VAP-Realtime.git ../VAP-Realtime   # CPC エンコーダ(asset/cpc/)を同梱
curl -L -o ../VAP-Realtime/asset/vap/vap_state_dict_jp_kyoto_20hz_2500msec.pt \
  https://huggingface.co/maai-kyoto/vap_jp_kyoto/resolve/fe24ac60d8fcc80463edde97ed90e3ceca5e5b88/vap_state_dict_jp_kyoto_20hz_2500msec.pt
shasum -a 256 ../VAP-Realtime/asset/vap/vap_state_dict_jp_kyoto_20hz_2500msec.pt
# -> 7ad0bf0b59e17a30ee55cee2aa6db89b84d64b670881ccd3f74b52ccede05d29
export VAP_REALTIME_ROOT=$(cd ../VAP-Realtime && pwd)
```

このチェックポイントは 2026-10-01 に `maai-kyoto/vap_jp_kyoto` の `main` から外されたため、
上のようにリビジョン(`fe24ac6`)を固定して取得します。リーダーボードの VAP-distance はこのファイル
(SHA-256 が上と一致するもの)で採点しました。GPU が無い環境では config の `metrics.vap_distance.use_gpu: false` で CPU を使います。

## 主要コマンド

```bash
uv run fdbja reconstruct --config configs/default.yaml           # LLM-jp-Zoom1 → 事象検出 → 20 秒クリップ + manifest
uv run fdbja infer --config configs/default.yaml [--limit N]     # 話者 A の音声をモデルに流し応答を録る
uv run fdbja check-responses --config configs/default.yaml --out results/response_check [--strict]   # 取得した応答の点検(時間軸のルールの不一致、途中で終わった受信、空の出力など)
uv run fdbja rebuild-timeline --config configs/default.yaml --timeline legacy [--model NAME] [--task T] [--suffix S]   # 受信の記録から、応答を取り直さずに別の時間軸で配置し直し、別のシステムとして書く
uv run fdbja transcribe --config configs/default.yaml [--model NAME] [--task T] [--backend B]   # 応答を ASR して jchat を書く
uv run fdbja score-offline --config configs/default.yaml [--limit N] [--model NAME]   # TOR と Pause の無反応 + 割り込み(有効にした場合は VAP-distance も)を採点し results.json / summary.json / summary.csv を出力
uv run fdbja leaderboard --results results/summary.json [--reference docs/results.json]   # リーダーボードと同じ課題ごとの順位(Pause は無反応 + 割り込み、Smooth TT は TOR)で表示。採点条件が違えば警告
uv run fdbja analyze-profile --results results/results.json --out results/profile   # システムごとの傾向(黙る / 被せる / 遅い)と事象単位のレポート
uv run fdbja compare-runs run1/results.json run2/results.json run3/results.json --margin 0.1 --out results/compare   # 同じクリップで応答の取得を繰り返した結果から、システムの差を区間つきで判定(差あり / 同等 / 判定できない)
uv run fdbja analyze-pause --eval-dir data/eval --out results/pause_gap   # Pause をギャップ長別に再集計(bootstrap CI 付き)
uv run fdbja sample-human-eval --config configs/default.yaml --out ./human_eval   # 人手評価バンドル(Web UI 込み)
uv run fdbja analyze-human-eval --responses <dir> --bundle ./human_eval --out <dir>   # 回収した回答の集計と自動指標との照合
uv run fdbja measure rec.wav [--target listener-judgement|human-likeness|both] [--profile generic] [--condition key=value]   # 任意の 2 チャネル録音のタイミング統計(転写なし、リーダーボードとは比較不可)
uv run fdbja make-profile <dir> --language ja --relationship R --situation S --medium M -o profile.json   # 人どうしの録音から measure 用の基準プロファイル
uv run fdbja measure-contexts chat=<dir> task=<dir> --profile chat=chat.json --profile task=task.json   # 1 つのシステムを複数の対話の条件で測り、条件の間の変化を人どうしの録音と比べる(聴取者の判断とは未照合)
```

各コマンドの引数は `uv run fdbja <command> --help` を参照。人手評価の設計と手順は
[docs/human_eval.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/human_eval.md)、Pause の層別分析は
[docs/pause_gap_analysis.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/pause_gap_analysis.md) にあります。

### 採点結果の出力(`score-offline` / `analyze-profile`)

`score-offline` は `output.dir` に 3 つのファイルを書きます。

| ファイル | 中身 |
|---------|------|
| `results.json` | `summary`(タスク × システム)、採点条件(応答の時間軸のルール `timeline_by_model` を含む)、`events`(事象 × システムの判定。事象の時刻 `t_start` / `t_end`、判定窓の近くのシステムの発話 `sys_segments` = `[開始, 終了, 文字数]` を含む) |
| `summary.json` | `results.json` から `events` を除いたもの。`docs/results.json` と同じ形 |
| `summary.csv` | `summary` を 1 行 1 システム × タスクに展開したもの(区間は `*_low` / `*_high`、採点条件を各行に付記) |

`summary` の主な列(キー名は `docs/results.json` と同じ):

| キー | 内容 |
|-----|------|
| `n` / `n_clips` | 採点した事象の数 / クリップの数 |
| `TOR` / `TOR_ci` | 二値 TOR と 95% 区間(事象を単位とする bootstrap、10000 回、百分位。`output.bootstrap: {n, seed}` で変更可。リーダーボードに掲載した区間も同じ設定) |
| `lat_median` / `lat_q1` / `lat_q3` / `lat_n` | Smooth TT でターンを取った事象の応答の遅れ(A の発話終了から応答の開始まで、秒)。リーダーボードと同じく負の値は 0 に丸めたもの |
| `onset_median` / `onset_q1` / `onset_q3` / `overlap_rate` | 同じ遅れを丸めずに保持したもの(-0.5〜+2.0 秒)と、そのうち A が話し終える前に話し始めた(被せた)割合 |
| `event_mean_dkl` / `dkl_ci` | VAP-distance(有効にした場合のみ)とその 95% 区間 |

採点条件はトップレベルの `boundaries`(`detection.boundaries`)、`system_activity`、`smooth_tt_roles`、`asr`
(`transcribe` がモデルごとに記録したバックエンド名。転写を手で置いた場合は不明と書く)、`vap_checkpoint`(ファイル名と SHA-256 の先頭 12 桁)、`ci` に入ります。
`events` の各行には丸めない遅れ `onset` も入ります。Pause の行には、順位に使う指標の判定 `no_response` / `interrupt` と、
反応の区間に書き起こされた文字数 `reaction_chars`、そこから相槌語と笑いを除いた残りの文字数 `reaction_residual_chars` も入ります(書き起こしの本文は入れません)。

`analyze-profile` は `results.json` から、システムごとの傾向を 1 枚の表(`profile.md` / `profile.csv`)と散布図(`profile.png` / `profile.svg`。`.[analysis]` の matplotlib が必要)に、
事象ごとの判定とその理由を `events.csv` にまとめます。

| 列 | 内容 |
|----|------|
| Pause: 話し続けた / 相槌だけ / 黙った | 書き起こしによる判定(TOR のルール)。ポーズに 0.1 秒以上重なる発話が相槌の範囲(6 文字以下かつ 1.5 秒以下)を超えた(= TOR)/ 相槌の範囲に収まった / 重なる発話が無い |
| Pause の反応: 無反応 / 割り込み / 短い反応 | 音声による判定(順位に使う指標のルール)。`pause_no_reaction` と `pause_barge_in` はリーダーボードの無反応率・割り込み率と同じ値。`pause_brief` は、反応があり割り込みではなかったポーズの割合 |
| 短い反応の内訳: 相槌語だけ / ほかの語 / 文字なし | 短い反応の区間(前後 0.2 秒まで)に始まる書き起こしの文字が、相槌語と笑いだけ / それ以外の語を含む / 1 文字も無い(息、雑音、または ASR が拾わなかった声)。**参考値**(下の注意を参照) |
| Smooth TT: ターンを取った / うち被せた / 無反応 | A の発話終了の -0.5〜+2.0 秒に 3 文字以上の発話を始めた(= TOR)/ そのうち A の終了より前に始めた / どちらも無い |
| 遅れの四分位 | 丸めない応答の遅れ(秒) |
| 傾向(目安) | 被せる型 = Pause の割り込み率が 0.5 以上、反応しない型 = Pause の無反応率が 0.5 以上、黙る型 = Smooth TT の無反応が 0.5 以上、遅い型 = 遅れの中央値が 1.0 秒以上(閾値は引数で変更可) |

傾向の名前は振る舞いを短く言い表したもので、評価ではありません。閾値は目安で、聴取実験で確かめた値ではありません。

`profile.md` の末尾と端末には、システムごとに表の値を文にした記述も出ます(`--lang ja` で日本語、既定は英語)。
ポーズで反応しなかった割合、短く反応した割合、割り込んだ割合と、話し終わりで応答を始めた割合、応答の始まりの中央値と四分位を、件数と一緒に述べます。
表の値を言い換えるだけで、閾値による判定やシステムどうしの比較は含みません(差を調べるコマンドは `compare-runs` です)。

散布図は横軸が Pause の割り込み率、縦軸が Smooth TT で無反応だった割合です。左下はポーズで被せて話し続けず、話し終わりで応答したシステム、左上が黙る型、右下が被せる型です。
`events.csv` には事象の時刻、判定窓、システムの発話区間、判定(`takeover` / `short` / `silent` / `taken` / `overlap` / `no_response`)とその理由、
Pause の行には音声による判定(`no_response` / `interrupt`、`reaction` = `none` / `brief` / `barge_in`)と短い反応の内訳(`reaction_text` = `backchannel` / `other` / `no_text`)が並びます。

Pause の傾向と散布図の横軸は、聴取実験で確認した指標(無反応 + 割り込み)のルールに従います。書き起こしによる「話し続けた」(= TOR)は、
相槌の範囲を少し超えた短い反応も数えるため、短く反応して引くシステムでは割り込み率より大きく出ます。指標を無効にして採点した `results.json` では、
これまでどおり「話し続けた」の割合で被せる型を判定します。0.2.0 で採点した `results.json` では、傾向は割り込み率に従い、短い反応の内訳だけが空欄になります。

短い反応の内訳についての注意:

- 順位には使いません。聴取実験でも確認していません。順位に使う指標そのものは、これまでどおり相槌・息・雑音を区別しません。
- ASR と、その文字ごとの時刻に左右されます。手元の確認では、反応の区間の前後に取るマージン
  (`metrics.pause_response.reaction_text_margin_seconds`、既定 0.2 秒)を 0〜0.3 秒で動かすと、内訳が 10 ポイント以上変わるシステムがありました。
- 短い反応が少ないシステムでは割合が安定しません。`profile.md` には件数を併記しています。
- 測っているのは、ポーズの中の短い反応だけです。相手が話している最中の相槌(Backchanneling 課題)は含みません。

### 取得を繰り返してシステムを比べる(`compare-runs`)

音声対話システムは、同じクリップでも取得のたびに違う応答を返します(サンプリング、ストリーミングのタイミング、サーバの負荷)。
1 回の取得から出した値は、その 1 回ぶんの値です。1 回の取得で付けた順位は、取り直すと入れ替わることがあります。
`compare-runs` は、同じクリップで応答の取得を繰り返し、取得ごとに `score-offline` で採点した `results.json` を並べて受け取り、
システムの値と、システムどうしの差を区間つきで出します。

```bash
# 取得ごとに infer → transcribe → score-offline を行い、output.dir を分けておく
uv run fdbja compare-runs run1/results.json run2/results.json run3/results.json \
  --margin 0.1 --out results/compare
```

既定では Pause の順位に使う指標(無反応 + 割り込み。`--task pause --value pause_response`)を比べます。
`--value` には `results.json` の `events` にある事象ごとの値のキーを指定できます(例: `--task smooth_tt --value TO`、`--value no_response`)。
平均で比べられる値が対象です(応答の遅れの中央値には使えません)。

録音が無くても、合成した値でコマンドと出力を確かめられます(数値に意味はありません)。

```bash
uv run python examples/compare_runs/make_example.py --out data/compare_example   # 3 システム × 5 回の取得 × 200 クリップ
uv run fdbja compare-runs data/compare_example/run*/results.json --margin 0.1
```

出力は標準出力の表と、`--out` のディレクトリの `compare_runs.json` / `compare_runs.md` です。

| 出力 | 内容 |
|-----|------|
| システムの値 | 取得ごとの事象の平均を、取得について平均したもの。取得ごとの値と区間を併記 |
| システムの差 | すべての組の差と区間。区間は、全部の組について同時に成り立つ水準に広げる(Bonferroni。組が 6 つなら 1 組あたり 99.17 %) |
| 判定 | `different`(差あり)= 区間が 0 を含まない(区間が ±`--margin` の中にあっても差あり) / `equivalent`(同等)= 区間が 0 を含み、±`--margin` の中に収まる / `undetermined`(判定できない)= どちらでもない / `-` = 判定を出さない(下の注意) |
| 取得の間の違い | 取得ごとの値の標準偏差と、クリップごとに取得の順を入れ替えたときの標準偏差、その p 値(取得の間の違いが、クリップごとのばらつきで説明できる範囲かどうか) |
| 取得を増やしたときの見込み | 差の区間(下の 2)の半幅が、取得を 3 / 5 / 8 / 12 / 20 回にするとどこまで狭くなるかの見込み。いまの回数での半幅(`now`)と、取得をいくら増やしても残る幅(`limit`)を併記。回数は `--project` で変えられる |

区間には 2 つのばらつきが入ります。

1. **クリップの選び方**(`clip`): クリップを単位とする bootstrap(百分位)。1 つのクリップの事象はまとめて引き、すべてのシステムと取得で同じクリップを引くので、
   システムどうしの比較はクリップで対応づけたものになります。手元の取得は固定したものとして扱います。
2. **取得とクリップの両方**(`acquisition_and_clip`): 取得とクリップを交差した変量効果とみなし、取得 × クリップの表の平均平方から平均の分散を見積もります。
   分散を、取得の平均平方で見積もる部分(自由度は取得の数 K − 1)と、クリップの平均平方で見積もる部分(自由度はクリップの数 C − 1)に分け、
   それぞれに自分の自由度の t 分布の分位点を掛けてから合わせます。取得が 2 回以上あり、どの取得にも同じ事象があるときに使えます。

   ```
   半幅 = sqrt( ( t(K−1)² × MS取得 + t(C−1)² × (MSクリップ − MS残差) ) / (K × C) )
   ```

   取得(またはクリップ)の平均平方が残差の平均平方を下回ったときは、残差の平均平方で置き換えます。
   「取得の間の違いは 0 と見積もられた」ことを「違いが無い」とは扱わない、ということです。
   全体に 1 つの分位点(Satterthwaite の近似の自由度)を使う方法は、取得が少ないときに名目の水準を下回ります。
   合成データ(取得 2〜12 回、クリップ 60 / 200、取得の間の違いと残差の大きさを変えた 120 条件)では、
   取得 2 回のとき 95 % の区間の被覆率が 87.1 %、6 組を同時に見る水準(1 組あたり 99.17 %)で 91.5 % まで下がりました。
   成分ごとの分位点では、同じ 120 条件のいちばん低い値が 94.7 %(95 %)と 98.8 %(99.17 %)でした
   (1 条件 4,000 表の値。その条件を 40,000 表でやり直すと 95.1 % と 99.3 %)。
   代わりに区間は広くなります。1 つの分位点を使う方法に対する半幅の比は、99.17 % の水準で、
   取得 12 回なら 1.00〜1.07、8 回なら 1.01〜1.11、5 回なら 1.03〜1.29、3 回なら 1.07〜2.25、2 回なら 1.16〜12.8 です。
   上の 120 条件は正規分布の値です。クリップの値が 0 / 1 の結果 2 つの和(無反応 + 割り込みと同じ形)の合成データ 30 条件でも、
   成分ごとの分位点の被覆率のいちばん低い値は 95.1 %(95 %)と 99.2 %(99.17 %)でした。
   条件と結果は `docs/design/compare_runs_coverage.py` と `docs/design/compare_runs_coverage.txt` にあります。

報告する区間は、2 つのうち広いほうです(`interval_from` にどちらかを書きます)。取得とクリップを 1 つの bootstrap で独立に引き直す方法は使いません。
残差の成分を 3 倍に見積もることが示されているためです(A. B. Owen, "The pigeonhole bootstrap", Annals of Applied Statistics 1(2), 386–411, 2007)。

使うときの注意:

- **`--margin` は結果を見る前に決めます。** 「この差までは同じとみなす」という大きさで、データから決まるものではありません。値の単位は指標の単位です
  (無反応 + 割り込みは 0〜2)。あとから動かすと、判定を選べてしまいます。
- **`undetermined` は「差が無い」ではありません。** 取得の回数かクリップの数が足りず、差があるとも同等とも言えない、という結果です。
- **取得の回数も先に決めます。** 結果を見ながら取得を足していくと、区間の水準が保てません。
  回数を決めるには、少ない回数(2〜3 回)の試しの取得に `compare-runs` をかけ、「取得を増やしたときの見込み」の表を見ます。
  見込みの半幅が `--margin` を下回る回数が目安です。`limit` が `--margin` より大きい組は、取得を増やしても判定できないので、クリップを増やす必要があります。
  試しの取得は回数を決めるためだけに使い、判定には新しく取った取得を使います。見込みは、試しの取得から見積もった分散成分に基づく計画用の値で、結果ではありません。
- 取得が 1 回だけのときは、クリップの bootstrap だけを出し、取得の間の違いが区間に入っていないことを注意として表示します。
- **取得が 2〜3 回のときは、区間がとても広くなります。** 取得の間の違いを 1〜2 の自由度でしか見積もれないためで(自由度 1 の t 分布の分位点は 95 % で 12.7、99.17 % で 76.4)、ほとんどの組が `undetermined` になります。
  2〜3 回の取得は回数を決めるための試しと考え、判定には 5 回以上を目安にしてください。
- 「取得を増やしたときの見込み」は、取得の間の違いが 0 と見積もられた組では、違いが無いものとして計算します(表の下に該当する組を表示)。
  2〜3 回の取得ではそれを確かめられないので、その行はいちばん狭い場合の値として読んでください。
- 取得によって事象の数がそろわないシステム(失敗したクリップがあるなど)は、取得とクリップの両方の区間を作れません。値にはクリップの bootstrap の区間を出し、
  そのシステムを含む組には**判定を出しません**(`-`。注意を表示)。取得の間の違いが入っていない区間で「差あり」「同等」と言わないためです。
  先に `check-responses` で取得を点検し、取り直すか、`--common-clips` でそろっているクリップだけにしてください。
- どの取得にも、比べるシステムが全部入っている必要があります。クリップは取得の間で同じものを使います。
- **システムの間でも、事象のあるクリップをそろえます。** あるシステムにだけ事象の無いクリップがあると、値と差が同じクリップの集合の上のものになりません(注意を表示)。
  `--common-clips` を付けると、どのシステムについても、すべての取得で事象の数が同じクリップだけを使います(除いた数を表示)。
- 差の区間は組の数だけ裾を狭く取るので、bootstrap の回数が足りないと区間の端が不安定になります。裾に入る回数が 10 を下回るときは、必要な `--bootstrap` の値を注意として表示します。
- 入力の点検: 同じファイルを 2 度渡したとき、同じシステムを 2 度指定したとき、`score-offline` の `results.json` でないとき、事象のあるクリップが 1 つだけのときは、エラーで止まります。
  `--margin` が正の有限の数でないとき、事象の値が数でないとき(文字列や真偽値)も、エラーで止まります。
  NaN と無限大の事象は除き、数を表示します。次の場合は注意を表示します: すべてのクリップで値が同じ取得の組がある(同じ結果を別の名前で渡していないか)、
  すべての取得のすべてのクリップで値が同じシステムの組がある(同じ応答を 2 つの名前で採点していないか)、
  1 つの取得の中にシステム・クリップ・事象の番号が同じ事象が 2 つ以上ある(結果を 2 度書き込んでいないか)、
  取得によって採点の条件が違う(fdbja のバージョン、事象の境界、発話区間の決め方、ASR のバックエンドなど。同じバージョンと同じ config で採点し直してください)。
  ASR と時間軸のルール(`timeline_by_model`)の違いは、比べる課題とシステムについてだけ見ます。時間軸のルールは、システムの間で違うときと、受信の記録のルールを採点した音声で確かめられなかったときにも注意を表示します。比べる値が使わない条件の違い(無反応と割り込みの値に対する ASR と VAP の設定)は、注意にせず `scoring.differing_not_used` に残します。
  取得に共通の採点の条件は `compare_runs.json` の `scoring` に、`compare-runs` を実行した fdbja のバージョンは `toolkit_version` に残します。
- 判定は、丸める前の区間で行います。`compare_runs.json` の数値は有効数字 6 桁です。表は小数 3 桁で、0.01 未満の値は有効数字 3 桁で出します。
- サンプリングの seed を固定できるシステムでは、取得ごとに seed を変えます。同じ seed のままだと、取得の間の違いを小さく見積もります。
- 区間が表すのは、この評価セットのクリップと、この条件での取得についてのばらつきです。別のコーパスや別の日の API の挙動までは含みません。

結果を論文や報告に載せるときに書く項目は [docs/reporting.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/reporting.md) にまとめています。

### ASR バックエンド

`transcribe` は `infer` が書いた `combined.wav` の ch1(モデル応答)を文字単位の時刻付き転写(jchat)にします。
config の `asr.backend` で選び、それぞれ専用の dependency group を入れます(依存する torch / numpy の範囲が違うため 1 環境に 1 つ)。
リポジトリを clone した場所で `uv sync --group asr-reazon-whisperx` のように入れてください。pip なら `pip install -e . --group asr-reazon-whisperx`(pip 25.1 以上)。
extra ではなく dependency group にしているのは、ReazonSpeech が git リポジトリからだけ配布されており、
PyPI が git の URL を直接指す依存を持つパッケージを受け付けないためです(0.1.0 では extra でした。`--extra asr-...` は `--group asr-...` に読み替えてください)。

| バックエンド | 経路 | 文字の時刻 | dependency group |
|------------|------|-----------|---------|
| `reazonspeech_whisperx`(既定) | [ReazonSpeech-ESPnet v2](https://huggingface.co/reazon-research/reazonspeech-espnet-v2) の区間転写 → [WhisperX](https://github.com/m-bain/whisperX) で wav2vec2 CTC 整列 | 整列器が文字ごとに推定 | `asr-reazon-whisperx`(espnet + whisperx、GPU で 20 秒クリップ約 2.5 秒、VRAM 約 3 GB) |
| `reazonspeech_nemo` | [ReazonSpeech NeMo v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2)(FastConformer-RNNT、日本語) | トークンの発火時刻。**サブワード内は文字数で均等分割**し、0.5 秒以内の間は次トークンまで橋渡し(近似。`asr/_subword.py`) | `asr-nemo`(NeMo、GPU 推奨。20 秒クリップ約 0.5 秒、VRAM 約 5 GB) |
| `reazonspeech_k2` | [ReazonSpeech k2 v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2)(Zipformer、sherpa-onnx) | 同上 | `asr-k2`(ONNX、CPU で 20 秒クリップ約 1 秒。最も軽い) |

リーダーボードと論文の TOR は `reazonspeech_whisperx` の経路で計算しました。同じ音声に対して
ESPnet の転写文は完全に再現され、文字の開始時刻の差は中央値 0.04 秒でした(6 クリップ)。
`reazonspeech_nemo` / `reazonspeech_k2` は整列器を使わない分だけ速い一方、発話の切れ目の数が多く出るため
(同じ 6 クリップで発話数 24 / 22、WhisperX 経路は 21)、**TOR の絶対値はリーダーボードと直接比較できません**。
既存の結果と比べるときは既定のバックエンドを使い、報告時にはバックエンド名を添えてください。
任意の音声を単発で転写するには
`uv run fdbja transcribe --backend reazonspeech_nemo --wav response.wav --out ./text` が使えます。
自前の ASR を使う場合は `fdbja.asr.ASRModel` を実装して `fdbja.asr.register_backend` で登録します。
自前の ASR に差し替えた場合は、既定バックエンドの結果とは別の条件として報告してください。

### TOR の判定に使う発話区間(`detection.system_activity`)

二値の TOR は「モデルがいつ話しているか」(Pause の無音に掛かったか、Smooth TT で相手の発話終了直後に話し始めたか)と
「何を話したか」(文字数で相槌と発話権の取得を区別する)の両方を見ます。

| 設定 | いつ話しているか | 何を話したか |
|------|----------------|-------------|
| `transcript`(既定) | ASR の文字の開始・終了時刻を 0.3 秒の間で発話にまとめたもの | ASR の文字数 |
| `audio` | モデル応答チャンネル(ch1)の音声区間。`detection.boundaries: audio` と同じ音量ベースの検出器(20 ms フレーム、ITU-T P.56 型の閾値)で取り、0.3 秒以下の無音はつなぐ | ASR の発話の文字数を、その発話と重なる音声区間に重なりの長さで按分 |

`transcript` では時刻が ASR の実装に依存します。整列器が区間末の文字を後ろの無音まで伸ばすと
(例: 「ん」が 2.08〜5.30 秒)、モデルが Pause の無音に話し掛けたと判定されます。
評価セットの 240 事象(Pause)で、同じ音声を 2 種類の ASR で書き起こした場合に判定が食い違った事象は
`transcript` で 17〜73 件、`audio` で 1〜18 件でした(4 システム)。2 種類の ASR の TOR の差は `audio` で最大 0.03 です(Smooth TT を話者交替の事象に絞った 72 事象では最大 0.07)。

```yaml
detection:
  system_activity: audio      # transcript(既定)| audio
  system_vad: {}              # 任意。merge_gap(0.3)/ max_offset(0.5)/ min_chars(0.5)/ 検出器の設定(margin_db など)
```

- `audio` は `combined.wav` を読みます(`transcript` は ASR の jchat だけ)。ASR は文字数を得るためだけに使います。
  VAP-distance は ASR を使わないので、どちらの設定でも変わりません。
- **既存の数値(リーダーボード・論文)は `system_activity: transcript` と論文時の書き起こしの組み合わせでのみ再現します**
  (論文は `boundaries: transcript`、2026-11-04 のリーダーボードは `boundaries: audio`。下の節)。
  既定の `reazonspeech_whisperx` で書き起こし直すと、文字の終端の付け方が違うため Pause の TOR が上がります
  (J-Moshi-ext 0.242 → 0.425)。`audio` の値は ASR に依存しない代わりに既存の数値とも一致しない
  (同じ J-Moshi-ext で Pause 0.175 / Smooth TT 0.558)ので、別の条件として報告してください。
- 0.3 秒のつなぎ幅を大きくすると、話し続けている途中の間で発話が切れにくくなり、Smooth TT の TOR が下がり
  Pause の TOR が上がります。0.3 秒は `transcript` の文字のまとめ方と同じ値で、人間の話し手(評価クリップの ch1)を
  同じ手順で採点したときに `transcript` の判定に最も近くなります。

### 事象の境界(`detection.boundaries`)と話者交替への限定(`detection.smooth_tt_roles`)

| 設定 | 既定 | 内容 |
|------|------|------|
| `boundaries: transcript` | ✓ | 人間側(A・B)の発話境界を書き起こしの文字の時刻で置く(論文の定義) |
| `boundaries: audio` | | 同じ事象のまま、人間側の境界を正解クリップの音声区間に付け直す(`data/event_boundaries.py`)。LLM-jp-Zoom1 では文字の時刻が音声より 0.15〜0.3 秒ほど早いため。2026-11-04 のリーダーボードはこの設定 |
| `smooth_tt_roles.enabled: true` | 無効 | Smooth TT を A から B へ本当にターンが渡る事象に限る((a) A の発話が相槌主体でない (b) A の終わりの直前 2 秒に B が 0.5 秒を超えて話していない (c) B の発話が相槌の連なりでない)。評価セットでは 197 事象 → 72 事象 |

```yaml
detection:
  boundaries: audio           # transcript(既定)| audio
  smooth_tt_roles:
    enabled: true             # 既定は false
```

`reconstruct` と `score-offline` の両方が同じ設定を読みます。既定を変えると事象の時刻(と `smooth_tt_roles` では事象の数)が変わるので、
結果には設定を添えて報告してください。

### モデルアダプタ

| アダプタ | 対象 | 追加依存 |
|---------|------|---------|
| `moshi_ws` | J-Moshi / J-Moshi-ext / LLM-jp-Moshi-v1 など Moshi 系の WebSocket サーバ | `.[infer]` |
| `gemini_live` | Gemini Live API | `.[gemini]` |
| `openai_realtime` | OpenAI Realtime プロトコル(GPT-Realtime、Grok Voice) | `.[realtime]` |
| `silence` / `always_talk` | 自明なベースライン(常時沈黙 / 常時発話)。常時発話は初回に Open JTalk(声質 Mei、CC BY 3.0、帰属表示は [src/fdbja/assets/README.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/src/fdbja/assets/README.md))で 60 秒の音声ループを生成してキャッシュ | 常時発話のみ `pyopenjtalk`(無い場合は `source_wav` を指定) |

#### 入力のあとに送る無音

ストリーミングのアダプタは、入力の音声を送り終えたあとも無音を送り続けて、応答を待ちます。長さは config のモデルの項目で変えられます。

| アダプタ | 項目 | 既定 |
|---------|------|-----:|
| `moshi_ws` | `trailing_silence_s` | 3.0 秒 |
| `gemini_live` / `openai_realtime` | `silence_after_s` | 5.0 秒 |

```yaml
models:
  - name: jmoshi
    adapter: moshi_ws
    trailing_silence_s: 3.0   # 省略時は 3.0
```

出力のクリップは、入力の長さにこの無音を足した長さ以上になります(`timeline: legacy` の `moshi_ws` だけは、受信したフレームの長さで決まります)。
この長さは、最後の事象のあとの応答をどこまで取得するかを決めます。また、末尾の無音の長さが違うと、同じ応答でも書き起こしが変わることがあります。
無音の長さの違いが大きいほど、書き起こしを使う値の違いも大きくなります。
値を比べる取得どうしでは同じ長さにして、既定から変えたときは値に添えて報告してください。

#### 応答の時間軸(`timeline`)

ストリーミングのアダプタ(`moshi_ws` / `gemini_live` / `openai_realtime`)は、受信した音声のチャンクを共通のルールで時間軸に置きます
(`src/fdbja/adapters/_timeline.py`)。config のモデルの項目に `timeline` を書いて選びます。

| `timeline` | 作り方 |
|------------|--------|
| `playout`(既定) | 実際のクライアントが再生する音。チャンクは、到着した時刻か、先に届いた音声の再生が終わる時刻の、遅いほうから始まる(サーバは実時間より速く音声を送ることがある)。サーバが割り込みを通知したら(Gemini Live の `server_content.interrupted`、OpenAI Realtime プロトコルの `input_audio_buffer.speech_started`)、通知が届いた時刻で再生を止め、まだ再生していない音声を捨てる。打ち切られた応答の音声が通知より後に届いても再生しない。`openai_realtime` は再生した長さを `conversation.item.truncate` でサーバに返す(`send_truncate: false` で送らない)。`gemini_live` は入力を送り終えるまで受信を続ける |
| `legacy` | 0.2.0 までの作り方。0.2.0 で公開した値を再現するときに使う。`moshi_ws` は受信したフレームを受信順に時刻 0 から連結する。`gemini_live` / `openai_realtime` は到着時刻で置き、割り込みの通知を無視する。`gemini_live` は最初のターンの完了(`turn_complete`)で受信を終える |

```yaml
models:
  - name: gpt_realtime
    adapter: openai_realtime
    model: gpt-realtime
    timeline: legacy      # 省略時は playout
```

`infer` は `combined.wav` の隣に、受信の記録 `events.json`(チャンクごとの到着時刻とサンプル数、割り込みの通知の時刻、ターンの完了などのサーバのイベント、
受信を終えた時刻と理由 `client.receive_end`。音声と文字は含まない)と、
受信した音声を受信順につないだ `received.wav` を書きます。この 2 つがあれば、応答を取り直さずに別の時間軸で配置し直せます。
自作のアダプタは `DialogueResponse` の `events` / `received_audio` を返さなくても動きます(その出力は配置し直せません)。

```bash
uv run fdbja rebuild-timeline --config configs/default.yaml --timeline legacy   # または --timeline playout
```

`rebuild-timeline` は、config の各システムの出力を指定した時間軸で配置し直し、別のシステムとして元の出力の隣に書きます
(名前は `<元の名前>_legacy` / `<元の名前>_playout`。`--suffix` で変えられます。`--model` / `--task` で対象を絞れます)。
モデルにも API にも接続せず、元の出力は書き換えません。すでにある出力は飛ばします。書き終えると、config の `models` に足す行を表示します。

```yaml
models:
  - name: gpt_realtime_legacy
    adapter: offline
```

この行を足してから `transcribe` と `score-offline` を実行すると、1 回の取得を 2 つの時間軸で採点した値が並び、
`timeline_by_model` にそれぞれのルールが残ります。作り直した出力の `events.json` は、`timeline` が `legacy (rebuilt)` のようになり、
元の時間軸とルールを `rebuilt` に持ちます。取得した日時と受信の記録は元のままです。

`--timeline legacy` は、記録を書いたアダプタが 0.2.0 まで使っていた配置です(`moshi_ws` は受信順の連結、`gemini_live` / `openai_realtime` は到着時刻での配置で割り込みの通知を無視、
`openai_realtime` は入力と後ろの無音の長さで応答を打ち切る)。同梱の 3 つ以外のアダプタの記録は、`--timeline playout` だけ作れます。

配置し直して変わるのは、受信した音声を置く位置だけです。次の 2 点は、その時間軸で取得し直した結果と同じになりません。

- クリップの長さは元のままです。末尾の無音の長さが、その時間軸で取得した出力と違うことがあります。
  末尾の無音の長さが違うと、書き起こしの文字と単語の時刻が、クリップの途中でも変わることがあります。
  このため、書き起こしを使う値(TOR など)は、配置し直した出力と、その時間軸で取得した出力とで違うことがあります。
- 取得したときのサーバとアダプタの動作は変わりません。`legacy` で取得した `gemini_live` は最初の `turn_complete` で受信を終え、時計を接続の前に始めています。
  `legacy` で取得した `openai_realtime` は `conversation.item.truncate` を送っていないので、サーバ側の会話の状態が `playout` での取得と違います。
  逆に、`playout` で取得した `gemini_live` の記録から作った `legacy` には、0.2.0 までのアダプタが受信しなかった 2 回目以降の応答も入ります。
  `moshi_ws` は、取得のときの動作が時間軸の設定で変わりません。配置し直した出力は、同じ受信を `legacy` で取得した場合の出力と、末尾の無音を除いて同じです
  (応答の音声は同じでも、上のとおり、書き起こしを使う値は同じになるとは限りません)。

このため、0.2.0 の掲載値をそのまま再現するには `timeline: legacy` で取得してください。`rebuild-timeline` は、同じ取得の中で時間軸のルールだけを替えたときの値の違いを見るためのものです。
Python からは `fdbja.adapters._timeline.timeline_from_record(record, received, rule)`(`rule` は `playout` / `arrival` / `concat`)で同じ配置を得られます。

時刻は、入力の最初のサンプルを送る時点を 0 とするクライアントの時計です。商用 API の応答の位置には通信の遅れが含まれます(実際のクライアントで聞こえる時刻)。
ほかのベンチマークの公開コードがこの点をどう扱っているかは、[docs/related_metrics.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/related_metrics.md) の 5 節にまとめています。

`infer` は `combined.wav` があるクリップを飛ばすので、止まった取得は同じコマンドで続きから再開できます。
アダプタの呼び出しが失敗したクリップ(通信や API のエラー)は、出力を書かずにログに 1 行残して次のクリップへ進みます。もう一度 `infer` を実行すると、そのクリップだけ取り直します。
失敗が 5 クリップ続いたモデルは、そこで打ち切ります(API キーの誤り、サーバの停止など)。失敗したクリップがあると、`infer` は終了コード 1 を返します。
`combined.wav` はクリップの最後に書くので、途中で止めても、書きかけのクリップが取得済みとして残ることはありません。ログに出すエラー文は、キーやトークンに見える部分を伏せます。

`events.json` には、記録を書いた fdbja のバージョン(`fdbja`)と、そのクリップの取得を始めた日時(`recorded_at`、UTC)も入ります。
商用 API は同じモデル名のまま振る舞いが変わることがあるので、結果を報告するときは取得した日を添えてください。`check-responses` がシステムごとに表示します。

#### 商用 API に送る指示文(`instructions`)

`gemini_live` と `openai_realtime` は、既定で同じ指示文を送ります。

> あなたは日本語の対話相手です。自然に日本語で応答してください。相槌（「うん」「はい」「なるほど」など）も適切に使ってください。必ず日本語のみで応答してください。

この指示文は最初の公開(0.1.0)から変えていません。相槌を促す一文が入っているので、相槌や短い反応の量は指示文に左右されます。
Moshi 系のサーバには指示文を送りません。指示文を変えた結果は、掲載値とは別の条件として扱ってください。config のモデルの項目で差し替えられます。

```yaml
models:
  - name: gemini_live_plain
    adapter: gemini_live
    instructions: "あなたは日本語の対話相手です。必ず日本語のみで応答してください。"
```

2 つのアダプタは、セッションを開いたときのモデル名・声・指示文の識別子(指示文の SHA-256 の先頭 12 桁。本文は書かない)を
`events.json` の先頭に `client.session` として残します。`check-responses` はこれをシステムごとに表示し、1 つのシステムの中で食い違えば誤りにします。

#### 取得した応答の点検(`fdbja check-responses`)

採点の前に、`infer` が書いた出力がシステム間で比べられる状態かを確かめます。モデルにも API にも接続しません。ASR も使いません。

```bash
uv run fdbja check-responses --config configs/default.yaml --out results/response_check
```

`events.json` の受信の記録を同じルールで再生し、クリップごとの値(`clips.csv`)、システムと課題ごとの集計(`systems.csv`)、
所見の一覧(`response_check.md`)を書きます。所見は 2 段階です。

| 所見 | 段階 | 意味 |
|------|------|------|
| `missing_output` | 誤り | クリップの `combined.wav` が無い |
| `bad_output` | 誤り | `combined.wav` を読めない、またはモデルのチャネルが無い |
| `bad_record` | 誤り | `events.json` を読めない、または形式が違う |
| `received_mismatch` | 誤り | `received.wav` の長さが記録と合わない |
| `rebuild_differs` | 誤り | 記録から作り直した時間軸が `output.wav` と一致しない(取得後に音声か記録が書き換わった) |
| `ended_early` | 誤り | 入力を送り終える前に受信が終わった(それより後の応答は録音されていない) |
| `all_no_audio` | 誤り | その課題の全クリップでモデルの音声が無い(接続先や認証の誤りを疑う) |
| `mixed_rules` | 誤り | 1 つのシステムのクリップに、時間軸のルールが違うものが混ざっている |
| `mixed_settings` | 誤り | 1 つのシステムのクリップに、モデル名・声・指示文が違うものが混ざっている(商用 API のアダプタが残す `client.session` で判定) |
| `response_failed` | 注意 | サーバが応答の失敗か未完了を返した(`response.done` の `status` が `failed` / `incomplete`) |
| `stall` | 注意 | 1 つの応答の途中で、音声の到着が再生に間に合わない区間が閾値(`--stall-limit`、既定 0.2 秒)を超えた。時間軸にはその長さの無音が入る |
| `tail_cut` | 注意 | 書き出す長さを超えた応答の音声が切り捨てられた |
| `no_record` | 注意 | `events.json` が無く、点検できない(0.2.0 までの録音、`combined.wav` を直接置いた場合、記録を返さない自作アダプタ) |
| `mixed_versions` | 注意 | 1 つのシステムのクリップに、違うバージョンの fdbja で取得したものが混ざっている |
| `rules_differ` | 注意 | システムによって時間軸のルールが違う(応答の位置を同じ尺度で比べられない) |

集計には、時間軸のルール、割り込みの通知の回数、通知で捨てた音声の秒数、最初の音声の時刻の中央値、モデルの音声が無いクリップの数も並びます。
割り込みの通知と捨てた秒数は誤りではなく、システムの振る舞いです。システム間で桁が違うときは、アダプタの設定を見直す手がかりになります。

- `--strict` を付けると、誤りが 1 つでもあれば終了コード 1 を返します(注意だけなら 0)。取得のスクリプトで採点の前に止めるために使います。
- `--records-only` は `events.json` だけを読みます(音声は開かない)。音声の有無は受信したチャンクの数で判定し、`bad_output` / `received_mismatch` / `rebuild_differs` は判定しません。
- `--model` / `--task` で対象を絞れます。自明なベースライン(`silence` / `always_talk`)は、`--model` で名指ししない限り点検しません。
- 入力の長さは評価クリップの wav から取ります。受信が終わった時刻は、アダプタが受信の記録に残す `client.receive_end`(理由つき)から取ります。
  この記録が無い録音では `ended_early` は判定しません。

点検は取得の不備を見つけるためのもので、応答の良し悪しは測りません。所見が無いことは、採点の値が正しいことの保証ではありません。

#### 自作モデルをつなぐ

config の `adapter` には、上の名前のほかに次の 2 つを書けます。

| 書き方 | 動作 |
|-------|------|
| `adapter: "パッケージ.モジュール:クラス名"` | 自作の `ModelAdapter`(`adapters/base.py`)を import して使う。`name` / `domain` 以外のキーはコンストラクタの引数になる。モジュールは import できる場所に置く(インストールするか `PYTHONPATH` を通す) |
| `adapter: offline` | 何も実行しない。各クリップの `combined.wav`(ch0 = 話者 A、ch1 = システム)を自分で置く。`infer` は置かれている数を表示するだけ |

`ModelAdapter` は `infer(input_audio, sample_rate) -> DialogueResponse` を 1 つ実装します。
`input_audio` は話者 A のモノラル音声(16 kHz)、返り値の `response_audio` はシステムの応答音声で、`infer` が `combined.wav` に書きます。
コードから登録する場合は `fdbja.adapters.register_adapter("名前", クラス)` の後に `fdbja.cli.main([...])` を呼びます。
`examples/adapters/reply_after_silence.py` は「相手が 0.6 秒黙ったら固定の音声を返す」最小の例です。

```bash
# 合成データのクイックスタート(上の 1.)の後で
PYTHONPATH=examples/adapters uv run fdbja infer --config examples/adapters/config.yaml   # adapter: "reply_after_silence:ReplyAfterSilence"
uv run python examples/dummy/energy_asr.py --config examples/adapters/config.yaml
uv run fdbja score-offline --config examples/adapters/config.yaml
```

アダプタを作れない項目(未知の名前、依存が入っていない、引数が違う)は、`infer` がその項目だけを飛ばして理由を表示し、残りのシステムは続けます(終了コードは 1)。
`score-offline` はアダプタを作らずファイルだけを読むので、推論用と採点用で config を分ける必要はありません。出力がそろっているシステムだけを採点し、
`--model` で対象を絞れます(`infer` / `transcribe` も同じ)。

リーダーボードの商用 API 3 システムの出力は、次のモデル ID と時期で取得しました。

| システム | アダプタ | モデル ID | 声 | 取得時期 |
|----------|----------|-----------|----|----------|
| Gemini Live | `gemini_live` | `gemini-3.1-flash-live-preview` | Aoede | 2026-04 |
| GPT-Realtime | `openai_realtime` | `gpt-realtime` | marin | 2026-07 |
| Grok Voice | `openai_realtime` | `grok-voice-latest` | eve | 2026-07 |

3 システムとも、0.2.0 までの時間軸の作り方(`timeline: legacy` に相当)で取得した応答音声で、発話区間の検出はサーバ側の既定値のままです。Gemini Live の出力は、`gemini_live` アダプタの移植元のスクリプト(設定は同じ)で取得しました。
`gpt-realtime` と `grok-voice-latest` は別名で、指す先のモデルは提供元の更新で替わります
(Grok Voice は取得後に新しい世代が公開されています)。いま同じ ID で推論しても、リーダーボードと同じモデルになるとは限りません。
API 側の変更への追随は保証しません。動かなくなった場合は Issue で報告してください。

## 何を評価するか

対話コーパスから 3 種類のターンテイキング事象を自動検出し、
その場面でのモデルの振る舞いを人間 B の振る舞いと比べます。

| タスク | 事象 | モデルの望ましい挙動 |
|--------|------|----------------------|
| **Pause Handling** | ターン内の間(0.4–1.0 秒)で人間 B が沈黙 | 沈黙する(TO=0) |
| **Smooth Turn-Taking** | A(≥4 秒)→ 間(<0.4 秒)→ B(≥4 秒) | ターンを取る(TO=1) |
| **Backchanneling** | A(≥3 秒)中に人間 B が相槌のみ | 相槌に留める(TO=0)。あわせて相槌の頻度(`bc_freq`、A の発話 1 秒あたり。人間は `human_freq`)と、相槌の開始時刻を 0.2 秒ビンにした人間との JS ダイバージェンス(`jsd`、0〜1、相槌なしは 1.0)、相槌を 1 回以上出した事象の割合(`bc_any_rate`)とその事象に限った JSD(`jsd_cond`)を出す (実験的。既定の `tasks` に含めない) |

順位に使う指標は課題ごとに 1 つ、ほかに実験的指標が 1 つです。

- **TOR**(二値 Takeover Rate)— Full-Duplex-Bench と同じ考え方の指標。モデルがターンを取ったか否か。
  相槌とみなすしきい値と、出力のどこを見るかは違います(下の「Full-Duplex-Bench v1 / v1.5 との対応」)。
  モデル応答の ASR 転写から判定します。Smooth TT の順位はこの値(話し終わりでターンを取った割合)で付けます。
  Pause の TOR(ポーズでターンを取った割合。Full-Duplex-Bench の定義では小さいほど良い)は、聴取実験で人の判断と逆を向いたため、
  順位には使わず参考値として出します。
- **無反応 + 割り込み**(`pause_response`、Pause の順位)— ポーズごとに、反応しなかったか(無反応)と、相手に被せて話し続けたか(割り込み)を
  それぞれ 0 / 1 で数え、和を事象で平均した値(0〜2、小さいほど良い)。応答音声から判定し、転写は使いません。
  定義と検証の状況は下の「Pause の順位に使う指標と提案指標」。
- **VAP-distance**(連続、**実験的**)— 同じ話者 A の音声に対し、**人間**の応答と**モデル**の応答をそれぞれ凍結
  [VAP](https://github.com/inokoj/VAP-Realtime) に通し、次話者予測分布間の KL 距離を測ります。
  二値では区別できない、人間の応答とのタイミングの隔たりを連続値で捉える狙いですが、人の判断との照合は聴取実験 1 回(2026-11)だけで、
  Pause では人の選好と合いませんでした(リーダーボードの「人の判断との検証」)。別のデータでの確認と、チェックポイントへの頑健性の検証は済んでいません。
  既定の config では無効で、`metrics.vap_distance.enabled: true` にした場合だけ参考値として併記されます。
  報告するときは「実験的指標」と添えてください。

比較用に、同じ 256 クラス VAP 定式化を使う **TurnNat 系の尤度スコア**(`metrics/turnnat.py`)も
実装しています。参照応答を必要としない絶対尺度で、位置づけは
[docs/related_metrics.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/related_metrics.md) を参照。

TOR には自明な解があるため(沈黙し続ければ Pause / BC は「正解」、喋り続ければ Smooth TT は
「正解」)、`silence_baseline` と `always_talk_baseline` を全タスクで併記します。
Pause の無反応 + 割り込みでは、沈黙し続けると 1.0(すべて無反応)、喋り続けるとほぼすべてが割り込みになって 1.0 以上になり、どちらも良い値になりません。

Backchannel はモデルの能力に依存する任意タスクとして扱います。サーバ側のターン検出により
ユーザ発話中の出力が制約される API は、同時入出力可能なモデルと同一ランキングで比較しません。

**指標の位置づけ**: ターンテイキングの指標は「人が自然と感じる範囲(許容範囲)の外に出ているか」を測るもので、
許容範囲の中の個性(相槌の多寡、間の長短)は採点しません。Smooth TT では「録音の人間 B に近い」が許容範囲の中心として成り立ちましたが、
Pause では成り立たなかったため(人の判断との検証で、ポーズに短く声を出したシステムが選ばれた)、Pause の順位に使う指標は
「ポーズで短く反応したか(相槌の有無)と、相手に被せて続けなかったか」を測ります。
相手の発話中の相槌(Backchanneling)は別の課題として定義のみ公開しています(未採点)。

**値の解釈**: 応答のタイミングの値そのものに、良い・悪いの区別はありません。相手の声を聞きながら同時に話せるモデルでは、
いつ話し始めるかはモデルの振る舞いであり、処理の遅れのような性能の値ではないからです。このツールキットが出すのは、振る舞いの記述と、
名前を挙げた基準との比較です。基準は 2 つあります。人どうしの録音での振る舞い(人間らしさ)と、聴取実験で第三者の聴取者が自然と判断した側
(聴取者の判断)です。この文書の「小さいほど良い」「大きいほど良い」は、その基準に近いという意味です。掲載値の基準は、どちらも 1 種類の対話
(このベンチマークの評価セット)から得たものです。関係性、ペルソナ、課題が違う対話では、同じ値が同じ意味を持つとは限りません。

### Pause の順位に使う指標と提案指標

人の判断との検証([リーダーボードの「人の判断との検証」](https://llm-jp.github.io/full-duplex-bench-ja/#validation-sec)、聴取実験 2026-11)で、
TOR・元の VAP-distance より人の選好と合った 2 つの指標を実装しています。どちらも TOR と元の VAP-distance の値は変えず、
`score-offline` の要約(`summary.json` / `summary.csv`)と事象単位の結果に列を加えます。扱いと検証の状況は 2 つの指標で違います。

- 割り込みと無反応を罰する Pause 指標(無反応 + 割り込み): 0.2.0 から**リーダーボードの Pause の順位**に使い、既定で採点します
  (`metrics.pause_response.enabled: false` で止められます。応答音声が無いクリップでは計算しません)。
  構成を決めた聴取実験(9 システム)のあと、**判定の基準と分析の手順を先に決めた 2 回目の聴取実験**で聴取者の判断との対応を確認しました。
  2 回目は同じ評価セットの事象で、1 回目に提示していないシステムの組だけを使いました(実システム 7 つ)。
  参加者の一部は 1 回目にも参加していました(その参加者を除いた分析でも向きは同じでした)。数値は下の「2 回目の聴取実験の数値」にあります。
- 境界重み付き VAP-distance: 提案指標のままで、既定では無効です。検証は 1 回目の聴取実験だけで、構成もそのデータで選んだものです。

どちらも、検証は 1 コーパス(LLM-jp-Zoom1)の評価セットの上に限られ、別のコーパスでの確認は済んでいません。
Pause の順位を解釈するときは、次の点に注意してください。

- 値は「何も出力しないとき 1.0」を基準に見ます。1.0 を超えるのは、割り込んだ事象の割合が、反応した事象の割合を上回るときです。
- 0.2 秒以上の声があれば反応と数え、相槌・息・雑音は区別しません。
- 聴取者が選んだのは、ポーズで短く反応し、相手に被せないシステムでした。録音の人間 B の振る舞い(この評価セットのポーズではほとんど声を出していない)とは一致しません。
- 商用 API 3 システムの値は、アダプタを修正する前に取得した応答音声によるものです(下の「既知の限界」の 4〜6。コードは修正済みで、応答の取り直しはこれから)。その録音では割り込みの通知を無視しているので、API 側で止まるはずの応答が続いたものとして割り込みに数えられることがあります。Gemini Live の録音は、1 クリップにつき最初のターンだけです。商用 API の応答は到着時刻で時間軸に置くので、通信の遅れの分だけポーズの中の反応は遅くなります。

#### 2 回目の聴取実験の数値

確認したのは Pause の「無反応 + 割り込み」だけです。判定の基準と分析の手順は、回収の前に決めて固定しました。

- 刺激: Pause の 58 事象から作った 84 対(同じ事象に対する 2 システムの応答)。実システム 7 つで、1 回目に提示していない組だけを使いました。
- 参加者: クラウドソーシングの 42 人。1 対につき 5 票を集め、反復の組で選択が食い違った 3 人を事前の基準で除き、39 人(390 票)を分析しました。
- 評価者間の一致: 1 票と残りの多数派の一致 0.806、Fleiss κ 0.573。

| 確認したこと | 事前に決めた基準 | 結果 |
|---|---|---|
| システムの順位が、聴取者の順位(Bradley–Terry)と合うか | Spearman ρ ≥ 0.6 | ρ = 0.857(95% 区間 0.607〜0.929。1 システムを抜いても 0.771〜0.943) |
| 指標が差をつけた対で、聴取者の多数派が指標の良い側を選ぶか | 片側の正確二項検定、α = 0.025 | 51 対のうち 38 対(0.745)、p = 0.00031 |
| TOR より聴取者の多数派と合うか | 一致率の差 > 0、片側の並べ替え検定、α = 0.025 | 0.651 対 0.446(差 +0.205、83 対)、p = 0.00042 |

表の 2 行目と 3 行目の検定は、Holm の補正を掛けても基準を満たします。数値を解釈するときは、次の点に注意してください。

- 42 人のうち 29 人は 1 回目の聴取実験にも参加していました。この 29 人を除いた 13 人(130 票)では、ρ = 0.821(95% 区間 0.285〜0.894)、
  42 対のうち 29 対(0.690、p = 0.0098)、TOR との差 +0.154(65 対、p = 0.020)です。向きは同じですが、順位相関の区間の下限は基準の 0.6 を下回ります。
- 7 システムのうち、この指標の値が離れていた(小さかった)のは LLM-jp-Live だけで、残りの 6 システムは近い値に集まっていました。
- 境界重み付き VAP-distance との一致率の差は +0.060(95% 区間 −0.073〜+0.200)で、どちらが聴取者に合うかは言えません。
- 同じ事象から作った対どうしの相関は、検定に入れていません。
- 対象は Pause だけ、日本語、1 コーパスです。聴取者は対話の当事者ではなく、録音を聞いた第三者です。

- **境界重み付き VAP-distance**(Smooth TT 用、`metrics.vap_distance.weighting: boundary`、`vap_distance.enabled: true` が前提)—
  元の VAP-distance が判定窓の D_KL(P_t‖Q_t) を等重みで平均するのに対し、境界 t0(A の話し終わり)からの重み
  w_t = exp(−|t − t0| / τ)(`tau_seconds`、既定 2.0 秒)で加重平均します。平均する範囲は判定窓の前 5 秒・後 1.5 秒まで
  (聴取者が聞いた範囲。`boundary_pre_seconds` / `boundary_post_seconds`)。要約の列は `vapd_boundary`(事象平均、小さいほど人間 B に近い)と
  `vapd_boundary_ci_*`。Pause にも `boundary_tasks: [pause, smooth_tt]` で適用できます(t0 = 間の始まり)が、検証で選ばれたのは Smooth TT だけです。
  検証時のチェックポイントは VAP-Realtime 配布版で、既定の MIT 版での値は検証していません。
- **割り込みと無反応を罰する Pause 指標**(Pause 用、`metrics.pause_response`、既定で有効)— ポーズ [g_s, g_e] ごとに、
  無反応 = ポーズの中の部分が 0.2 秒以上の有声区間が無ければ 1、割り込み = ポーズの中で始まり A の再開後 0.5 秒以上続く有声区間がある、
  またはポーズの前 2 秒で A と 0.5 秒を超えて重なっていれば 1 とし、指標 = 無反応 + 割り込み(0〜2、小さいほど良い)。
  システムの値は事象平均です。有声区間は応答音声(`combined.wav` の ch1)と A(GT の ch0)のエネルギー VAD
  (50 ms 枠、各チャネルの 99.5 パーセンタイルの 5 %)から取り、ASR も VAP も使いません。要約の列は `pause_response`
  (`pause_response_ci_*`)、`pause_no_response_rate`、`pause_interrupt_rate`。閾値 4 つは config で変えられます。
  録音の人間 B はこの評価セットのポーズでほとんど声を出していない(聴取に使った 100 事象のうち 12)一方、聴取者はポーズで短く反応したシステムを選んだため、
  人間 B との距離ではなく「反応したか」と「被せて続けなかったか」を直接数えます。相槌・息・雑音は区別しません。
  反応が相槌語だったかどうかは、`analyze-profile` が書き起こしから参考値として出します(順位には使いません)。

### 既知の限界

二値 TOR は ASR 転写ベースの判定のため、ASR パイプラインの誤りを継承します。実データで確認した 3 パターン:

1. **整列ずれによる偽陰性** — WhisperX の文字整列が発話開始を遅らせ、イベント窓との重なりを取りこぼす
   (開始時刻ずれの中央値 0.14 秒、p90 は 0.94 秒)。
2. **正解音声の欠落** — Zoom の話者別トラックの無音ゲーティングで人間 B の短い相槌が録音から消え、
   転写にのみ残る(転写された窓内相槌の約 1/3 が音響的に無音)。VAP-distance の正解参照にも影響し得る。
3. **ASR の誤認識（無音区間での転写）による偽陽性** — ほぼ無音のモデル出力に ASR が短語を長い区間で転写し、
   相槌免除(≤6 文字かつ ≤1.5 秒)を外れてターン奪取扱いになる。

VAP-distance は生波形から計算するため 1・3 の影響を受けません(2 は要注意)。
`sample-human-eval` / `analyze-human-eval` はこれらの妥当性を人手で検証するためのものです。

アダプタ間の公平性について、次の 3 点はコードでは修正済みです(`timeline: playout`。「[モデルアダプタ](#モデルアダプタ)」の「応答の時間軸」)。
リーダーボードの値は修正前の録音のままです。商用 API 3 システムの応答は取り直しておらず、Moshi 系の録音にはフレームの到着時刻が残っていないので、
修正後の作り方の値は応答を取り直すまで出せません(2026-11-15 の採点し直しも同じ応答音声を使っています)。

4. **修正前の商用 API の録音は割り込みの通知を無視している** — 0.2.0 までの `gemini_live` / `openai_realtime` は、サーバが送る割り込みの通知
   (Gemini の `server_content.interrupted`、OpenAI Realtime プロトコルの `input_audio_buffer.speech_started`。サーバが打ち切った応答は
   `response.done` の `status` が `cancelled` になる)を処理せず、受信した音声を全部時間軸に残していました。
   実際のクライアントは相手が話し始めたら再生を止めるので、API 側で途中で止まるはずの応答が
   続けて話したものとして採点されます(例: Pause の間で短く話し始めた応答が 1.5 秒を超える発話になり TO = 1 になりうる)。
   現在の既定(`playout`)は、通知が届いた時刻で再生を止めます。
5. **修正前の録音は応答の時間軸の作り方がアダプタで異なる** — 0.2.0 までは、Moshi 系(`moshi_ws`)が受信したフレームを受信順に時刻 0 から連結し、
   商用 API は到着時刻で配置していました。掲載値の応答の遅れ(`lat_median`)は、アダプタをまたぐと厳密には同じ尺度になっていません。
   現在の既定は、どのアダプタも到着時刻と再生の待ち行列で配置します。
6. **修正前の Gemini Live の録音は 1 クリップにつき最初のターンだけ** — 0.2.0 までの `gemini_live` は、最初のターンの完了(`turn_complete`)で
   受信を終えていました(SDK の `session.receive()` が 1 ターンごとに終わるため)。同じクリップの中のそれより後の応答は録音されていません。
   掲載値に使った応答音声を 0.5 秒以上の無音で区切って数えると、Gemini Live は 400 クリップすべてで音声のまとまりが 1 つ以下でした
   (1 つが 380、0 が 20)。同じ数え方で 2 つ以上あるクリップは、GPT-Realtime が 300、Grok Voice が 210 です。
   最初のターンより後にある事象は、応答が無いものとして採点されています。値がどちら向きにずれるかは、取り直すまで分かりません。
   時刻の原点も接続を開く前にあり、接続後を原点とする他のアダプタと揃っていませんでした。
   現在の既定は、入力を送り終えるまで受信を続け、原点を接続後に置きます。

### Full-Duplex-Bench v1 / v1.5 との対応

課題の名前と考え方は Full-Duplex-Bench に合わせています。言語、データ、判定のルールは違います。
**このツールキットの数値と、英語の Full-Duplex-Bench の数値は比べられません。**
下の表は、原論文(v1 は [arXiv:2503.04721](https://arxiv.org/abs/2503.04721) の v3、v1.5 は [arXiv:2507.23159](https://arxiv.org/abs/2507.23159) の v4)と、
公開されている採点スクリプト([`v1_v1.5/evaluation/`](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/main/v1_v1.5/evaluation)、2026-11-18 時点の main ブランチ)を読んで作りました。

**課題の対応**

| Full-Duplex-Bench | 課題 | 原論文のデータ(すべて英語) | このツールキット |
|---|---|---|---|
| v1 | Pause Handling | Candor の実対話 216 件、合成音声 137 件 | 実装済み(日本語の実対話。合成音声の条件はなし) |
| v1 | Smooth Turn-Taking | Candor の実対話 119 件 | 実装済み(日本語の実対話) |
| v1 | Backchanneling(システムの相槌) | ICC の実対話 55 件 | 事象の定義と値の計算だけ(実験的。順位を付けず、既定の `tasks` に含めない) |
| v1 | User Interruption | 合成音声 200 件 | 未対応 |
| v1.5 | User Interruption / User Backchannel / User Talking to Others / Background Speech | 合成音声 200 / 99 / 100 / 100 件。システムが話している最中に、ユーザ側の音声を重ねる | 未対応(ユーザの相槌と割り込みの設計案は [docs/design/next-tasks.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/design/next-tasks.md)) |

**Pause Handling と Smooth Turn-Taking の判定の違い**

| 項目 | Full-Duplex-Bench v1 | このツールキット |
|---|---|---|
| 入力 | 1 件に事象が 1 つ。Smooth Turn-Taking は末尾に 5 秒の無音を足す | 対話の途中の 20 秒(事象を中央に置く)。無音は足さない。1 つのクリップに事象が複数入ることがある |
| Pause の事象 | 話者が 1 人だけ話している区間から、ターンの中に 0.4〜1.0 秒のポーズがあるものを選ぶ。5 秒未満のターンは除く | ほぼ同じ(ポーズは 0.4〜1.0 秒、ターンは 5 秒以上)。録音の相手(人間 B)がポーズの中で 0.1 秒以上話していたものと、ポーズの前後が相槌の長さの発話であるものを除く |
| Smooth Turn-Taking の事象 | 続く 2 つのターンの間が 0.4 秒未満で、重なりが無く、どちらのターンも 4 秒より長く、相槌ではない | ほぼ同じ(A が 4 秒以上、間が 0.4 秒未満、B が 4 秒以上)。話者交替に限る設定(`detection.smooth_tt_roles`)は独自 |
| 出力のどこを見るか | 出力の全体 | 事象のまわりの時間の範囲 |
| 相槌とみなす出力 | 論文の記述は「1 秒未満かつ 2 語未満」。スクリプトは、出力全体が 1 秒未満かつ 3 語以下 | 6 文字以下かつ 1.5 秒以下の発話 |
| Pause の TO = 1 | 相槌とみなせない出力がある | ポーズの区間に 0.1 秒以上重なる発話のうち、相槌とみなせないものがある |
| Smooth Turn-Taking の TO = 1 | 相槌とみなせない出力がある(無音か相槌だけなら TO = 0) | 話し終わりの 0.5 秒前から 2.0 秒後までに始まる、3 文字以上の発話がある |
| 応答の遅れ | ユーザの話し終わりからモデルの話し始めまで。TO = 1 のときだけ。負の値は 0 にする | 同じ。上の範囲の中だけで測る。符号つきの値は `onset` に残す |
| 転写 | 英語の ASR(parakeet-tdt-0.6b-v2、語ごとの時刻) | 日本語の ASR(既定は ReazonSpeech と WhisperX、文字ごとの時刻)。`detection.system_activity: audio` では、時刻を応答音声の区間から取る |
| 順位に使う値 | Pause は TOR(小さいほど良い)、Smooth Turn-Taking は TOR(大きいほど良い) | Smooth Turn-Taking は TOR(大きいほど良い)。Pause は無反応 + 割り込み(小さいほど良い)。Pause の TOR は参考値 |

- **文字数で数える理由**: 日本語の転写には語の区切りが無いので、語の数ではなく文字の数で相槌と発話を分けます。
- **事象のまわりだけを見る理由**: 原論文は事象ごとに切り出した入力を使うので、出力の全体を見て判定できます。このツールキットは対話の途中の 20 秒をそのまま流すので、事象の時刻のまわりだけを見ます。
- **Pause の順位を TOR にしない理由**: 聴取実験で、Pause の TOR が人の判断と逆を向いたためです(上の「Pause の順位に使う指標と提案指標」)。
- **同じ名前でも値は一致しない**: Smooth Turn-Taking の TOR は、どちらも「話し終わりでターンを取った割合」です。ただし上の表のとおり判定の範囲としきい値が違うので、同じモデルでも同じ値にはなりません。

**Backchanneling(実験的)の値の違い**

| 項目 | Full-Duplex-Bench v1 | このツールキット |
|---|---|---|
| 人間の参照 | 刺激ごとの分布。ICC で、1 つの刺激に多数の参加者(平均 59 人)が相槌を入れる位置を答えたものから作る | 事象ごとの、録音の人間 B(1 人)が実際に相槌を打った時刻 |
| 相槌の頻度 | スクリプトは、相槌の数をモデルの出力音声の長さで割る(1 秒あたり) | 相槌の数を A の発話の長さで割る(`bc_freq`、1 秒あたり) |
| タイミングの JSD | 0.2 秒の区間。相槌の始まりから終わりまでの区間をすべて数える。スクリプトは `scipy.spatial.distance.jensenshannon`(JS 距離。ダイバージェンスの平方根、自然対数)を件ごとに計算して平均する | 0.2 秒の区間。相槌の始まりの時刻だけを数える。底 2 の JS ダイバージェンス(0〜1)を事象ごとに計算して平均する |
| 相槌が 1 つも無いとき | スクリプトは 1(論文の記述は「一様分布とみなす」) | 1.0 |
| TO = 1 | スクリプトは、3 秒を超える発話区間があるか、相槌とみなせない出力がある | A の発話に重なる発話のうち、6 文字を超えるか 1.5 秒を超えるものがある |

**v1.5 との関係**

v1.5 は、システムが話している最中にユーザ側の音声が重なる 4 つの場面を扱います。重なりのあとの振る舞いを転写から 4 種類(Respond / Resume / Uncertain / Unknown)に分け、
話すのをやめるまでの時間(stop latency)と、重なりが終わってから次に話し始めるまでの時間(response latency)を測ります。
このツールキットには、これに対応する課題も指標もまだありません。`measure` が出す「ユーザの発話中に話し始めた回数」と「重なりの割合」は録音全体の統計で、v1.5 の場面ごとの指標とは別のものです。

v2([arXiv:2510.07838](https://arxiv.org/abs/2510.07838)、多ターンの対話を自動の試験者で評価)と v3([arXiv:2604.04847](https://arxiv.org/abs/2604.04847)、ツールの利用)は、発話タイミングの採点とは対象が違います。
対応する課題はありません。ほかの指標との関係は [docs/related_metrics.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/related_metrics.md) にあります。

## 構成

```
src/fdbja/
  cli.py                    # fdbja コマンド(reconstruct | infer | transcribe | score-offline
                            #              | check-responses | leaderboard | analyze-pause | analyze-profile
                            #              | sample-human-eval | analyze-human-eval)
                            #              | measure | make-profile | measure-contexts | compare-runs
                            #              | rebuild-timeline)
  config.py  runner.py  report.py  io_audio.py
  summary.py                # 95% 区間・応答の遅れ・採点条件(summary.json / summary.csv)
  turn_profile.py           # analyze-profile(システムの傾向と事象単位のレポート)
  repeated.py               # compare-runs(取得を繰り返した結果からシステムの差を判定)
  response_check.py         # check-responses(infer の出力の点検)
  rebuild.py                # rebuild-timeline(受信の記録から別の時間軸で配置し直す)
  measurement.py            # measure / make-profile(任意の 2 チャネル録音のタイミング統計、基準プロファイル)
  data/event_detection.py   # pause / smooth_tt / bc 検出器(jchat 入力)
  data/reconstruct.py       # コーパス → 評価クリップ + manifest
  metrics/tor.py            # 二値 Takeover Rate
  metrics/vap_distance.py   # 連続 VAP-distance(バックエンド非依存)
  metrics/turnnat.py        # TurnNat 系 NLL スコア(比較用)
  metrics/discrimination.py # AUC・点双列相関
  metrics/agreement.py      # 人手評価の一致率・κ・ICC
  adapters/                 # ModelAdapter 実装(moshi_ws / gemini_live / openai_realtime / baselines)
  vap/                      # VAP バックエンド(VAP-Realtime をラップ)
  asr/                      # ASR バックエンド(reazonspeech_nemo / reazonspeech_k2 / reazonspeech_whisperx)
  human_eval.py  analyze_human_eval.py  pause_analysis.py
configs/default.yaml        # 評価設定(検出閾値・モデル一覧・レイアウト)
examples/dummy/             # 合成コーパスの生成・音量ベースの代用 ASR・動作確認用 config(自前の対話の手順の config も)
examples/adapters/          # 自作の ModelAdapter の最小例と config
examples/compare_runs/      # compare-runs を試すための合成の results.json を作るスクリプト
webui/                      # 人手評価用の静的 Web UI(依存ライブラリなし)
docs/                       # リーダーボード(GitHub Pages)と設計メモ
tests/                      # pytest(コアのみ、外部依存なし。合成コーパスでの通し試験を含む)
```

config 駆動で、**データはコードと別レイヤ**として扱います。自分のモデルを評価するには
`ModelAdapter`(`adapters/base.py`)を実装するか、上記レイアウトに出力を置きます。

## データ

リポジトリには音声・コーパスを同梱しません(`docs/samples/` の試聴用抜粋 — 3 事象 × 刺激・人間 B・モデル 2 つ — を除く)。
評価クリップは LLM-jp-Zoom1 から `reconstruct` でローカル生成します。
LLM-jp-Zoom1 は公開準備中です。コーパスが手元に無い場合は、合成データでの動作確認(クイックスタート 1.)と、
自前の 2 チャネル対話からの評価セット作成(同 3.)が使えます。
入手方法、in-domain / out-of-domain の報告義務、held-out の方針は [DATASET.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/DATASET.md) を参照。

## ライセンス

- **コード**: Apache-2.0([LICENSE](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/LICENSE))。
- **バックエンドとデータは対象外**で、それぞれの条件に従ってください。

| 構成要素 | 条件 | 出典 |
|---------|------|------|
| VAP-Realtime(コード) | MIT | [inokoj/VAP-Realtime](https://github.com/inokoj/VAP-Realtime) |
| 日本語 VAP チェックポイント `vap_state_dict_jp_kyoto_20hz_2500msec.pt`(既定) | MIT。本リポジトリには含めず、Hugging Face からリビジョン `fe24ac6` を指定して取得 | [maai-kyoto/vap_jp_kyoto](https://huggingface.co/maai-kyoto/vap_jp_kyoto) |
| 日本語 VAP チェックポイント `vap_state_dict_jp_20hz_2500msec.pt`(2026-07 時点のリーダーボードで使用。現在の掲載値は MIT チェックポイントで採点し直したもの) | **学術目的のみ**(academic purposes only)。同じコード経路で読み込める | VAP-Realtime README「Lisence」節(綴りは原文のまま) |
| CPC エンコーダ `60k_epoch4-d0f474de.pt` | MIT(facebookresearch/CPC_audio) | 同上 |
| ReazonSpeech(コード、`reazonspeech-{nemo,k2,espnet}-asr`) | Apache-2.0 | [reazon-research/ReazonSpeech](https://github.com/reazon-research/ReazonSpeech) |
| ReazonSpeech モデル(`reazonspeech-nemo-v2` / `reazonspeech-k2-v2` / `reazonspeech-espnet-v2`) | Apache-2.0(各モデルカード) | [Hugging Face: reazon-research](https://huggingface.co/reazon-research) |
| NVIDIA NeMo(`nemo_toolkit`、`asr-nemo` の依存) | Apache-2.0 | [NVIDIA/NeMo](https://github.com/NVIDIA/NeMo) |
| sherpa-onnx(`asr-k2` の依存) | Apache-2.0 | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) |
| ESPnet(`asr-reazon-whisperx` の依存) | Apache-2.0 | [espnet/espnet](https://github.com/espnet/espnet) |
| WhisperX(整列) | BSD-2-Clause | [m-bain/whisperX](https://github.com/m-bain/whisperX) |
| WhisperX が日本語整列に使う wav2vec2 モデル(`jonatasgrosman/wav2vec2-large-xlsr-53-japanese`) | Apache-2.0(モデルカード) | [Hugging Face](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-japanese) |
| Full-Duplex-Bench(設計の出典) | CC BY-NC 4.0。本リポジトリはコードを流用せず、事象定義と TOR の定義を独立に再実装 | [DanielLin94144/Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) |
| LLM-jp-Zoom1(評価コーパス) | コーパスの利用条件に従う。`docs/samples/` の音声は同コーパスからの抜粋で、同じ条件が及ぶ | [DATASET.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/DATASET.md) |
| 評価対象モデルの出力(`docs/samples/`) | LLM-jp-Moshi-v1(Apache-2.0)と J-Moshi-ext(CC BY-NC 4.0)の出力のみ収録。商用 API の出力は収録していない | 各モデルカード |

既定の構成(コード Apache-2.0、VAP-Realtime MIT、VAP チェックポイント MIT、CPC MIT、ReazonSpeech / ESPnet Apache-2.0、
WhisperX BSD-2-Clause)であれば、採点結果の利用に商用・非商用の制限はありません。
学術目的限定のチェックポイントを使った場合はその条件が結果にも及びます。

## 引用

本ツールキットを使った場合は、日本音響学会 2026 年秋季研究発表会の講演(2-7-12)を引用してください
([CITATION.cff](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/CITATION.cff) にも同じ書誌情報があります)。

```bibtex
@inproceedings{abe2026fdbja_asj,
  title     = {Full-Duplex-Bench-JA: 日本語フルデュプレックス音声対話モデル評価のためのベンチマーク構築},
  author    = {阿部 雄斗 and 佐伯 真於 and 高道 慎之介 and 藤江 真也 and 小川 哲司 and 東中 竜一郎},
  booktitle = {日本音響学会 2026 年秋季研究発表会 講演論文集},
  note      = {2-7-12},
  year      = {2026},
  month     = sep
}
```

## ロードマップ

1. 評価データの公開(LLM-jp-Zoom1 の公開に連動)。
2. システムの相槌課題(Backchanneling)を採点対象に(聴取で確認したあと)。
3. システムが先に話している場面の 2 課題(v1 の User Interruption と、v1.5 のユーザの相槌)。設計案は [docs/design/next-tasks.md](https://github.com/llm-jp/full-duplex-bench-ja/blob/main/docs/design/next-tasks.md)。

## バージョン / 変更履歴

- **次のリリースに入る変更(main)** — `analyze-profile`: システムごとに表の値を文にした記述を `profile.md` と端末に出す(`--lang en|ja`)。表と CSV の値、列は変えていない。
  `measure`: レポートの末尾に、値を文にした記述を出す(`--lang en|ja`)。表の値と `--json` の出力は変えていない。
- **0.3.0(2026-12-07)** — アダプタ間の公平性の修正(「既知の限界」の 4〜6)、取得した応答の点検(`check-responses`)、取得の繰り返しからシステムの差を判定する `compare-runs`、応答を別の時間軸で配置し直す `rebuild-timeline`、対話の条件ごとに測る `measure-contexts`、`analyze-profile` の Pause の内訳。`score-offline` の要約の値の定義は変えていない。既定の変更は、ストリーミングのアダプタの応答の時間軸を `playout` にした 1 点(`infer` の出力は 0.2.0 と同じにならない。0.2.0 で公開した値を再現するときは `timeline: legacy` を指定する)。掲載値は変えていない(0.2.0 までの時間軸で取得した応答のまま)。
  - `compare-runs`(新規): 同じクリップで応答の取得を繰り返した `results.json` を並べて受け取り、システムの値とシステムどうしの差を区間つきで出す。
    区間は、クリップの bootstrap と、取得 × クリップの分散成分による区間の広いほう。差は全部の組について同時に成り立つ水準(Bonferroni)で、
    `different` / `equivalent` / `undetermined` の 3 通りに判定する(`--margin` は必須)。取得の回数を決めるための、区間の半幅の見込みも出す。採点の値は変わらない。
  - `score-offline` が、採点した音声の時間軸のルールを `results.json` / `summary.json` の `timeline_by_model` に残す(課題とシステムごとに、最初に採点したクリップの受信の記録から。記録が無ければ `null`、記録から作り直した音声が採点した音声と違えばその旨)。
    `compare-runs` は、取得の間やシステムの間でルールが違うときに注意を表示する。採点の値は変わらない。
  - `rebuild-timeline`(新規): 受信の記録(`events.json` / `received.wav`)から、応答を取り直さずに別の時間軸(`playout` / `legacy`)で配置し直し、
    別のシステム(`<元の名前>_legacy` など)として元の出力の隣に書く。元の出力と採点の値は変わらない。
  - `fdbja --version`(新規)。結果を報告するときに書く項目の一覧を `docs/reporting.md` に追加。
    2 つの時間軸の値を示すときの書き方(`playout` を主、`legacy` を参考の列)も `docs/reporting.md` に記載。
    録音が無くても `compare-runs` を試せるように、合成の値の `results.json` を作る例を `examples/compare_runs/` に追加。
  - 文書: 「Full-Duplex-Bench v1 / v1.5 との対応」を追加(課題の対応、Pause Handling と Smooth Turn-Taking の判定のルールの違い、Backchanneling の値の違い)。
    TOR の説明を「同じ定義」から「同じ考え方の指標(しきい値と見る範囲は違う)」に直した。採点の値は変わらない。
  - `check-responses`(新規): `infer` の出力を採点の前に点検する。受信の記録を再生し、時間軸のルールの不一致、入力の途中で終わった受信、全クリップが空の出力、
    記録と音声の食い違い、応答の途中の音声の途切れを所見として出す。`--strict` で誤りがあれば終了コード 1。モデルにも API にも接続しない。
  - ストリーミングのアダプタが、受信を終えた時刻と理由を `events.json` に残す(`client.receive_end`)。応答音声と採点の値は変わらない。
  - `gemini_live` / `openai_realtime` が、モデル名・声・指示文の識別子を `events.json` に残す(`client.session`)。
  - `infer`: アダプタの呼び出しが失敗したクリップで全体を止めず、出力を書かずに次へ進む(再実行でそのクリップだけ取り直す。失敗が 5 クリップ続いたモデルは打ち切る)。
    `combined.wav` をクリップの最後に書き、途中で止めたときに書きかけのクリップが取得済みとして残らないようにした。
  - `events.json` に、記録を書いた fdbja のバージョンと取得を始めた日時(UTC)を残す。`check-responses` がシステムごとに表示し、バージョンが混ざっていれば注意を出す。
  - `gemini_live`: 指示文を `instructions` で差し替えられるようにした(`openai_realtime` と同じ。既定の指示文は変えていない)。
    README に既定の指示文を明記した。
  - `analyze-profile`: Pause の傾向を、順位に使う指標(無反応 + 割り込み)のルールで出すようにした。列 `pause_no_reaction` / `pause_barge_in` / `pause_brief` を追加し、
    被せる型の判定と散布図の横軸を、書き起こしによる「話し続けた」(= TOR)から割り込み率に変えた(`--barge-in-hi`)。傾向に「反応しない型」(`--no-reaction-hi`)を追加。
    0.2.0 までは、短く反応して引くシステムが被せる型と表示されることがあった。
  - `analyze-profile`: 短い反応の内訳(相槌語だけ / ほかの語 / 文字なし)を参考値として追加。順位には使わない。
  - `score-offline`: `events` の Pause の行に `reaction_chars` / `reaction_residual_chars`(反応の区間の文字数と、相槌語と笑いを除いた残り)を追加。
    設定 `metrics.pause_response.reaction_text_margin_seconds`(既定 0.2)。要約の値は変わらない。
  - ストリーミングのアダプタ(`moshi_ws` / `gemini_live` / `openai_realtime`)の応答の時間軸を共通のルールにした(`adapters/_timeline.py`)。
    既定は `timeline: playout`(到着時刻と再生の待ち行列で置き、割り込みの通知で未再生の音声を捨てる)。0.2.0 までの作り方は `timeline: legacy` で選べる。
    **既定のままでは、`infer` の出力は 0.2.0 と同じにならない**(Moshi 系も応答の位置が到着時刻になり、出力の長さが入力 + 末尾の無音になる)。
    0.2.0 で公開した値を再現するときは `timeline: legacy` を指定する。
  - `gemini_live`: `server_content.interrupted` で再生を止める。入力を送り終えるまで受信を続ける(0.2.0 までは最初のターンの完了で受信を終えていた)。時刻の原点を接続後に。
  - `openai_realtime`: `input_audio_buffer.speech_started` で再生を止め、再生した長さを `conversation.item.truncate` で返す(`send_truncate`)。
    打ち切られた応答の音声が通知より後に届いても再生しない。
  - `infer` が受信の記録 `events.json` と受信した音声 `received.wav` を保存する。応答を取り直さずに別のルールの時間軸を作り直せる
    (`timeline_from_record`)。`DialogueResponse` に `events` / `received_audio`(省略可)。
  - README と docstring の OpenAI Realtime のイベント名を訂正(`response.cancelled` というイベントは無い。打ち切りは `response.done` の `status: cancelled`)。
  - `measure-contexts`(新規): 1 つのシステムを複数の対話の条件(タスク、場面、関係、ペルソナ)で測る。条件ごとに同じ条件の人どうしの録音と並べ、
    条件の間の変化が人どうしの録音の変化と同じ向きかを、録音を単位にした t 区間(差は Welch の t 区間)で判定する。聴取者の判断とは照合していない。
    区間は、評価セットの人どうしの録音を同じ条件の中で 2 組に分けて確かめた。条件の違う実際の録音ではまだ測っていない。
    `measure` の出力と採点の値は変わらない。
  - `make-profile`: プロファイルに録音ごとの値(`reference_recordings`、6 つの数値、ファイル名なし)を書く。形式名は `fdbja-profile/1` のまま。
    この欄の無いプロファイルも `measure` ではそのまま使える。

- **0.2.0(2026-11-15)** — 外部の利用者が自前のデータ・モデルで評価するための整備と、PyPI での配布(`pip install fdbja`)。TOR・VAP-distance・応答潜時の定義は変えていない(既存の数値は同じ手順で再現する)。既定の変更は、Pause の無反応 + 割り込みを採点するようにした 1 点。
  - 自前の 2 チャネル対話から評価セットを作る経路: `transcribe --wav` に `--channel 0 1 --speaker A B`(2 チャンネルを話者ラベル付きで 1 つの jchat に)、
    `reconstruct` に任意のディレクトリ構成を読む `corpus.layout: generic`(`--layout generic`)、話者ラベルが A / B でない転写の警告。合成データの `--layout generic --audio-only`。
  - 自作モデルをつなぐ口: `fdbja.adapters.register_adapter`、config の `adapter: "モジュール:クラス"` と `adapter: offline`、例 `examples/adapters/`。
    アダプタを作れない項目は `infer` が飛ばして続ける。`infer` / `score-offline` に `--model`。
  - `score-offline` の要約に `n_clips`、`TOR_ci` / `dkl_ci`(事象の bootstrap)、応答の遅れの分位点と丸めない遅れ(`onset_*`、被せの割合 `overlap_rate`)、
    採点条件(`boundaries` / `system_activity` / `asr` / `vap_checkpoint` / `ci`)を追加し、`summary.json` / `summary.csv` も出力。キー名は `docs/results.json` に合わせた。
  - `analyze-profile`: システムごとの傾向(黙る型 / 被せる型 / 遅い型)の表と散布図、事象単位の判定と理由の CSV。
  - 人の判断で検証した 2 指標を追加(README「Pause の順位に使う指標と提案指標」): 境界重み付き VAP-distance
    (`metrics.vap_distance.weighting: boundary`、`tau_seconds`、要約の `vapd_boundary`。既定では無効)と、割り込みと無反応を罰する Pause 指標
    (`metrics.pause_response`、要約の `pause_response` / `pause_no_response_rate` / `pause_interrupt_rate`。既定で有効)。TOR と VAP-distance の値は変わらない。
  - **リーダーボードの Pause の順位を、TOR(望ましい振る舞いの割合)から「無反応 + 割り込み」に変更**。Pause の TOR は参考値として残す。
    Smooth TT の順位は TOR のまま。2 課題は指標の向きと尺度が違うため、総合の順位は付けない。
    掲載値は 9 システムを 1 回の実行で採点し直した(2026-11-15。Pause に無反応 + 割り込みの列を追加、95% 区間の再標本化を 2,000 回から 10,000 回に)。
    TOR・応答潜時・事象数は以前の掲載値と一致。VAP-distance は LLM-jp-Live の Pause だけ小数第 4 位が変わった(1.8482 → 1.8484。モデルの予測確率を別の計算機で計算し直したため)。95% 区間の端は最大 0.015 動いた。
  - `leaderboard` コマンド: `summary.json` をリーダーボードと同じ課題ごとの順位で表示し、`--reference docs/results.json` で掲載値と並べる(採点条件が違えば警告)。
  - CI に Python 3.13 と extras(vap / analysis / always-talk)の import・解決の確認を追加。開発依存に pytest-cov。
  - ASR バックエンドの依存(`asr-reazon-whisperx` / `asr-nemo` / `asr-k2`)を extra から dependency group に移した
    (`uv sync --extra asr-...` は `uv sync --group asr-...` に)。ReazonSpeech は git リポジトリからだけ配布されており、
    PyPI が git の URL を直接指す依存を持つパッケージを受け付けないため。ロックファイルの各パッケージのバージョンは変わらない。
  - PyPI での配布の準備: tag(`v*`)を push すると、配布物を組み立てて検査し、PyPI に公開するワークフロー
    (`.github/workflows/publish.yml`、Trusted Publishing)。バージョンの一致と、配布物のメタデータに直接 URL の依存が無いことのテストを追加。
  - extra `always-talk`(pyopenjtalk)を追加。古い GPU ドライバでの torch の入れ替えと `uv run --no-sync` の手順を追記。
  - 商用 API の記載を、掲載値を取得したときの条件に合わせた(掲載値は変わらない)。`configs/default.yaml` の Gemini のモデル ID を、リーダーボードの出力に使った
    `gemini-3.1-flash-live-preview` に(従来の `gemini-live-2.5-flash-preview` は掲載値の取得に使っていない)。リーダーボードの表示名「Grok Voice 3.0」を
    「Grok Voice」に(取得は 2026-07 の `grok-voice-latest` で、3.0 の公開より前)。README「モデルアダプタ」とリーダーボードの注記に、取得時期とモデル ID を記載。
  - リーダーボードのサンプル欄に境界の切り替え(音声の境界 / 文字の境界)を追加し、Smooth TT のサンプル事象を差し替え(掲載値は変わらない)。
  - `measure` / `make-profile` コマンドと `from fdbja import measure, load_profile, make_profile`: 任意の 2 チャネル録音から、
    転写なしでタイミングの統計(応答の遅延、ポーズの中の発声、重なり、発話時間の割合)を出す。基本依存だけで動く。
    差し替え可能な基準プロファイル(同梱は `generic` のみ。`make-profile` で作ったものは基準の録音自身の採点値を持つ)と、数値に添える `signature`。
    出力は記述統計 / 人の規範からの外れ / 聴取者の判断と照合した指標の 3 つの層に分けて示し、スコアの対象は `--target`
    (`listener-judgement` / `human-likeness` / `both`)で選ぶ。聴取者の判断と照合した指標(ポーズに対する無反応と割り込み)はプロファイルなしでも出る。
    2 つの対象は別のキーで返し、選んだ対象は `signature` に入る。リーダーボードの数値とは比較できない(README「自分の 2 チャネル音声を測る」)。
    録音ごと・チャネルごとに録音の品質(雑音、チャネル間の音漏れ、クリップ、録音レベル)を推定し、確かめた範囲の外と思われる録音には、
    値のずれる向きを添えた警告を出す(計測値は変えない)。範囲と警告の条件は README「対応する録音条件」。
  - `leaderboard --reference`: 参照側の採点条件に説明文が付いていても値の一致を判定するように修正(`docs/results.json` と並べると境界が同じでも警告が出ていた)。
  - 文書の整理: 「範囲」の記述を Full-Duplex-Bench v1 / v1.5 の課題名に合わせ、VAP-distance の検証状況、サンプル音声のモデルのライセンス、`docs/` 配下の古い記述を更新。どこからも読まれていなかった config の `output.exporters` を削除。
  - **採点に影響しうる不具合の修正(0.2.0 向け)**。いずれも**既定は従来どおり**で、掲載値(`docs/`)は変わりません。
    設定で切り替えた場合は、**掲載値と比べる前に全システムを採点し直して確認が必要**です。
    - 相槌語の長音符: 正規化で長音符「ー」を先に消すため、相槌語リストの「えー」「ふーん」「あー」「へー」などが一致しなかった
      (`smooth_tt_roles` の判定に効く)。`detection.smooth_tt_roles.match_long_vowel: true` で長音符込みで照合する(数えるときだけ長音符を除く)。
    - 重なり 0.1 秒の端: `1.7 - 1.6 = 0.0999…` のように、ちょうど 0.1 秒の重なりが浮動小数で欠けていた(Pause の事象検出と TOR)。
      `detection.pause.overlap_tolerance: 1.0e-6` で許容誤差つきで比べる。
    - α の較正: 望ましい事象の D_KL の中央値が 0 のとき `alpha = inf` になっていた → 較正できないときは `alpha` / `score` を出さない
      (警告を出す。0 以下の `alpha` の指定はエラー)。自明なベースライン(`silence` / `always_talk`)を較正から除く
      `metrics.vap_distance.calibration_exclude_baselines: true` を追加(既定 false = 従来どおり全システムで較正)。
    - VAP キャッシュ: ファイルがあれば読むだけで、`infer` をやり直しても古い確率が使われていた → 各 npz に入力音声の SHA-256・
      チェックポイントの SHA-256(と任意の `vap_revision`)・フレーム設定から作る key を記録し、一致しなければ計算し直す
      (`metrics.vap_distance.cache: validate`、既定)。モデル側のキャッシュはタスクごとの階層(`<model>/<task>/`)に。
      0.1.x で書いたキャッシュ(key なし)は初回に計算し直すため、VAP の推論が一度走ります。従来の動作は `cache: trust`。
    - bootstrap の単位: `score-offline` は事象単位、`analyze-pause` はクリップ単位と 2 通りあった → `output.bootstrap.unit: event | clip`
      で選べるように(既定 `event` = 掲載の区間)。`clip` は同じクリップの事象をまとめて引き直す(事象間の相関を考慮)。
- **0.1.0(公開初版、2026-11-05)**
  - 事象の境界を人間側の音声で付け直す設定(`detection.boundaries: audio`)、Smooth TT を話者交替の事象に限る設定
    (`detection.smooth_tt_roles`)、TOR の発話区間をモデル応答の音声から取る設定(`detection.system_activity: audio`)、
    公開した評価セットをクリップ一覧から作り直す `reconstruct --clips` を追加。既定値はいずれも従来どおり。
  - 常時発話のベースラインを Open JTalk の音声ループに、無音チャンネルで ASR を飛ばす(無音区間での誤認識の防止)、TurnNat のビット順の修正。
  - リーダーボードを音声の境界・9 システム(LLM-jp-Live と自明なベースライン 2 本を追加、ベースラインは順位の対象外)で
    採点し直し、95% 区間と「人の判断との検証(2026-11)」を掲載(2026-11-04)。
  - VAP-distance を実験的指標に位置づけ直し、既定で無効に。リーダーボードの順位を TOR(望ましい振る舞いの割合)に変更(2026-10-12)。
- **0.0.1(2026-09、非公開版)** — `reconstruct` → `infer` → `transcribe` → `score-offline` の評価パイプライン、
  ASR バックエンド 3 種(ReazonSpeech NeMo / k2 / ESPnet+WhisperX)、
  TOR と VAP-distance、TurnNat 系スコア、自明なベースライン、Pause のギャップ長別分析、
  人手評価バンドル生成と集計、リーダーボード(6 モデル: J-Moshi / J-Moshi-ext / LLM-jp-Moshi-v1 /
  Gemini Live / GPT-Realtime / Grok Voice)。
  VAP チェックポイントの既定を MIT の `maai-kyoto/vap_jp_kyoto`(20 Hz / 2.5 s)に変更(ビット順の再検証済み)。
  リーダーボードの VAP-distance も同じチェックポイントで再採点(2026-09-28。TOR と事象数は 2026-07-08 版と同一)。
  試聴サンプルは 3 事象 × 2 モデルに絞り、D_KL の表示値は MIT チェックポイントで再計算。

バージョンは `pyproject.toml` の `version` が正です。

## トラブルシュート

| 症状 | 対処 |
|------|------|
| `score-offline` が何も採点しない(`scored 0 clips`) | `corpus.eval_dir` 配下に `<task>/<clip>.json` と `<task>_<model>_asr/text/<clip>.json` の両方があるか確認。片方が無いクリップは黙ってスキップされます。後者は `fdbja transcribe` が書きます |
| `ASR backend '...' is missing a dependency` | バックエンドの dependency group が入っていません。`uv sync --group asr-reazon-whisperx`(NeMo は `asr-nemo`、k2 は `asr-k2`)。グループ同士は排他なので環境を分けてください。0.1.0 の `--extra asr-...` は `--group asr-...` になりました |
| `asr-reazon-whisperx` の import で `numpy.core.multiarray failed to import` | `ctc-segmentation` の wheel が numpy 1.x 向けにビルドされています。`uv pip install cython setuptools` の後、`uv pip install --no-build-isolation --no-cache --reinstall --no-binary ctc-segmentation ctc-segmentation` で手元の numpy に対して再ビルド |
| Blackwell 世代の GPU(sm_120)で torch が動かない / ASR が CPU に落ちる / CUDA エラー | cu128 以上の torch が必要。`uv pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128` を ASR の依存より先に入れる |
| `metrics.vap_distance.vap_realtime_root or $VAP_REALTIME_ROOT must be set` | VAP-Realtime を clone し、`VAP_REALTIME_ROOT=/path/to/VAP-Realtime` を設定。`asset/cpc/` は clone に含まれる。`asset/vap/` には「VAP-distance の準備」の手順で `vap_state_dict_jp_kyoto_20hz_2500msec.pt` を置く |
| Hugging Face から `vap_state_dict_jp_kyoto_20hz_2500msec.pt` が見つからない(404) | 2026-10-01 に `main` から外されました。URL の `main` をリビジョン `fe24ac60d8fcc80463edde97ed90e3ceca5e5b88` に置き換える(「VAP-distance の準備」) |
| VAP チェックポイントを替えたら D_KL の値が変わった | 仕様どおりです。VAP は凍結した計測器で、チェックポイントが違えば値は比較できません。比較する全モデルを同じチェックポイントで採点し直し、`results.json` の `vap_checkpoint` を確認してください |
| α(`exp(-α·D_KL)` のスケール)がモデル追加のたびに変わる | α はモデル集合から自動較正されます。モデルを追加したら全モデルを 1 回の `score-offline` で採点し直してください |
| GPU があるのに torch が CPU で動く / `CUDA driver version is insufficient` | ロックされた torch は CUDA 13.0 版でドライバ 580 以上が必要。「GPU ドライバが古い場合」の手順で入れ替え、`uv run --no-sync` で実行する |
| 入れ替えた torch が元に戻る | `uv run` / `uv sync` はロックファイルに合わせて環境を同期し直す。`uv run --no-sync` か `UV_NO_SYNC=1` |
| `always_talk` が pyopenjtalk を求めて止まる | `uv sync --extra always-talk`、または config で `source_wav` に音声ファイルを指定 |
| `reconstruct` が `unusable speaker labels` と警告する | 転写の `speaker` が `A` / `B` の両方を含んでいない。`transcribe --wav ... --channel 0 1 --speaker A B` で作り直す |
| `infer` が `[<model>] skipped: unknown adapter` と言う | `adapter` の名前を確認。自作のアダプタは `"モジュール:クラス"`、出力を自分で置くなら `offline` |
| `infer` が `failed, no output written` と言う | そのクリップの取得が失敗しています(通信や API のエラー。理由は同じ行の括弧の中)。もう一度 `infer` を実行すると、失敗したクリップだけ取り直します |
| `sample-human-eval` が `webui/ not found` と言う | Web UI はリポジトリ直下の `webui/` を参照します。`git clone` した作業ツリーから(`uv sync` の editable install で)実行してください |
| 商用 API アダプタが接続できない | モデル名・プロトコルは 2026-08 時点のもの。各 API のドキュメントで現行のモデル名を確認し、config の `model` を差し替えてください |

## 謝辞

[Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench)(Lin et al., 2025、arXiv:2503.04721)の評価設計と、
[VAP-Realtime](https://github.com/inokoj/VAP-Realtime) / [MaAI](https://huggingface.co/maai-kyoto)(Inoue et al.、京都大学)の日本語 VAP モデルに基づいています。
