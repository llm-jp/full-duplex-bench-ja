# 関連指標・関連ベンチマークとの関係

最終更新: 2026-08-18(2026-11-12 に本リポジトリ側の記述だけを現状に合わせた。他の研究との比較は 2026-08 時点の調査に基づく。4 節は 2026-11-29、5 節は 2026-12-04 に追加)

VAP-distance と同時期に、同じ問題意識の研究が複数出ています。本書は差分と、
比較実験の候補を記録します。

## 1. TurnNat (arXiv:2607.01345, 2026-07-01)

Zhang, Thebaud, Tinchev, Ravichandran, Moro-Velazquez.
*TurnNat: Automatic Evaluation of Turn-Taking Naturalness in Dyadic Spoken
Dialogue.*

### 手法

- 因果的なターンテイキング予測器で **256 クラスの将来音声活動**を推定。
  H = 2 s、ビンは [0,200] / [200,600] / [600,1200] / [1200,2000] ms —
  本リポジトリが使う日本語 VAP チェックポイントと**同一の定式化**。
- VAD で 200 ms 以上の活動区間を取り、各発話の onset / offset の**直前 2 秒**を
  TBU (turn-taking boundary unit) とする。
- TBU 内のフレーム NLL を平均し、対話レベルで
  `m(x) = -[λ·MeanNLL + (1-λ)·TailNLL]`(TailNLL = 上位 K 個の平均)。

### 検証

- Seamless Interaction から 2,251 dyad、20–25 s。
- 摂動 5 種: 遅延応答 (1.2–2.0 s) / 早すぎる割込み (1.2–2.5 s) /
  shift すべき所で hold / hold すべき所で shift / 過剰な相槌。
- 人手評価: 英語母語話者 18 名、150 ペア、3 判定/ペア。
  自然選好率 0.680 ± 0.043、多数決一致 0.780、Krippendorff ordinal α 0.341。
- 最良系 (DualTurn D4, α=8) で matched-pair accuracy 88.0%、C-index 0.676。
- **公開 VAP チェックポイントをスコアラーとして baseline (V0/V1) に含めており、
  fine-tune した自前モデルに負けている。**

### VAP-distance との差分

| 観点 | TurnNat | VAP-distance (本リポジトリ) |
|---|---|---|
| 基盤表現 | 256 クラス VAP (H=2s, 4 ビン) | **同一** |
| スコアの型 | 観測音声の NLL = 学習分布からの絶対的逸脱 | 同一事象での人間応答 vs モデル応答の前向き KL |
| 参照 | 不要 | **同一事象の人間応答が必要**(ペア設計) |
| 単位 | 境界前 2 秒の TBU → 対話レベル (mean + tail) | イベント単位 → ポーズ長で層別化可能 |
| 評価対象 | 自然対話への**人工摂動** | **実 SDM の実応答** |
| 言語 | 英語 (Seamless Interaction) | 日本語 (LLM-jp-Zoom1) |
| 人手検証 | 済 | 聴取実験 1 回(2026-11、対比較。リーダーボードの「人の判断との検証」) |

TurnNat 自身の limitation に「本手法は自然対話の統制された摂動を評価するもので、
実運用の音声対話システムが起こす失敗(ASR 誤り、意味的誤解、韻律不整合、
システム側レイテンシ)は網羅しない」とある。**実 SDM 出力上での妥当性検証**が
本リポジトリの取りうる差分。

### 比較実験の候補

1. `metrics/turnnat.py` を同じ日本語クリップに適用し、VAP-distance と併記する。
   - 先に **クラス符号の bit 順をチェックポイントと突き合わせる**こと
     (`pattern_to_class` の docstring 参照)。ずれても NLL は一見もっともらしい
     値になるため、既知の刺激で argmax クラスを確認する。
2. TurnNat の摂動 5 種を日本語クリップに実装し、両指標の matched-pair accuracy を
   比較する(TurnNat の検証方法での比較)。
3. 人手評価と両指標の相関を取る(実システムの応答での比較)。
   TurnNat は人手評価を「ベンチマークの妥当性確認」に使い、スコアの較正には
   使っていない。
4. 素の VAP チェックポイントが弱いスコアラーだという彼らの結果を踏まえ、
   fine-tune 版との差も見ておく。

## 2. M3-DuplexBench (arXiv:2607.29125, NTT, 2026-07-31)

Ryo Fukuda et al. *M3-DuplexBench: A Multi-Turn, Multilingual, Multidomain
Benchmark for Full-Duplex Spoken Dialogue Models.*

英語 + **日本語**の full-duplex ベンチマーク。事象タイプ (turn shift / long pause
/ backchannel / barge-in) と TOR の採用が本リポジトリと重なる。

| | M3-DuplexBench | Full-Duplex-Bench-JA |
|---|---|---|
| 日本語コーパス | MagicData 約 10 時間 | LLM-jp-Zoom1 934 時間 |
| 日本語事象数 (chat) | SHIFT 2,153 / PAUSE 1,857 / BC 1,093 / BARGE_IN 785 | pause 240 / smooth_tt 197(bc は未採点) |
| 評価モデル | J-Moshi, LLM-jp-Moshi の 2 つ | 実システム 7 つ(商用 API の GPT-Realtime / Gemini Live / Grok Voice を含む)と自明なベースライン 2 つ |
| TOR の定義 | 窓の 0.4 秒前以降に発話開始で takeover(音響オンセット基準) | ASR 転写ベース |
| 連続指標 | なし | VAP-distance |
| 内容評価 | あり (LLM-as-a-Judge: relevance / consistency / QA acc) | なし |
| 文脈条件 | None / User / Full の 3 条件(teacher-forced) | 単発事象 |

重複は「事象分類 + TOR + J-Moshi / LLM-jp-Moshi」まで。日本語で商用 API のモデルを
評価している点が本リポジトリの差分で(2026-08 時点の調査)、content 指標と多ターン文脈は
M3-DuplexBench にあって本リポジトリにはない。

**TOR の定義が両者で異なる**(音響オンセット基準 vs ASR 転写基準)ため数値の
直接比較はできない。同じモデルで TOR が食い違う場合は、まず定義の違いによるものかを確認する必要がある。

## 3. その他(2026 年の周辺動向)

- Full-Duplex-Bench v1.5 (ICASSP 2026) — overlap handling。
- Full-Duplex-Bench v2 (arXiv:2510.07838, ACL 2026) — 自動 examiner による多ターン
  評価。turn-taking fluency + 指示追従 + タスク遂行。
- Full-Duplex-Bench v3 (arXiv:2604.04847) — 実人間音声の非流暢性 + 連鎖 API 呼び出し。
- ICASSP 2026 HumDial Challenge 総括 (arXiv:2604.21406) — HumDial-FDBench。
- Instruct-FD (arXiv:2607.20460) — ターンテイキングの**指示追従**。最高でも
  adherence 64.4%。
- full-duplex 対話システムのサーベイ (arXiv:2606.19453)。
- TACT (arXiv:2609.27372) — 人間の交替時刻の分布に基づく、意図で条件づけたターンテイキングの採点(英語)。
  人手評価との照合を含む。2026-08 の調査より後に出たため、上の比較には入っていない。

## 4. 取得を繰り返したときの違いと、区間の扱い(2026-11-29 に各論文の本文で確認)

確率的に応答するシステムは、同じ入力でも取得するたびに応答が変わります。
値に付ける区間がこの違いを含むかどうかは、ベンチマークによって異なります。本文で確認できた 4 本の扱いは次のとおりです。

| 研究 | 同じ入力に対する取得 | 区間 |
|-----|------------------|-----|
| TACT (arXiv:2609.27372) | 各エピソードを 3 回実行し、得点が中央の回を残す | 総合得点に BCa bootstrap(10,000 回) |
| People Making Conversation (arXiv:2610.12802) | 各評価点(ポーズや話し終わりなど、応答を評価する位置)の最初の応答を採点する。2 回目の応答は公開するが報告しない | 会話を単位とする bootstrap(2,000 回)の 95 % 区間 |
| HiPLEX (arXiv:2610.07727) | 学習の seed 3 つで学習し直した結果の平均と標準偏差を、別の表で示す | クリップを単位とする対応つき bootstrap(10,000 回、percentile)。区間は評価クリップの標本の不確かさであり、独立な学習の間の違いではないと明記 |
| TurnNat (arXiv:2607.01345) | 応答を繰り返し取得する手順の記述は見当たらない | 聴取の一致率に Wilson の区間、評定の差に参加者を単位とする対応つき bootstrap |

- この 4 本では、確認した範囲で、取得を繰り返したときの違いとクリップの違いを 1 つの区間に入れているものは見当たりませんでした。
  「同等」と言うためのルールを置いているものも見当たりませんでした。
- 本リポジトリの `fdbja compare-runs` は、同じ事象を持つ取得が 2 回以上あるときに、取得とクリップの両方を標本とみなした区間を出し、
  差あり・同等・判定できないの 3 通りに分けます(README の「取得を繰り返してシステムを比べる」)。
  報告するときに書く項目は [reporting.md](reporting.md) にまとめています。
- 区間が何の違いを表すかを本文に書く、という HiPLEX の書き方は、報告の項目の一覧でも採っています。

## 5. 応答の時間軸の作り方(2026-12-04 に公開コードと本文で確認)

ストリーミングで届く応答の音声を時間軸のどこに置くかで、応答までの時間と、割り込まれたあとに残る発話の長さが変わります。
本リポジトリのルールは README の「[応答の時間軸](../README.md#応答の時間軸timeline)」にあります。
ここでは、ほかのベンチマークの公開コードと本文、API の文書が同じ点をどう扱っているかを記録します。
読んだのは下の表の範囲だけです。リポジトリは 2026-12-04 時点の既定のブランチです。

### 商用 API を WebSocket でつなぐ実装

| 対象 | 音声の置き方 | 割り込みの通知が届いたとき |
|-----|------------|----------------------|
| Full-Duplex-Bench v1 / v1.5 の Gemini Live 用スクリプト | クライアントの時計に合わせて置く | 待ち行列を空にする |
| Full-Duplex-Bench v1 / v1.5 の Nova Sonic 用スクリプト | 書き出し位置を経過時間に合わせ、足りない分を無音で埋める | 書き出していない音声を捨てる |
| FLEXI (arXiv:2509.22243) の Gemini Live 用スクリプト | 再生の時刻に合わせて置き、間を無音で埋める | 再生の待ち行列を空にする |
| People Making Conversation (arXiv:2610.12802) | 到着した時刻か、先に届いた音声の再生が終わる時刻の、遅いほうから始める。本文は応答までの時間を「再生の時計」で測ると書く | 待ち行列を空にする |
| τ-Voice (arXiv:2603.13686) | 対話を 200 ms の単位に区切り、単位ごとに音声を受け渡す。余った音声はバッファに持ち越す | バッファを空にし、応答を打ち切る |

- 読んだ 5 つの実装は、どれも届いた時刻をもとに音声を置き、割り込みのあとは再生していない音声を残しません。
  本リポジトリの `timeline: playout` と同じ考え方です。
- API の文書も、クライアントの再生を基準にしています。OpenAI の Realtime API の手引きは、WebSocket では再生と打ち切りをクライアントが管理し、
  割り込まれたら再生を止めて、再生した長さを `conversation.item.truncate` で送ると書いています(WebRTC と SIP ではサーバが未再生の音声を自動で打ち切る)。
  Gemini Live API の手引きは、割り込みを検出すると生成中の応答を取り消して捨てると書き、サンプルコードの注釈で、再生を止めて待ち行列を空にするよう促しています。
- 実時間より速く届いた音声を時刻 0 から詰めて置く実装は、読んだ範囲には見当たりませんでした。

### 受信した順につなぐ実装

| 対象 | 音声の置き方 | 補足 |
|-----|------------|-----|
| Full-Duplex-Bench v1 / v1.5 の Moshi 用スクリプト | 最初に 1 フレーム(80 ms)の無音を置き、受信した音声を順につなぐ | 入力は 1 フレームごとに実時間の間隔で送る。割り込みの処理は無い |
| FD-Bench (arXiv:2507.19040) の Moshi 用クライアント | 受信した音声を順につなぐ | |
| Full-Duplex-Bench v1 / v1.5 の GPT-Realtime 用スクリプト | WebRTC で届く音声を順に書き出す | 応答の開始位置を計算する処理はあるが、書き出しには使っていない |

- Moshi 型のモデルは 1 フレームの入力に 1 フレームの出力を返します。入力を実時間の間隔で送るかぎり、つないだ音声の位置は実時間とほぼ一致し、
  差は最初の音声が届くまでの待ち時間だけです。本リポジトリの `moshi_ws` の `timeline: legacy` はこの作り方に当たります(最初の 1 フレームの無音は置きません)。
- `timeline: playout` は、最初の音声が届くまでの待ち時間を無音として残します。この分だけ、同じ応答でも値が変わります
  (README の「既知の限界」)。違うルールの値を横に並べないでください([reporting.md](reporting.md))。

### 通信の遅れの扱い

- Full-Duplex-Bench v3 (arXiv:2604.04847) は、エージェントの音声を届いた時刻の位置に書き込みます。本文の限界の節は、
  商用モデルの応答までの時間に通信の遅れとサーバ側の負荷が含まれると書いています。
- TurnBench (arXiv:2608.25218) は、モデルの出力を録音して入力とサンプル単位でそろえます。本文は、full-duplex のモデルの応答までの時間に、
  応答の生成時間と(Gemini では)通信の遅れが含まれると書いています。
- IETF の個人提出のドラフト draft-nygate-ippm-mrl-00 (2026-09-07) は、音声対話システムの応答までの時間を発信側の端点で測る指標を定義し、
  パケットの到着で測る値と、ジッタ吸収バッファの後ろで測る値の両方を報告するよう求めています。
- 本リポジトリも同じ立場です。時刻はクライアントの時計で、商用 API の応答の位置には通信の遅れが含まれます。
  取得した日と場所によって値が変わるので、取得した日は必ず報告に書きます([reporting.md](reporting.md))。

### 確認していないもの

- Full-Duplex-Bench v1 (arXiv:2503.04721)、FD-Bench、FLEXI、TACT (arXiv:2609.27372) の本文には、時間軸の作り方の記述が見当たりませんでした。
  上の表は公開コードを読んだ結果です。TACT は公開コードを確認できていません。
- Full-Duplex-Bench v2 (arXiv:2510.07838) は WebRTC の音声を録音する構成ですが、コードの注釈を読んだだけで、置き方の細部は確認していません。
- 同じ応答を 2 つの時間軸で採点し、両方の値を並べて公開しているベンチマークは、読んだ範囲には見当たりませんでした。

出典(コード): [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench)(`v1_v1.5/model_inference/`、`v3/`)、
[FLEXI](https://github.com/ChristineCHEN274/FLEXI)、[FD-Bench](https://github.com/pengyizhou/FD-Bench)、
[people-conversation-bench](https://github.com/People-Make-Things/people-conversation-bench)(`bench/rollout.py`)。
出典(文書): [Realtime conversations](https://developers.openai.com/api/docs/guides/realtime-conversations)、
[Live API capabilities](https://ai.google.dev/gemini-api/docs/live-guide)、
[draft-nygate-ippm-mrl-00](https://datatracker.ietf.org/doc/draft-nygate-ippm-mrl/)。
