# 変更履歴

`fdbja` のバージョンごとの変更です。バージョンは `pyproject.toml` の `version` が正です。

- **次のリリースに入る変更(main)** — `analyze-profile`: システムごとに表の値を文にした記述を `profile.md` と端末に出す(`--lang en|ja`)。表と CSV の値、列は変えていない。
  `measure`: レポートの末尾に、値を文にした記述を出す(`--lang en|ja`)。表の値と `--json` の出力は変えていない。
  `measure`: 音がある側で音声が検出されなかったとき、原因が音のレベルにあれば警告に書く(レベルがほぼ一定の音は、チャンネルの最も静かな音から決まるしきい値を超えない)。録音品質の出力に、チャンネルごとの `above_threshold_share`(しきい値を超えるフレームの割合)を追加。採点の値は変えていない。
  `self-check`(新規): 時刻の分かっている合成の録音を `measure` で測り、事象の見落としと余分な検出、応答の遅延の誤差が基準に収まるかを確かめる。採点の値は変えていない。
  `transcribe`: `asr.tail_silence_s`(新規、既定は null)。応答の末尾の無音を決まった長さにそろえてから認識器に渡す。末尾の無音の長さだけが違うクリップの書き起こしが同じになる。既定では採点の値は変わらない。
  比較の条件と分母の点検: `leaderboard` は、採点条件が違う掲載値と、一部だけ採点したシステムに順位を付けない(これまでは警告だけ、または警告なし)。`compare-runs` は、採点した事象がシステムの間で違う組に判定を出さず、`--common-clips` は事象の番号と時刻まで照合する(これまでは件数だけ)。`score-offline` は `coverage`(採点したクリップと、主指標を計算できた事象の数)と `pause_response_n` を残し、`--require-complete` を追加。`pause_response_settings` に `frame_rate` と `rel_threshold` を追加。採点の値は変えていない。
  `fdbja review-events` を追加: 事象ごとに、音声、両話者の発話区間、判定とその理由を並べた手元のページを作る。数えなかった候補も理由と一緒に出す。`measure --json` に `excluded`(数えなかった候補と理由)と、ポーズの反応の経過を追加。
  `fdbja contrast-stimuli` / `fdbja contrast` を追加(試作): システムの発話中、同じ位置に何も言わない・相槌・短い訂正・途切れて始まる割り込み・割り込みを置き、
  継続・途切れ・停止と、停止後の再開・発話を、何も言わない条件との差で比べる。既定の採点と順位には影響しない。
  `pause_brief` の説明を訂正: 割り込みと判定しなかった反応のことで、短いとは限らない(ポーズの前から話していた声は、再開後まで続いても割り込みに数えない)。内訳 `brief_from_before` / `brief_after_resume` を追加。採点の値は変えていない。
  CI: macOS(Python 3.12)でもテストを実行する。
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
