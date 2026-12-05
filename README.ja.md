# chemotype / `scaf` 利用ガイド

`scaf` は、数千件の参照化合物を骨格が近いグループにまとめ、数千万〜10 億件の外部カタログから
各グループに該当する化合物とその採用理由を抽出するバッチ CLI です。設計書「化合物の骨格
クラスタリング・類似検索 設計書 v1.0」の実装です。

AI エージェントやプログラムから使う前提で作られています。

- 標準出力は 1 行の JSON オブジェクト 1 個だけです（`ok` を見れば成否が分かります）。
- 進捗は標準エラーに JSON Lines で出ます（`scaf --quiet <コマンド>` で止められます）。
- 対話はありません。`--force` を付けない限り既存の出力を上書きしません。`--force` が削除するのは、
  scaf 自身が作ったと確認でき、かつ scaf が作っていないファイルをどの階層にも含まない
  ディレクトリだけです（公開済みなら manifest に載っているものだけ、中断中なら scaf 自身の
  一時ファイルも可）。`export --force` はジャーナルを使って置き換え、どの時点で失敗・中断しても
  以前のエクスポートが残るか、次のエクスポート実行時にそこへ戻されます。
- 成果物と中断中の実行には保存形式の版が記録されます。別の版の scaf が作ったものは再利用せず
  拒否します（公開済みは `INDEX_CORRUPT`、中断中は `OUTPUT_EXISTS`）。`--force` で作り直してください。
- 入力ファイルは計画時点のスナップショットとして扱います。計画中や処理中に書き換えられると
  `CHECKSUM_CHANGED` で停止し、何も公開しません。元に戻して同じコマンドを再実行すれば、
  検証済みのチャンクから再開します。
- 中断した `build` / `search` / `scan` は、同じコマンドを再実行すれば続きから再開します。
- 同じ入力・同じ設定なら、出力テーブルはバイト単位で同じになります。

英語の詳細は [README.md](README.md)、エージェント向けの操作契約は [AGENTS.md](AGENTS.md)、
機械可読の仕様は `scaf describe` を参照してください。

## はじめに（Docker）

```sh
docker build -t chemotype .                      # CPU 版
docker build -t chemotype:gpu --build-arg VARIANT=gpu .   # GPU 版

cd examples
alias scaf='docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/data chemotype'

scaf doctor                                      # 環境診断と自己テスト
scaf cluster --seeds seeds.tsv --out queries     # 参照化合物をグループ化
scaf build   --catalog catalog.json --out index  # 外部カタログの索引を作る（1 回）
scaf search  --queries queries --index index --config run.yml --out run
scaf export  --run run --level groups --out counts            # 件数だけ先に確認
scaf export  --run run --level compounds --format tsv --out hits
```

新しいマシンでは最初に `scaf doctor` を実行してください。RDKit などの版、CPU カーネルの種類、
見えている GPU とその使用状況を表示し、設計書の例題（トルエン）を端から端まで実行します。
GPU が使える場合は GPU でも実行し、CPU の結果とバイト単位で一致することを確認します。

## 2 つの使い方

| 場面 | コマンドの流れ |
|---|---|
| 同じ外部カタログを繰り返し検索する | `cluster` → `build`（1 回）→ `search`（参照セットごと）→ `export` |
| 外部ファイルを 1 回だけ検索する | `cluster` → `scan` → `export` |

`search` と `scan` は同じ形式の run ディレクトリを作り、同じ結果を返します。

## 入力

| 対象 | 形式 | 列 |
|---|---|---|
| 参照化合物（`--seeds`） | ヘッダー付き TSV または Parquet | `seed_id`（空でなく一意）、`smiles` |
| 外部化合物 | ヘッダー付き TSV（`.gz` 可）または Parquet。`catalog.json` に列挙 | `source_id`、`vendor_id`（重複可）、`smiles` |

TSV は UTF-8・タブ区切り・1 行 1 レコードで、引用符によるエスケープはありません。

```json
{"files": [{"path": "vendorA.tsv.gz", "source_id": "vendorA"}, {"path": "vendorB.parquet"}],
 "columns": {"vendor_id": "catalog_number", "smiles": "SMILES"}}
```

パスは `catalog.json` からの相対パスです。ファイルの並び順が `row_id` を決めます。
`scaf init --out DIR` で `chem.yml` / `run.yml` / `catalog.json` の雛形を作れます。

## 設定

- クラスタ閾値の既定は `"0.65"`、検索閾値の既定は `"0.75"` です。
- YAML では閾値を**引用符付きの文字列**で書きます（`search_threshold: "0.75"`）。
  値を厳密に扱うため、引用符なしの小数は拒否されます。
- コマンドラインで上書きできます: `--threshold 0.75`、`--edit-rules AROM_CH_N_1`（無効は `none`）。
- 編集規則 `AROM_CH_N_1` は、6 員芳香環の芳香族 CH と N を 1 か所だけ置き換えた骨格を
  採用します（ベンゼン⇔ピリジン）。`[nH]` と 2 か所の置換は対象外です。

## 結果の読み方

`run/group_hits.parquet` は（グループ, 外部骨格）ごとに 1 行です。

| 列 | 意味 |
|---|---|
| `group_id` | `G0001` など。その `queries/` に対してだけ有効 |
| `kind`, `target_key` | `RING` と正準 Murcko 骨格、または `ACYCLIC` と正準親分子 |
| `score_num` / `score_den` | グループ内で最良の参照との Tanimoto。**約分していない**整数 |
| `best_reference_key` | 最大値を与えた参照骨格（同点は最小のキー） |
| `reasons` / `reason_names` | ビット和: `IDENTITY`=1、`SIMILARITY`=2、`ONE_EDIT`=4 |
| `member_count` | その骨格を持つ外部入力行の数 |

- スコアはグループの中心ではなく**全構成員との最大値**です。編集規則だけで採用された場合は、
  閾値未満の最大値も記録されます。
- 1 つの外部行が複数のグループに入ることがあります。
- 件数の単位は外部入力行です。同じ ID や SMILES が複数行にあれば別々に数えます。
- 全化合物を書き出す前に、`export --level groups` で件数だけ取得できます。件数の上限はありません。
- 検索対象にならなかった行は `rejected/` にあり、理由は `EMPTY` / `PARSE_ERROR` /
  `SANITIZE_ERROR` / `OUT_OF_SCOPE`（炭素を含む成分なし）/ `COMPUTE_ERROR` のいずれかです。

## 検索エンジンと GPU

`scaf search --engine` で選びます。どのエンジンも出力テーブルはバイト単位で同じです。

| エンジン | 内容 |
|---|---|
| `cpu`（既定） | C で書いた AND+popcount カーネル（AVX-512 / AVX2 / POPCNT を実行時に選択） |
| `gpu` | CuPy / CUDA。デバイスごとに 1 プロセス |
| `auto` | 両方の所要時間を見積もって速い方を選ぶ。空いている GPU が無ければ CPU |
| `reference` | 全ペアを素朴に計算する正解器（少量データの確認用） |

GPU の選び方:

- `--gpu-devices auto`（既定）は、**空いている** GPU を `--gpu-count` 台（既定 1）使います。
  空きが無ければ `GPU_UNAVAILABLE` で止まります（`--engine auto` の場合は CPU で実行します）。
  「空き」は、計算プロセスが無く、メモリ使用が 1 GiB 以下で、演算中でないことです。
  コンテナ内では他コンテナのプロセスが NVML から見えないため、メモリと使用率だけで判定します
  （約 400 MiB 未満しか使わず、その瞬間に演算していない他ジョブは検出できません）。
- `--gpu-devices 0,1` のように明示した場合は、そのまま使います。
- 番号は、そのプロセスから見える GPU の中での順番です（Docker なら `--gpus '"device=6,7"'`、
  それ以外は `CUDA_VISIBLE_DEVICES`）。`scaf doctor` で一覧と使用状況を確認できます。

```sh
docker run --rm --gpus '"device=6,7"' --user "$(id -u):$(id -g)" -v "$PWD":/data \
  chemotype:gpu search --queries queries --index index --engine gpu --gpu-count 2 --out run
```

GPU が有利かどうかはマシン次第です。AVX-512 のコアが多いホストでは CPU 版が GPU 1〜2 台と
同等の速さになります。迷ったら `--engine auto` を使ってください。

## 実測値

測定環境: 2 × 32 コア / 128 スレッド（AVX-512）、NVIDIA RTX PRO 6000 Blackwell。
生成分子を使用。スクリプトは `benchmarks/` にあります。

**設計規模の検索**（骨格 6,000 万 × 参照 1,109 骨格 = 665 億ペア、合成索引、各 30 回、
起動と結果書き込みを含む CLI 全体の時間）

| エンジン | p50 | p95 |
|---|---|---|
| cpu（128 ワーカー） | 3.37 秒 | 3.46 秒 |
| gpu 1 台 | 5.91 秒 | 6.23 秒 |
| gpu 2 台 | 4.61 秒 | 4.72 秒 |

設計書の仮目標は p95 60 秒です。

**1 億行の通し実行**（TSV 16 ファイル、参照 2,370 骨格、各 1 回）

| 工程 | 時間 | 速度 | 備考 |
|---|---|---|---|
| `build` | 494 秒 | 毎秒 20.7 万行 | 索引 1.6 GB、一時ディスク 3.2 GB、最大メモリ 178 MB（主）/ 437 MB（ワーカー） |
| `search`（cpu / gpu） | 1.3 秒 / 3.1 秒 | | 24,610 ヒット、出力は一致 |
| `scan` | 482 秒 | 毎秒 21.2 万行 | `search` と同じ結果 |
| `export`（全化合物） | 135 秒 | 毎秒 82.6 万行 | 1.12 億行、Parquet 886 MB |

`build` と `scan` の速度は RDKit の処理（1 コアあたり毎秒約 2,900 分子）で決まります。

**FPSim2 0.7.5 との比較**（32 万骨格 × 2,348 クエリ、閾値 0.75、1 スレッド、ヒット数は
どちらも 22,617）: scaf 2.5 秒、FPSim2 14.5 秒。

## エラーコード

| コード | 終了 | 主な原因と対処 |
|---|---|---|
| `USAGE` | 2 | 引数の誤り → `scaf describe` |
| `INPUT_INVALID` | 3 | 列が無い、`seed_id` が空・重複、空や破損したファイル |
| `CONFIG_INVALID` | 4 | 未知のキー、引用符なしの閾値、未知の編集規則 |
| `CONFIG_MISMATCH` | 5 | queries と index の化学設定や RDKit 版が違う → どちらかを作り直す |
| `CHECKSUM_CHANGED` | 6 | 処理中または中断後に入力が変わった → 元に戻して再実行（再開します）か `--force` |
| `INDEX_CORRUPT` | 7 | 未公開または破損 → 作成コマンドを再実行、`scaf verify --deep` |
| `NO_VALID_REFERENCES` | 8 | 有効な参照が 0 件 |
| `OUTPUT_EXISTS` | 9 | 出力先が使用中 → 別のパスか `--force` |
| `NOT_FOUND` | 10 | パスやグループ ID が無い |
| `GPU_UNAVAILABLE` | 11 | GPU が無い・見えない・全て使用中 → `--engine cpu` か `auto` |
| `VERIFY_FAILED` | 12 | 整合性チェックの失敗 |
| `IO_ERROR` | 13 | ディスク満杯・権限不足など → 原因を直して再実行（再開します） |
| `SELFTEST_FAILED` | 14 | `scaf doctor` の例題が期待どおりでない |
| `CHEMISTRY_BROKEN` | 15 | このマシンの RDKit が組み込みの化学チェックに失敗（何も処理しません）→ Docker イメージか別の RDKit ビルドを使う |
| `INTERNAL` | 70 | バグ（標準エラーにトレースバック） |
| `INTERRUPTED` | 130 | Ctrl-C / SIGTERM → 再実行（再開します） |

## この実装が判定していること・していないこと

- 立体・同位体・原子マップは無視し、形式電荷は保持します。互変異性体の正規化と中和は行いません。
- 判定は Murcko 骨格で行います。側鎖は無視されますが、側鎖に環が加わると骨格が変わります。
  「コア X を含む全化合物」は部分構造検索であり、このツールの対象外です。
- 閾値 0.65 / 0.75 は設計書の検証開始値です。既知系列での適合率・再現率による評価は
  実データが必要なため、このリポジトリでは行っていません。
- scan は CPU のみです。GPU は索引検索（`search`）で使えます。
