# chemotype

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![RDKit 2026.09.3](https://img.shields.io/badge/RDKit-2026.09.3-green.svg)

[English](README.md) | 日本語

**`scaf`** は、参照化合物を骨格でグループにまとめ、大規模な外部カタログから各グループの
骨格に該当する化合物を、該当した理由とともにすべて抽出するツールです。

数千件の参照構造（SMILES）と、数千万件以上の列挙済み 2D 構造からなる外部カタログを与えると、
`scaf` は参照を Murcko 骨格の類似度でクラスタリングし、グループごとに、骨格がグループ内の
参照と同一のもの、Tanimoto 類似度が閾値以上のもの、許可された原子置換 1 か所で一致するものを
すべて返します。各ヒットには採用理由と厳密なスコアが付きます。

`scaf` はスクリプト・パイプライン・AI エージェントから実行することを前提としたバッチ CLI です。
標準出力は JSON オブジェクト 1 個、エラーコードは固定、対話なし、中断しても再開でき、結果は
決定的です。

## 特徴

- **参照化合物の骨格グループ化** — Murcko 骨格（Morgan 半径 2・2048 ビット）に対する
  決定的な Butina クラスタリング。
- **理由の分かるヒット** — 採用された骨格には `IDENTITY` / `SIMILARITY` / `ONE_EDIT`
  （ベンゼン ⇔ ピリジン）のラベルが付き、Tanimoto スコアは約分しない整数の分数で、
  その値を与えた参照骨格とともに記録されます。
- **大規模カタログ向け** — 永続的な骨格索引を 1 回作って繰り返し検索するか、生ファイルを
  1 パスで走査するかを選べます。1 億行で実測しています（[性能](#性能)）。
- **出力が一致する CPU / GPU エンジン** — ネイティブ C カーネル（AVX-512 / AVX2 / POPCNT を
  実行時に選択）または CuPy 経由の CUDA。どのエンジンも出力テーブルはバイト単位で同一です。
- **自動実行に安全** — 結果とエラーは機械可読、`--force` は scaf 以外のファイルを決して
  消さない、中断した実行は再開できる、入力はチェックサムで検証、結果はバイト単位で再現可能。
  `scaf doctor` がインストールを端から端まで自己診断します。
- **Docker イメージ**（CPU 版・GPU 版、非特権ユーザーで実行）。

## 目次

- [インストール](#インストール)
- [クイックスタート](#クイックスタート)
- [使い方](#使い方)
- [仕組み](#仕組み)
- [判定していること・していないこと](#判定していることしていないこと)
- [性能](#性能)
- [開発](#開発)
- [コントリビュート](#コントリビュート) · [ライセンス](#ライセンス)

## インストール

### Docker（推奨）

```sh
git clone https://github.com/ytworks/chemotype.git
cd chemotype
docker build -t chemotype .                                # CPU 版
docker build -t chemotype:gpu --build-arg VARIANT=gpu .    # GPU 版（CuPy、CUDA 12）
```

GPU 版には、CUDA 12 に対応した NVIDIA ドライバと
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
（`docker run --gpus ...`）が必要です。CUDA ランタイム自体は CuPy の wheel に含まれます。

### pip

Python 3.11 以上（固定している版の RDKit には 3.10 用の wheel がありません）:

```sh
git clone https://github.com/ytworks/chemotype.git
cd chemotype
pip install .           # CPU 版
pip install ".[gpu]"    # GPU エンジン用に CuPy も入れる（CUDA 12）
```

コマンド `scaf` と `chemotype`（同じ CLI）が入ります。RDKit の版は固定しています
（`rdkit==2026.9.3`）。RDKit の版は化学設定のダイジェストの一部で、異なる版で作った
queries と index は組み合わせられません。

C コンパイラがあればネイティブ CPU カーネルがビルドされます。無くてもインストールは成功し、
遅い NumPy カーネルで動きます。どちらが有効かは `scaf doctor` で分かります。

### 対応プラットフォーム

- **Linux x86-64**: 動作確認済み（Docker イメージ、および Python 3.11・3.12・3.13 での
  `pip install .`）。
- **macOS**: 未確認。骨格の抽出には RDKit の `MurckoDecompose`（固定版 RDKit の macOS arm64
  向け wheel で失敗することがレビューで報告された）を使っていません。また、分子を読む
  コマンドはすべて最初に化学処理の自己チェックを行い、誤った結果や空の結果を出す代わりに
  `CHEMISTRY_BROKEN` で停止します。
- **Windows**: 非対応（CLI が Unix 専用の `resource` モジュールを使うため）。Docker か WSL を
  使ってください。

### 動作確認

```sh
scaf doctor
```

各ライブラリの版、CPU カーネルの種類、見えている GPU とその使用状況を表示し、組み込みの
例題を端から端まで実行します。GPU が使える場合は GPU でも実行し、CPU と結果がバイト単位で
一致することを確認します。新しいマシンでは最初に実行してください。

## クイックスタート

[`examples/`](examples) に小さなデータセットがあります。参照はトルエン、外部はフェノール・
エチルベンゼン・ピリジン・シクロヘキサン、検索閾値 0.75、ベンゼン ⇔ ピリジンの編集規則を
有効にしています。

```sh
cd examples
alias scaf='docker run --rm --user "$(id -u):$(id -g)" -v "$PWD":/data chemotype'

scaf cluster --seeds seeds.tsv --out queries                     # 参照をグループ化
scaf build   --catalog catalog.json --out index                  # 外部カタログの索引を作る
scaf search  --queries queries --index index --config run.yml --out run
scaf export  --run run --level groups --out counts               # まず件数を確認
scaf export  --run run --level compounds --format tsv --out hits
cat hits/G0001.tsv
```

（`--user` を付けると、マウントしたディレクトリに書かれるファイルの所有者が自分になります。
pip でインストールした場合は alias は不要です。）

`hits/G0001.tsv`（列は抜粋）:

| vendor_id | original_smiles | target_key | reason_names | score_num / score_den |
|---|---|---|---|---|
| C01 | `Oc1ccccc1` | `c1ccccc1` | IDENTITY+SIMILARITY | 3 / 3 |
| C02 | `CCc1ccccc1` | `c1ccccc1` | IDENTITY+SIMILARITY | 3 / 3 |
| C03 | `c1ccncc1` | `c1ccncc1` | ONE_EDIT | 3 / 9 |

フェノールとエチルベンゼンはトルエンと同じ骨格（ベンゼン）です。ピリジンはベンゼンとの
フィンガープリント類似度が 1/3 しかないため、編集規則だけで採用されています。
シクロヘキサンは該当しません。

どのコマンドも標準出力に JSON オブジェクトを 1 個だけ出します。例:

```json
{"ok": true, "command": "export", "level": "groups", "groups": 1, "compound_rows": 3,
 "group_counts": [{"group_id": "G0001", "scaffold_count": 2, "compound_count": 3}], ...}
```

## 使い方

### 入力

| 対象 | 形式 | 列 |
|---|---|---|
| 参照化合物（`--seeds`） | ヘッダー付き TSV、または Parquet | `seed_id`（空でなく一意）、`smiles` |
| 外部化合物 | ヘッダー付き TSV（`.gz` 可）、または Parquet。`catalog.json` に列挙 | `source_id`、`vendor_id`（重複可）、`smiles` |

TSV は UTF-8・タブ区切り・1 行 1 レコードで、引用符によるエスケープはありません。
ダブルクォートはそのまま読み書きします。タブや改行を含む値の出力には Parquet を使ってください。
外部ファイルは `catalog.json` に列挙します。パスは `catalog.json` からの相対パスで、
ファイルの並び順が `row_id` を決めます。ファイルごとに `source_id` を定数で指定でき、
`columns` で列名を対応付けられます。

```json
{"files": [{"path": "vendorA.tsv.gz", "source_id": "vendorA"}, {"path": "vendorB.parquet"}],
 "columns": {"vendor_id": "catalog_number", "smiles": "SMILES"}}
```

`scaf init --out DIR` で `chem.yml` / `run.yml` / `catalog.json` の雛形を作れます。

### 2 つの流れ

| 場面 | コマンド |
|---|---|
| 同じ外部カタログを繰り返し検索する | `cluster` → `build`（1 回）→ `search`（参照セットごと）→ `export` |
| 外部ファイルを 1 回だけ検索する | `cluster` → `scan` → `export` |

`search` と `scan` は同じ形式の run ディレクトリを作り、同じ結果を返します。

### コマンド

| コマンド | 内容 |
|---|---|
| `scaf doctor` | インストールの診断: 版、CPU カーネル、GPU と使用状況、組み込み例題 |
| `scaf cluster` | 参照化合物 → 骨格グループ（`queries/`） |
| `scaf build` | 外部カタログ → 永続的な骨格索引（`index/`） |
| `scaf search` | queries で索引を検索（`run/`）。`--engine cpu \| gpu \| auto \| reference` |
| `scaf scan` | 索引を作らずに外部ファイルを 1 回検索（`run/`） |
| `scaf export` | `--level groups`（件数）/ `scaffolds`（ヒット骨格）/ `compounds`（該当する全行）を Parquet か TSV で出力 |
| `scaf verify` | scaf が作ったディレクトリの整合性チェック（`--deep` でファイルのハッシュも再計算） |
| `scaf inspect` | データを読まずに、ディレクトリの中身と中断した実行の進み具合を表示 |
| `scaf init` | 設定ファイルの雛形 |
| `scaf describe` | 全コマンド・オプション・設定キー・テーブル・エラーコードの機械可読な仕様 |

グローバルオプションはコマンド名の前に置きます: `scaf --quiet search ...`（標準エラーの進捗を
止める）、`scaf --pretty ...`（JSON を整形）。全オプションは `scaf describe` で確認できます。

### 設定

| 設定 | 場所 | 既定値 |
|---|---|---|
| クラスタ閾値 | `chem.yml`: `cluster_threshold` | `"0.65"` |
| 検索閾値 | `run.yml`: `search_threshold`、または `--threshold 0.75` | `"0.75"` |
| 編集規則 | `run.yml`: `edit_rules`、または `--edit-rules AROM_CH_N_1` / `none` | なし |

閾値は厳密な 10 進数として扱います。YAML では**引用符で囲んで**書いてください
（`search_threshold: "0.75"`）。引用符なしの小数は拒否されます。比較はすべて整数演算で行います。

### 結果

`run/group_hits.parquet` は（グループ, 外部骨格）ごとに 1 行です。

| 列 | 意味 |
|---|---|
| `group_id` | `G0001` など（その `queries/` に対してだけ有効） |
| `kind`, `target_key` | `RING` と正準 Murcko 骨格、または `ACYCLIC` と正準親分子 |
| `score_num` / `score_den` | グループ内で最良の参照との Tanimoto。約分していない整数 |
| `best_reference_key` | その最大値を与えた参照骨格（同点は最小のキー） |
| `reasons` / `reason_names` | ビット和: `IDENTITY`=1、`SIMILARITY`=2、`ONE_EDIT`=4 |
| `member_count` | その骨格を持つ外部入力行の数 |

- スコアはグループの中心だけでなく**全参照**に対する最大値です。編集規則だけで採用された
  場合も、閾値未満の値をそのまま記録します。
- 1 つの外部行が複数のグループに入ることがあります。件数の単位は外部入力行で、同じ
  vendor id や SMILES が複数行にあれば別々に数えます。
- `export --level compounds` はグループごとに 1 ファイル（`G0001.parquet`。`--part-rows` を
  超えると `G0001.part-NNNNN.parquet` に分割）を書きます。列は `group_id, row_id, source_id,
  vendor_id, original_smiles, kind, target_key, reasons, reason_names, score_num,
  score_den, best_reference_key` です。
- 全件を書き出す前に件数を確認してください。`export --level groups` は SMILES を読みません。
  行数の暗黙の上限はどこにもありません。
- `best_reference_key` から参照化合物へは `queries/query_members.parquet`
  （`reference_key` → `seed_id`）で戻れます。各編集がどの参照から出発したかは
  `run/edit_evidence.parquet` にあります。
- 検索できなかった行は `rejected/` にあり、`error` は `EMPTY` / `PARSE_ERROR` /
  `SANITIZE_ERROR` / `OUT_OF_SCOPE`（炭素を含む成分なし）/ `COMPUTE_ERROR` のいずれかです。

### 検索エンジンと GPU

| エンジン | 内容 |
|---|---|
| `cpu`（既定） | ネイティブの AND + popcount カーネルを `--workers` 個のプロセスで実行 |
| `gpu` | CuPy / CUDA。デバイスごとに 1 プロセス |
| `auto` | 両方の所要時間を見積もって速い方を選ぶ。空いている GPU が無ければ `cpu` |
| `reference` | 全ペアを素朴に計算する正解器（少量データの確認用） |

どのエンジンも出力テーブルはバイト単位で同じで、結果の JSON に使ったエンジンが記録されます。
`scan` は CPU で動きます。

- `--gpu-devices auto`（既定）は**空いている** GPU を `--gpu-count` 台（既定 1）使います。
  「空き」とは、計算プロセスが無く、メモリ使用が 1 GiB 以下で、演算中でないことです。
  空きが無ければ `--engine gpu` は `GPU_UNAVAILABLE` で止まり、`--engine auto` は CPU で
  実行します。コンテナ内では他のコンテナのプロセスが NVML から見えないため、メモリと
  使用率だけで判定します。
- `--gpu-devices 0,1` のように明示した場合は、そのまま使います。番号はそのプロセスから
  見える GPU の中での順番です（`CUDA_VISIBLE_DEVICES`、Docker なら `--gpus '"device=6,7"'`）。

```sh
docker run --rm --gpus '"device=0,1"' --user "$(id -u):$(id -g)" -v "$PWD":/data \
  chemotype:gpu search --queries queries --index index --engine gpu --gpu-count 2 --out run
```

GPU が有利かどうかはマシン次第です。AVX-512 のコアが多いホストでは、CPU エンジンが GPU
1〜2 台と同等の速さになります（[性能](#性能)）。`--engine auto` は見積もりで選びます。

### 自動実行のための約束事

- **標準出力**は 1 行の JSON オブジェクト 1 個です。`ok` を見てください。失敗時は
  `error.code`・`error.message`・`error.hint`（と `error.details`）を読みます。
- **標準エラー**は JSON Lines の進捗です。結果の取得に使わないでください。
- **終了ステータス**は成功で `0`、失敗時はエラーコードごとに固定です。
- **対話はありません。** `--force` なしで既存の出力を上書きすることはなく、`--force` も
  scaf が作り、かつ scaf のファイルしか含まないディレクトリしか削除しません。
- **中断後の再開**には、まず `scaf inspect DIR` で公開状態を確認します。未公開なら
  `build` / `search` / `scan` を同じ引数で再実行すると、完了済みのタスクを再利用できます。
  `manifest.json` の公開後は、一時ファイルの削除中に中断しても結果を利用できます。
  `scaf verify DIR --deep` でファイルの整合性を確認できます。
- **保存形式 v3 への移行**に伴い、索引と検索結果の骨格キーに Arrow の 64 ビットオフセットを
  採用しました。旧形式のクエリ・索引・実行結果は元の入力から別のディレクトリに再作成するか、
  `--force` で置き換えてください。化学設定のダイジェストには形式番号が含まれるため、
  同じ入力でも再作成後はクエリと索引のダイジェストおよび `run_id` が変わります。
  v2 で中断した処理を再開するには旧版を使います。
  出力済みの TSV と Parquet は引き続き利用できます。
- **入力はスナップショット**: 読み込み中にファイルが変わると、何も公開せずに
  `CHECKSUM_CHANGED` で停止します。
- **決定的**: 同じ入力・同じ設定なら、出力テーブルはバイト単位で同じです。

プログラムや AI エージェント向けの詳しい約束事は [AGENTS.md](AGENTS.md)（英語）にあり、
同じ内容を `scaf describe` でデータとして取得できます。

<details>
<summary>エラーコード</summary>

| コード | 終了 | 主な原因 → 対処 |
|---|---|---|
| `USAGE` | 2 | 引数の誤り → `scaf describe` |
| `INPUT_INVALID` | 3 | 列が無い、`seed_id` が空・重複、空や破損したファイル → 入力を直す。`error.details` に該当箇所 |
| `CONFIG_INVALID` | 4 | 未知のキー、引用符なしの閾値、未知の編集規則 |
| `CONFIG_MISMATCH` | 5 | queries と index の化学設定や RDKit の版が違う → どちらかを作り直す |
| `CHECKSUM_CHANGED` | 6 | 読み込み中または中断後に入力ファイルが変わった → 元に戻して再実行（再開）か `--force` |
| `INDEX_CORRUPT` | 7 | 未公開・破損、または別の保存形式版の scaf が作ったディレクトリ → 作成コマンドを再実行、`scaf verify --deep` |
| `NO_VALID_REFERENCES` | 8 | 骨格が得られた参照が 0 件 → `smiles` 列を確認 |
| `OUTPUT_EXISTS` | 9 | `--out` が使用中 → 別のパスか `--force` |
| `NOT_FOUND` | 10 | パスやグループ ID が存在しない |
| `GPU_UNAVAILABLE` | 11 | CuPy が無い、デバイスが見えない、全デバイスが使用中 → `--engine cpu` か `auto` |
| `VERIFY_FAILED` | 12 | 整合性チェックの失敗。`error.details.checks` に一覧 |
| `IO_ERROR` | 13 | ディスク満杯、権限不足、パスがファイル → 原因を直して再実行（再開） |
| `SELFTEST_FAILED` | 14 | `scaf doctor` の例題が期待どおりの結果にならない |
| `CHEMISTRY_BROKEN` | 15 | このマシンの RDKit が組み込みの化学チェックに失敗（何も処理しない）→ Docker イメージか別の RDKit ビルドを使う |
| `INTERNAL` | 70 | バグ。標準エラーにトレースバック |
| `INTERRUPTED` | 130 | Ctrl-C / SIGTERM → 再実行（再開） |

</details>

## 仕組み

1. **正規化**: 各 SMILES を RDKit で読み、検索用のコピーから原子マップ・同位体・立体情報を
   除き、形式電荷は残し、炭素を含む最大のフラグメントを取ります。出力には元の SMILES を
   そのまま使います。
2. **キー**: 正準 Murcko 骨格（`RING`）。環が無い分子は親分子全体（`ACYCLIC`）。
   2 種類は互いに比較しません。
3. **フィンガープリント**にはバイナリ Morgan（半径 2・2048 ビット）を使います。
   `build` ではカタログのキーの重複を除いた後、各キーにつき 1 回だけ計算します。
4. **クラスタリング**: 参照骨格を決定的な Butina 法（閾値 0.65）でまとめます。未割り当ての
   近傍が最も多い骨格を中心とし、同数なら最小のキーを選びます。
5. **採用**: 外部骨格は、グループ内の参照と同一であるとき、グループ内の参照との Tanimoto の
   最大値が検索閾値（0.75）以上のとき、または有効な編集規則でいずれかの参照から生成される
   ときにそのグループに採用されます。判定はすべてビット数の整数演算で行います。

`build` はカタログを 256 シャードに分けて一意な骨格へ重複除去するので、検索は行ではなく
一意な骨格と参照を比較し、ON ビット数で候補を枝刈りします。`scan` は参照をフィンガー
プリントのビットの転置索引に持ち、外部ファイルを 1 回だけ読みます。どちらも同じ run
ディレクトリを作ります。

## 判定していること・していないこと

- 立体・同位体・原子マップは無視し、形式電荷は保持します。互変異性体の正規化や中和は
  行いません。
- 判定は **Murcko 骨格**で行います。側鎖は無視されますが、側鎖に環が加わると骨格が
  変わります。「コア X を含む全化合物」は部分構造検索の問題で、このツールの対象外です。
- `AROM_CH_N_1` は、6 員芳香環の芳香族 CH ⇔ N の置換をちょうど 1 か所だけ認めます
  （ベンゼン ⇔ ピリジン）。`[nH]` と 2 か所の置換は対象外です。
- 閾値 0.65 / 0.75 は出発点です。既知の化学系列（適合率・再現率）での較正はしていないので、
  ご自身のデータで調整してください。

## 性能

以下は保存形式 v3 に伴う `build` の変更前の測定値です。Intel Xeon Gold 6530 × 2
（64 コア / 128 スレッド、AVX-512）と NVIDIA RTX PRO 6000 Blackwell Server Edition を
搭載した 1 台のホストで Docker イメージを実行しました。生成した分子（[`benchmarks/`](benchmarks)
参照）と既定の設定（閾値 0.65 / 0.75、編集規則なし）を使っています。ハードウェアや
ソフトウェアのバージョンによって数値は変わります。

**6,000 万骨格の検索** — 合成骨格 60,000,000 件と参照骨格 1,068 件のうち、同じ種類の
骨格の組み合わせは 628 億ペアで、グループ–骨格ヒットは 261,769 件でした。エンジンごとに
ウォームアップ 1 回の後 30 回実行し、起動から結果の書き込みまでの CLI 全体の時間から
p50 と p95 を求めました。

| エンジン | CLI p50 | CLI p95 | スコア計算の実効速度 |
|---|---|---|---|
| `cpu`（128 ワーカー） | 3.13 秒 | 3.21 秒 | 毎秒 290 億ペア |
| `gpu`（1 台） | 5.41 秒 | 5.80 秒 | 毎秒 150 億ペア |
| `gpu`（2 台） | 4.37 秒 | 4.63 秒 | 毎秒 200 億ペア |

スコア計算の実効速度は `pairs_per_s = pairs_possible / score_s` です。分子は枝刈り前の
同じ種類の骨格の全ペア数、分母はワーカーの起動と中間ファイルの書き込みを含むシャード処理の
時間です。最終結果の集約と公開は別に計測します。検索結果の JSON には、ON ビット数の
上下限を満たすペア数 `pairs_within_bounds` も含まれます。

すべての実行で出力テーブルはバイト単位で一致しました。このホストでは CPU エンジンが最速でした。
どちらが速いかはコア数と命令セットで変わり、`--engine auto` はジョブごとに両方を見積もります。

**1 億行カタログの通し実行** — TSV 16 ファイル、100,000,000 行（うち 400 万行は除外。
生成器が意図的に不正な行を含めています）、シード 5,000 件 → 参照骨格 2,370 件・1,732 グループ。

| 工程 | 時間 | 速度 | 備考 |
|---|---|---|---|
| `build` | 515 秒 | 毎秒 20.0 万行 | 一意な骨格 32.2 万件、索引 1.6 GB、一時ディスク最大 3.2 GB、最大メモリ 171 MB（主プロセス）/ 428 MB（最大のワーカー） |
| `search`（cpu / gpu） | 1.1 秒 / 2.5 秒 | | グループ–骨格ヒット 21,302 件、グループ–化合物 6,310 万行。出力は一致 |
| `scan` | 517 秒 | 毎秒 19.9 万行 | `search` と同じテーブル |
| `export --level compounds` | 70 秒 | 毎秒 90 万行 | 6,310 万行、Parquet 500 MB（1,732 ファイル） |
| `verify --deep`（索引） | 9 秒 | | 全チェック合格 |

この測定では `build` と `scan` の速度は RDKit の処理（ワーカープロセス 1 個あたり毎秒約 1,600 行）で
決まりました。`search` が速いのは、重複を除いた骨格だけを比較するためです。

**1 スレッドでの FPSim2 との比較** — 上の索引の環骨格 321,977 件 × 参照の環骨格
2,348 件、閾値 0.75 で、3 つともヒット数は 22,697 件でした。

計測に含む処理は実装によって異なります。scaf はフィンガープリントと ON ビット数を
事前計算し、検索対象をソートしてから、カーネルを 1 回呼び出す時間を測りました。
FPSim2 はクエリごとに `similarity` を呼び出し、各クエリの SMILES 解析と Morgan
フィンガープリント生成も計測に含めました。データベースの作成とエンジンの初期化は
計測前に済ませています。毎秒ペア数は環骨格の全ペア数をそれぞれの計測時間で割った値です。

| 実装 | 時間 | 毎秒ペア数 |
|---|---|---|
| scaf ネイティブカーネル（AVX-512） | 2.6 秒 | 2.87 億 |
| FPSim2 0.7.5（SMILES でクエリを指定） | 14.5 秒 | 5,200 万 |
| scaf NumPy フォールバック | 40.6 秒 | 1,900 万 |

<details>
<summary>ベンチマークの実行方法</summary>

GPU テストイメージ（`chemotype:gpu-test`）の中で、リポジトリのルートから実行します。
このイメージには `benchmarks/` と `tests/` の分子生成器が入っています。

```sh
python benchmarks/make_catalog.py --rows 100000000 --seeds 5000 --files 16 --out cat100m
scaf cluster --seeds cat100m/seeds.tsv --out q5000
scaf build   --catalog cat100m/catalog.json --out idx100m
scaf search  --queries q5000 --index idx100m --engine cpu --out run_cpu   # --engine gpu も同様
scaf scan    --queries q5000 --catalog cat100m/catalog.json --out run_scan
scaf export  --run run_cpu --level compounds --out hits
scaf verify  --deep idx100m

head -n 2001 cat100m/seeds.tsv > seeds2000.tsv            # シード 2,000 件 → 骨格 1,068 件
scaf cluster --seeds seeds2000.tsv --out q2000
python benchmarks/make_synthetic_index.py --base-index idx100m --scaffolds 60000000 --out idx60m
python benchmarks/bench.py --repeats 30 --warmup 1 -- \
  search --queries q2000 --index idx60m --engine cpu --out run60       # gpu: --engine gpu --gpu-devices 0（または 0,1）

pip install fpsim2
python benchmarks/compare_fpsim2.py --index idx100m --queries q5000 --threshold 0.75 --out fpsim2
```

合成索引は実在の骨格のフィンガープリントから数ビットを反転させたもので、検索と検証は
できますが、書き出す化合物はありません。ディスクを約 18 GB 使います。

</details>

## 開発

```sh
docker build -t chemotype:test --target test .
docker run --rm chemotype:test                                   # 全テスト

# 作業ツリーに対して、イメージを作り直さずに
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/work/src \
  -v "$PWD":/work -w /work chemotype:test python -m pytest -p no:cacheprovider

# GPU テスト（CUDA デバイスが必要）
docker build -t chemotype:gpu-test --build-arg VARIANT=gpu --target test .
docker run --rm --gpus '"device=0"' chemotype:gpu-test
```

テストは次を確認します: 例題。`search`（cpu・gpu・reference）と `scan`（inverted・block・
auto）で、グループ・理由・スコア・同点処理・書き出した行が一致すること。ネイティブ
カーネルが全命令セットで NumPy カーネルと一致すること。閾値の境界。中断と再開（障害注入、
SIGTERM、ディスク満杯）の結果が中断しなかった場合とバイト単位で同じこと。`--force` と
エクスポートのロールバックの安全性。入力の境界ケース。GPU が見える環境では、デバイスの
カーネルが CPU カーネルとペア単位で一致すること（実際のメモリ不足からの回復と 2 デバイスでの
実行を含む）。

| パス | 内容 |
|---|---|
| `src/chemotype/` | パッケージ本体: CLI（`cli.py`）、化学処理（`chem.py`）、クラスタリング、索引作成、search、scan、export、verify |
| `src/chemotype/_ckernel.c` | ネイティブ CPU カーネル（任意の C 拡張） |
| `tests/` | pytest のテスト。`molgen.py` がテスト用の分子を生成 |
| `benchmarks/` | カタログと索引の生成、時間計測、FPSim2 との比較 |
| `examples/` | クイックスタートのデータ |
| `AGENTS.md` | プログラム・AI エージェント向けの操作の約束事 |

## コントリビュート

Issue と Pull Request を歓迎します。Pull Request の前にテスト（上記）を実行し、動作を変える
変更にはテストを付けてください。保存形式を変える場合は `src/chemotype/__init__.py` の
`FORMAT_VERSION` を上げてください。

## ライセンス

[Apache License 2.0](LICENSE)
