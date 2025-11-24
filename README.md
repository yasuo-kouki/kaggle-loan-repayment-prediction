# Kaggle Playground Series S5E11: Loan Repayment Prediction

Playground Series Season 5 Episode 11（ローン返済可否予測, AUC 指標）の再現実験リポジトリです。  
初日から継続的に Notebook を公開し、木系モデルを中心に改良 → アンサンブル最適化まで取り組みました。

- タスク: `loan_paid_back`（0/1）の二値分類, 評価指標は ROC-AUC
- 主要成果: XGBoost → CatBoost → LightGBM → RandomForest の 4 木モデルアンサンブルを構築し、提出物の中で最高スコアを記録

## リポジトリ構成

```
kaggle-loan-repayment-prediction/
├─ README.md
├─ data/                     # train/test/sample_submission（手動配置）
├─ project/
│  ├─ data_analy...          # 探索・前処理用 Notebook 群
│  ├─ xgboost.ipynb          # 単体 XGBoost ベースライン
│  ├─ catboost.ipynb         # CatBoost + CatBoostInfo ログ
│  ├─ deeplearning.ipynb     # MLP による比較実験
│  ├─ forest-of-four-*.ipynb # 4 木モデルアンサンブル最適化
│  └─ catboost_info/         # CatBoost の学習ログ
├─ submit/                   # モデル別提出 CSV
└─ project/submission.csv    # 代表的な提出ファイル
```

> `data/` 内の CSV は Kaggle からダウンロードしてください（Git 管理外）。

## セットアップ

```bash
git clone https://github.com/<your-account>/kaggle-loan-repayment-prediction.git
cd kaggle-loan-repayment-prediction
pip install -U numpy pandas scikit-learn xgboost lightgbm catboost tensorflow matplotlib seaborn optuna
```

Jupyter Lab / Notebook で `project/` 配下を開き、以下の順序で実行するのがおすすめです。

1. `analysis.ipynb` で EDA・欠損/エンコード方針を決める
2. `xgboost.ipynb`, `xgboost_1.ipynb` で単一特徴量重要度やベースラインを把握
3. `catboost.ipynb`, `simple-catboost-model-for-predicting-loan.ipynb` でカテゴリ処理を強化
4. `deeplearning.ipynb` で DNN の比較を確認
5. `forest-of-four-xgb-lgb-cat-rf-ensemble.ipynb` で各モデル出力を結合し、重みを最適化

## モデリングログ（抜粋）

| フェーズ | 内容 | メモ |
| --- | --- | --- |
| Baseline | XGBoost + シンプル前処理 | 早い段階でフィードバックを得るために Notebook 公開 |
| Feature-wise AUC | 特徴量を 1 つずつ投入し AUC を可視化 | カテゴリ/数値の重要度を感覚で把握 |
| CatBoost 改良 | CatBoostInfo で学習過程を追跡し、学習率/深さを調整 | 欠損に強く、CV が安定 |
| Deep Learning | シンプル MLP + BatchNorm | 木系に劣るがメタ特徴として活用 |
| 4-tree Ensemble | XGB / LGBM / CatBoost / RF を加重 | `forest-of-four-*` Notebook で最適重みを探索 |

最終的に 4 木モデルアンサンブルが提出済みの中で最良の LB を記録しました（詳細スコアは `submit/` の CSV 履歴を参照）。

## データと前処理

- 目標列: `loan_paid_back`（0/1）
- ID 列除去後、カテゴリ列は Target Encoding / One-hot をケースに応じて採用
- 数値列は欠損平均補完 + 標準化をベース
- 与信関連フラグ（例: `application_signed_online`）やローン目的を派生特徴に変換

## 再現手順

1. Kaggle から `train.csv`, `test.csv`, `sample_submission.csv` をダウンロードし `data/` に配置
2. 上記ライブラリをインストール
3. `project/xgboost.ipynb` を起動しベースラインを実行
4. `project/catboost.ipynb` を実行、`catboost_info/` で学習推移を確認
5. 各モデルの予測を集約し、`project/forest-of-four-xgb-lgb-cat-rf-ensemble.ipynb` を実行して提出ファイルを生成

## 結果ファイル

- `submit/xgboost/`: Iteration ごとの単独 XGBoost 提出
- `submit/catboost/`: CatBoost 調整版
- `submit/deeplearning/`: DNN 出力
- `submit/catboost`, `submit/xgboost`, `submit/deeplearning`: 個別検証
- `submit/` 直下: アンサンブル提出履歴

## 学び / 今後の TODO

- CatBoost は欠損・カテゴリ混在データで強力、学習ログを解析してハイパラを詰めると安定
- 特徴量毎の単独 AUC を早期に可視化すると改善ポイントが明確
- 今後は Optuna 等で自動チューニング、Stacking/Ridge などメタ学習も導入予定# kaggle-loan-repayment-prediction
