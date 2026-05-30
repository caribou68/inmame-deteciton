import os
import numpy as np

import torch
from datasets import Dataset

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# --- Workaround for transformers Unigram TypeError ---
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback
import tokenizers.models
original_unigram = tokenizers.models.Unigram

from huggingface_hub import login
import wandb

# 評価指標を計算する関数
def compute_metrics(pred):
    labels = pred.label_ids
    
    # 【修正】predictionsがタプルで返ってきた場合は、最初の要素（logits）を取り出す
    if isinstance(pred.predictions, tuple):
        predictions = pred.predictions[0]
    else:
        predictions = pred.predictions
        
    preds = predictions.argmax(-1)
    
    # 適合率(Precision), 再現率(Recall), F1スコアを計算
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    # 正解率(Accuracy)を計算
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

class PatchedUnigram:
    def __new__(cls, *args, **kwargs):
        vocab = kwargs.get('vocab')
        if vocab is None and len(args) > 0:
            vocab = args[0]
            
        if isinstance(vocab, dict):
            vocab = [(k, 0.0) for k in vocab.keys()]
            if 'vocab' in kwargs:
                kwargs['vocab'] = vocab
            else:
                args = (vocab,) + args[1:]
                
        return original_unigram(*args, **kwargs)

tokenizers.models.Unigram = PatchedUnigram
# -----------------------------------------------------

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

login()
os.environ["WANDB_PROJECT"] = "bart_inmame_judgement"
wandb.login()

# ---------------------------------------------------------
# 1. 設定
# ---------------------------------------------------------
# 日本語に対応したBARTモデルの指定。
# ここでは京都大学が公開している日本語BARTモデルを例として使用します。
# ※ 環境によってモデルが重い場合やロードに失敗する場合は、
# "facebook/bart-base" (英語メイン) などで動作確認を行えます。
MODEL_NAME = "ku-nlp/bart-base-japanese" 

# ファインチューニング後のモデル保存先ディレクトリ
OUTPUT_DIR = "./bart_inmame_model"

# ---------------------------------------------------------
# 2. データの準備（ダミーデータ）
# ---------------------------------------------------------
CSV_FILE_PATH = "data/inmame.csv"

print(f"Load data from {CSV_FILE_PATH}...")

# 辞書からHugging FaceのDatasetオブジェクトを作成
dataset = Dataset.from_csv(CSV_FILE_PATH)

# 学習用(80%)と残り(20%)に分割\
initial_split = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = initial_split["train"]
remaining_dataset = initial_split["test"]

# 2回目の分割：「残り(20%)」をさらに半分にし、「検証用(10%)」と「テスト用(10%)」に分ける
final_split = remaining_dataset.train_test_split(test_size=0.5, seed=42)
eval_dataset = final_split["train"]
test_dataset = final_split["test"]

print(f"データ分割完了: 学習用={len(train_dataset)}件, 検証用={len(eval_dataset)}件, テスト用={len(test_dataset)}件")

# ---------------------------------------------------------
# 3. トークナイザーとモデルのロード
# ---------------------------------------------------------
print(f"モデル '{MODEL_NAME}' をロードしています...")
# トークナイザーのロード
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 分類用モデルのロード（2クラス分類用）
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

for param in model.base_model.parameters():
    param.requires_grad = False

# ---------------------------------------------------------
# 4. データの前処理（トークナイズ）
# ---------------------------------------------------------
def preprocess_function(examples):
    # テキストをトークナイズ
    inputs = tokenizer(
        examples["text"], 
        truncation=True, 
        padding="max_length", 
        max_length=128
    )
    
    inputs["label"] = [int(l) for l in examples["label"]]
    
    return inputs

# 学習・評価データに前処理を適用
tokenized_train = train_dataset.map(preprocess_function, batched=True)
tokenized_eval = eval_dataset.map(preprocess_function, batched=True)
tokenized_test = test_dataset.map(preprocess_function, batched=True)

# ---------------------------------------------------------
# 5. 学習の設定 (TrainingArguments)
# ---------------------------------------------------------
# ※警告が出ないよう、evaluation_strategyをeval_strategyに変更しています
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=15,              # 学習エポック数
    per_device_train_batch_size=2,   # 学習時のバッチサイズ
    per_device_eval_batch_size=2,    # 評価時のバッチサイズ
    eval_strategy="epoch",           # エポックごとに評価を実行
    save_strategy="epoch",           # エポックごとにモデルを保存

    logging_dir="./logs",            # ログの保存先
    logging_steps=10,
    learning_rate=2e-5,              # 学習率
    weight_decay=0.01,               # 重み減衰（過学習防止）
    use_cpu=True,                    # GPUがない環境を想定して明示的にCPUを使用する場合はTrue（自動判定させるなら削除可）
    
    metric_for_best_model="eval_loss", # 評価基準をEval Lossにする
    greater_is_better=False,         # Lossは小さいほど良いためFalse
    load_best_model_at_end=True,
    
    report_to="wandb",
    run_name="test"
)

# ---------------------------------------------------------
# 6. Trainerの初期化と学習の実行
# ---------------------------------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

print("\n--- 学習を開始します ---")
trainer.train()

# モデルとトークナイザーの保存
print(f"\n学習完了。モデルを '{OUTPUT_DIR}' に保存します...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# ---------------------------------------------------------
# 7. 推論（テスト）の実行
# ---------------------------------------------------------

print("\n--- 未知のテストデータでの最終性能評価 ---")
# テストデータで予測を実行
test_results = trainer.predict(tokenized_test)

# テスト結果のスコアを表示
metrics = test_results.metrics
print(f"正解率 (Accuracy) : {metrics['test_accuracy']:.1%}")
print(f"適合率 (Precision): {metrics['test_precision']:.1%}")
print(f"再現率 (Recall)   : {metrics['test_recall']:.1%}")
print(f"F1スコア (F1)     : {metrics['test_f1']:.1%}")

from sklearn.metrics import classification_report
test_predictions = test_results.predictions[0] if isinstance(test_results.predictions, tuple) else test_results.predictions
# より詳細なレポートを出力
preds = np.argmax(test_predictions, axis=1)
print("\n▼ 詳細な分類レポート ▼")
print(classification_report(test_results.label_ids, preds, target_names=["偽韻豆", "韻豆"]))

print("\n--- テストデータの個別判定結果 ---")

# trainer.predict() で得られた「ロジット（確率に変換される前の生の値）」を抽出
logits = torch.tensor(test_predictions)
# ソフトマックス関数を適用して、0.0〜1.0 の確率（パーセンテージ）に変換
probabilities = torch.nn.functional.softmax(logits, dim=-1)

# ※テストデータが多い場合、コンソールが埋まってしまうため表示件数を制限します
# 全部見たい場合は `len(test_dataset)` を指定してください
DISPLAY_COUNT = 15

for i in range(min(DISPLAY_COUNT, len(test_dataset))):
    text = test_dataset["text"][i]
    true_label_id = test_dataset["label"][i]
    
    # クラス1（韻豆）の確率を取得
    fraud_prob = probabilities[i][1].item()
    
    # 確率から予測ラベルを決定
    pred_label = "韻豆" if fraud_prob > 0.5 else "偽韻豆"
    # 実際の正解ラベル
    actual_label = "韻豆" if true_label_id == 1 else "偽韻豆"
    
    # 正解か不正解か分かりやすくマークをつける
    is_correct = "✅ 正解" if pred_label == actual_label else "❌ 誤検知/見逃し"
    
    print(f"[{is_correct}]")
    print(f"セリフ: {text}")
    print(f"正解: {actual_label} | 判定: {pred_label} (韻豆確率: {fraud_prob:.1%})")
    print("-" * 60)

wandb.finish()
