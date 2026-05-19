import os

import torch
from datasets import Dataset

# --- Workaround for transformers Unigram TypeError ---
import tokenizers.models
original_unigram = tokenizers.models.Unigram

from huggingface_hub import login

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

# ---------------------------------------------------------
# 1. 設定
# ---------------------------------------------------------
# 日本語に対応したBARTモデルの指定。
# ここでは京都大学が公開している日本語BARTモデルを例として使用します。
# ※ 環境によってモデルが重い場合やロードに失敗する場合は、
# "facebook/bart-base" (英語メイン) などで動作確認を行えます。
MODEL_NAME = "ku-nlp/bart-base-japanese" 

# ファインチューニング後のモデル保存先ディレクトリ
OUTPUT_DIR = "./bart_fraud_model"

# ---------------------------------------------------------
# 2. データの準備（ダミーデータ）
# ---------------------------------------------------------
# 実際の運用では、CSVファイル等からpandasやdatasetsライブラリを使って実データを読み込みます。
# ラベル定義: 0 = 正常なメール, 1 = 詐欺メール（フィッシング、スパムなど）
dummy_data = {
    "text": [
        "お疲れ様です。明日の会議の資料を添付します。ご確認よろしくお願いします。",
        "【重要】あなたのアカウントがロックされました。以下のリンクからパスワードを再設定してください。",
        "今週末のバーベキューの件ですが、10時に代々木公園集合でお願いします。",
        "おめでとうございます！あなたは100万円の当選者に選ばれました。今すぐここをクリックして受け取ってください。",
        "プロジェクトの進捗報告です。現在のタスクは予定通り進んでいます。",
        "【警告】クレジットカードの不正利用が検知されました。至急アカウント情報を更新してください。"
    ],
    "label": [0, 1, 0, 1, 0, 1]
}

# 辞書からHugging FaceのDatasetオブジェクトを作成
dataset = Dataset.from_dict(dummy_data)
# 学習用(80%)と評価用(20%)に分割
dataset = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]

# ---------------------------------------------------------
# 3. トークナイザーとモデルのロード
# ---------------------------------------------------------
print(f"モデル '{MODEL_NAME}' をロードしています...")
# トークナイザーのロード
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 分類用モデルのロード（2クラス分類用）
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

# ---------------------------------------------------------
# 4. データの前処理（トークナイズ）
# ---------------------------------------------------------
def preprocess_function(examples):
    # テキストをモデルが処理できるトークンIDに変換します。
    # max_lengthは実際のメールの長さに応じて調整（ここでは128）
    return tokenizer(
        examples["text"], 
        truncation=True, 
        padding="max_length", 
        max_length=128
    )

# 学習・評価データに前処理を適用
tokenized_train = train_dataset.map(preprocess_function, batched=True)
tokenized_eval = eval_dataset.map(preprocess_function, batched=True)

# ---------------------------------------------------------
# 5. 学習の設定 (TrainingArguments)
# ---------------------------------------------------------
# ※警告が出ないよう、evaluation_strategyをeval_strategyに変更しています
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=50,              # 学習エポック数
    per_device_train_batch_size=2,   # 学習時のバッチサイズ
    per_device_eval_batch_size=2,    # 評価時のバッチサイズ
    eval_strategy="epoch",           # エポックごとに評価を実行
    save_strategy="epoch",           # エポックごとにモデルを保存
    load_best_model_at_end=True,
    logging_dir="./logs",            # ログの保存先
    logging_steps=10,
    learning_rate=2e-5,              # 学習率
    weight_decay=0.01,               # 重み減衰（過学習防止）
    use_cpu=True,                    # GPUがない環境を想定して明示的にCPUを使用する場合はTrue（自動判定させるなら削除可）
)

# ---------------------------------------------------------
# 6. Trainerの初期化と学習の実行
# ---------------------------------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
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
print("\n--- 推論テスト ---")
test_emails = [
    "システムメンテナンスのお知らせ。明日深夜2時から4時までシステムが停止します。",
    "【最終通告】未納料金があります。本日中に指定の口座に振り込まない場合、法的措置を取ります。",
    "【警告】クレジットカードの不正利用が検知されました。至急アカウント情報を更新してください。"
]

# 推論時は評価モードにする
model.eval()
with torch.no_grad():
    for email in test_emails:
        # 入力テキストのトークナイズ（PyTorchテンソルで返す）
        inputs = tokenizer(
            email, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=128
        )
        # 推論実行
        outputs = model(**inputs)
        # ロジットをソフトマックス関数で確率に変換
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # クラス1（詐欺メール）の確率を取得
        fraud_prob = predictions[0][1].item()
        
        # 確率が50%を超えていれば詐欺と判定
        pred_label = "詐欺メール" if fraud_prob > 0.5 else "正常メール"
        
        print(f"メール: {email}")
        print(f"判定: {pred_label} (詐欺確率: {fraud_prob:.1%})\n")
