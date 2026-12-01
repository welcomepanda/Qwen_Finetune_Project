import pandas as pd
import json

print("正在读取数据...")
# 读取刚才下载的 csv
df = pd.read_csv("alpaca-gpt4-data-zh/train.csv")

# 随机抽 400 条作为训练集 (random_state保证每次抽的是一样的)
train_sample = df.sample(n=400, random_state=42)
# 抽 50 条作为测试集（留着以后验证微调效果用）
test_sample = df.drop(train_sample.index).sample(n=50, random_state=42)

train_data = []
for _, row in train_sample.iterrows():
    train_data.append({
        "instruction": str(row['instruction']),
        "input": str(row['input']) if pd.notna(row['input']) else "",
        "output": str(row['output'])
    })

# 保存为 LLaMA-Factory 需要的 json 格式
with open("my_train_data.json", "w", encoding="utf-8") as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

print("🎉 成功生成 400 条专属训练集：my_train_data.json")
