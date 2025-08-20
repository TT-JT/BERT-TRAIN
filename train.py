from DataProc import DatasetProcess
from ModelTrain import ModelTrain
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification
)
import torch
import json

#加载配置文件——数据处理模块——模型训练模块
with open("bert_config.json","r")as f:
    bert_config=json.load(f)

print("\n完整配置参数:")
print(json.dumps(bert_config, ensure_ascii=False, indent=2, sort_keys=False))
#确定device
if bert_config["device"]=="auto":
    if torch.cuda.is_available():
        device=torch.device("cuda")
        torch.set_default_dtype(torch.float64)
    elif  torch.backends.mps.is_available():
        device=torch.device("mps")
        torch.set_default_dtype(torch.float32)
    else:
        device=torch.device("cpu")
else:
    device=torch.device(bert_config["device"])
print("模型训练device为: ",device)

#加载tokenizer
tokenizer = BertTokenizer.from_pretrained(bert_config["tokenizer_path"])

DP=DatasetProcess(bert_config["dataset_config"],tokenizer)
datasets=DP.split_datasets()
label_map=datasets.get("label_map")
train_dataset=datasets["train_dataset"]
val_dataset=datasets["val_dataset"]
print("训练集数量: ",len(train_dataset))
print("验证集数量: ",len(val_dataset))
print("训练集标签: ",datasets["unique_labels"])
print("标签映射: ",label_map)

print("开始加载模型")

model = BertForSequenceClassification.from_pretrained(
    bert_config["model_path"],
    num_labels=len(datasets["unique_labels"])
)
MT=ModelTrain(model,train_dataset,val_dataset,device,label_map,bert_config["train_config"])
MT.train_and_eval()
