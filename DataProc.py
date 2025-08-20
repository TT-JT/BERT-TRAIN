import pandas as pd
import numpy
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from typing import Dict,Any
import torch

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': encoding.get("token_type_ids", None),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class DatasetProcess():
    def __init__(self, dataset_config: Dict[str, Any], tokenizer):
        self.dataset_path=dataset_config["dataset_path"]
        self.val_dataset_path = dataset_config.get("val_dataset_path", "")
        self.content_column_name=dataset_config["content_column_name"]
        self.label_column_name=dataset_config["label_column_name"]
        self.test_size=dataset_config["test_size"]
        self.rd=dataset_config["random_state"]
        self.tokenizer=tokenizer
        try:
            self.df = pd.read_csv(self.dataset_path, encoding_errors="ignore").drop_duplicates(subset=self.content_column_name)
            no_use = dataset_config.get("no_use_label","")
            use_label=dataset_config.get("use_label","")
            if no_use:
                if isinstance(no_use, (list, tuple, set)):
                    self.df = self.df[~self.df[self.label_column_name].isin(no_use)]
                else:
                    self.df = self.df[self.df[self.label_column_name] != no_use]
            if use_label:
                if isinstance(use_label, (list, tuple, set)):
                    self.df = self.df[self.df[self.label_column_name].isin(use_label)]
        except Exception as e:
            print(f"加载数据失败: {str(e)}")

    def split_datasets(self):
        #先做标签映射：检查标签类型是否为数值类型，如果为字符/不为从0开始连续的标签，则转为0开始连续的数值
        label_map={}
        unique_labels = self.df[self.label_column_name].unique().tolist()
        is_int_like = all(isinstance(x, (int, numpy.integer)) for x in unique_labels)
        is_zero_indexed_contiguous = is_int_like and sorted(unique_labels) == list(range(len(unique_labels)))

        if not is_zero_indexed_contiguous:
            num_labels_list, unique_labels_ordered = self.df[self.label_column_name].factorize()
            for num, label in enumerate(unique_labels_ordered):
                label_map[label] = num
            self.df["train_label"] = num_labels_list
        else:
            for num, label in enumerate(sorted(unique_labels)):
                label_map[label] = num
            self.df["train_label"] = self.df[self.label_column_name].astype(int)

        train_df, val_df = train_test_split(
            self.df,
            test_size=self.test_size,
            random_state=self.rd,
            stratify=self.df["train_label"]
        )
        
        train_texts = [example for example in train_df[self.content_column_name]]
        train_labels = [example for example in train_df["train_label"]]
        val_texts = [example for example in val_df[self.content_column_name]]
        val_labels = [example for example in val_df["train_label"]]
        
        if isinstance(self.val_dataset_path, str) and len(self.val_dataset_path) > 0:
            val_df.to_csv(self.val_dataset_path, index=False)
        train_dataset = TextDataset(train_texts, train_labels, self.tokenizer)
        val_dataset = TextDataset(val_texts, val_labels, self.tokenizer)
        return {
            "unique_labels":unique_labels,
            "label_map":label_map,
            "train_dataset":train_dataset,
            "val_dataset":val_dataset
        }