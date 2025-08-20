import torch
import time
import os
import json
from tqdm import tqdm
from typing import Dict,Any
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification, 
    get_linear_schedule_with_warmup
)


class ModelTrain():
    def __init__(self,model,train_dataset,val_dataset,device,label_map,train_config:Dict[str,Any]):
        try:
            self.device=device
            self.model=model.to(self.device)
            self.train_config=train_config
            # self.tokenizer=tokenizer
            self.train_loader = DataLoader(train_dataset, batch_size=self.train_config["batch_size"], shuffle=True)
            self.val_loader = DataLoader(val_dataset, batch_size=self.train_config["batch_size"])
            self.total_epochs=train_config["epochs"]
            self.label_map=label_map
            # self.optimizer=AdamW(self.model.parameters(), lr=lr)
        except Exception as e:
            print(e)

    def train_epoch(self,epoch,optimizer,scheduler):
        #训练一个epoch
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        criterion = torch.nn.CrossEntropyLoss()
        num_steps = len(self.train_loader)
        loop = tqdm(self.train_loader, total=num_steps, desc=f"Epoch {epoch}/{self.total_epochs} [Train]")

        for step,batch in enumerate(loop):
            optimizer.zero_grad()

            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            logits = outputs.logits
            loss = criterion(logits, labels)

            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            total_loss += loss.item()

            loss.backward()
            optimizer.step()
            scheduler.step()  # 更新学习率调度器

            # 在进度条中显示当前批次的loss
            loop.set_postfix(loss=loss.item(), step=f"{step+1}/{num_steps}")

        return total_loss / len(self.train_loader), correct_predictions.float() / len(self.train_loader.dataset)

    def eval_model(self,epoch):
        #评估一个模型
        self.model.eval()
        total_loss = 0
        correct_predictions = 0
        criterion = torch.nn.CrossEntropyLoss()
    
        # 使用tqdm创建进度条
        loop = tqdm(self.val_loader, total=len(self.val_loader), desc=f"Epoch {epoch}/{self.total_epochs} [Val]")
    
        with torch.no_grad():
            for step, batch in enumerate(loop):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs =self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                logits = outputs.logits
                loss = criterion(logits, labels)

                _, preds = torch.max(logits, dim=1)
                correct_predictions += torch.sum(preds == labels)
                total_loss += loss.item()

                # 在进度条中显示当前批次的loss
                loop.set_postfix(loss=loss.item(), step=f"{step+1}/{len(self.val_loader)}")

        return total_loss / len(self.val_loader), correct_predictions.float() / len(self.val_loader.dataset)


    def train_and_eval(self):
        if self.train_config["train_type"]=="lora":
            #冻结基础参数
            self.model = prepare_model_for_kbit_training(self.model)
            #加载lora配置
            lora_config=self.train_config["lora_config"]
            LC=LoraConfig(
                r=lora_config["lora_r"],
                lora_alpha=lora_config["lora_alpha"],
                target_modules=lora_config["lora_target_modules"],
                lora_dropout=lora_config["lora_dropout"],
                bias=lora_config["bias"],
                task_type=lora_config["task_type"]
                )
            self.model=get_peft_model(self.model,LC)
        self.model.print_trainable_parameters()
        optimizer=AdamW(self.model.parameters(),lr=self.train_config["learning_rate"])
        self.model=self.model.to(self.device)
        # 创建学习率调度器
        total_steps = len(self.train_loader) * self.total_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,  # 预热步数
            num_training_steps=total_steps
        )
        if not os.path.exists(self.train_config.get("output_model_dir")):
            os.makedirs(self.train_config.get("output_model_dir"))
        save_dir=self.train_config.get("output_model_dir")
        label_map_path = f'{save_dir}/label_mapping.txt'
        with open(label_map_path, 'w', encoding='utf-8') as f:
            json.dump(self.label_map,f,ensure_ascii=False,indent=4)
        for epoch in range(1,self.total_epochs+1):
            start_time = time.time()
            print(f'\n开始训练第{epoch}个epoch，时间：{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time))}')
            
            # 训练
            train_loss, train_acc = self.train_epoch(epoch,optimizer, scheduler)
            # 验证
            val_loss, val_acc = self.eval_model(epoch)
        
            print(f'\nEpoch {epoch}/{self.total_epochs} 结果：')
            print(f'Train loss: {train_loss:.6f} | Train accuracy: {train_acc:.6f}')
            print(f'Val loss: {val_loss:.6f} | Val accuracy: {val_acc:.6f}')
            if epoch % self.train_config["save_per_epoch"]== 0:
                save_path = f'{save_dir}/lora_result_{epoch}epoch'
                torch.save(self.model, save_path)
                print(f'第{epoch}个epoch的LoRA适配器已保存至：{save_path}')
            
            end_time = time.time()
            time_diff = end_time - start_time
            print(f"该epoch耗时：{time_diff:.2f}秒")