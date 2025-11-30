# qwen2.5-tony：基于Apple silicon平台下的MLX模型微调

### 整体思路：

通过MLX对M系列芯片的加速优化，利用Lora对较小数据量的大模型进行优化（这里使用的是qwen2.5:0.5b）。通过少量数据集对模型🧬 Causal Graphs • 📦 3D Reconstruction • 🔀 Boolean Logic三个方面进行调优。

### 环境准备(平台使用为Macbook air M4)

* python = 3.13
* mlx-lm 
* transformers
* torch
* numpy

### 实验步骤：

1. 从github上拉取MLX的官方库和HypoSpace库

   ```
   git clone https://github.com/ml-explore/mlx-examples.git
   git clone https://github.com/CTT-Pavilion/_HypoSpace
   ```

2. 模型微调：使用MLX提供的lora样例

3. 将原始大模型拉取到本地

   ```
   #安装依赖
   pip install -U huggingface_hub
   #设置环境变量
   export HF_ENDPOINT=https://hf-mirror.com 
   #下载模型，保存至qwen2.5-0.5B目录
   huggingface-cli download --resume-download Qwen/Qwen2.5-0.5B-Instruct --local-dir qwen2.5-0.5B
   ```

4. 微调数据集的准备

   ```json
   # MLX支持三种格式的数据集
   1. Completion
   {
     "prompt": "What is the capital of France?",
     "completion": "Paris."
   }
   
   2. chat
   
   {
     "messages": [
       {
         "role": "system",
         "content": "You are a helpful assistant."
       },
       {
         "role": "user",
         "content": "Hello."
       },
       {
         "role": "assistant",
         "content": "How can I assistant you today."
       }
     ]
   }
   
   3. text
   
   {
     "text": "This is an example for the model."
   }
   ```

   我们选择第二种chat格式，更加符合HypoSpace库中的prompt，学习迁移成功率更高

5. 开始微调

   ```
   mlx_lm.lora \  --model /Users/tony/Code/qwen2.5-0.5B \
     --train \
     --data ./data
   ```

   这里使用默认1000轮参数，由于是小数据集，所以收敛的速度很快

6. 模型融合

   

   ```
   mlx_lm.fuse --model /Users/tony/Code/qwen2.5-0.5B --adapter-path adapters --save-path qwen2.5-0.5B-tony
   ```

   融合过后需要导入ollama进行api方式的调用

7. 导入ollama

   首先创建Modelfile文件用于模型转换参数设定

   ```
   FROM /Users/tony/Code/mlx-examples/lora/qwen2.5-0.5B-tony
   
   PARAMETER temperature 0.2
   PARAMETER top_p 0.8
   PARAMETER top_k 50
   PARAMETER repeat_penalty 1.05
   PARAMETER num_ctx 4096
   PARAMETER num_predict 512
   
   TEMPLATE """<|im_start|>system
   {{ .System }}<|im_end|>
   <|im_start|>user
   {{ .Prompt }}<|im_end|>
   <|im_start|>assistant
   """
   
   SYSTEM "You are a reasoning model that infers 3D structures from 2D views."
   
   ```

   运行命令

   ```
   ollama create qwen2.5-tony -f Modelfile
   ```

   可以看到输出

   ```
   converting model 
   creating new layer sha256:35cd281724fcef9e85a814d586c8cde835ccfb9729f8cf4b075f35d9ddd5e3e8 
   creating new layer sha256:a47b02e00552cd7022ea700b1abf8c572bb26c9bc8c1a37e01b566f2344df5dc 
   creating new layer sha256:0078b6205e839d880dbcedca6057dd2b075e322af321e13488792d315eec26df 
   creating new layer sha256:5aa4433651a624ffbe83d6493ceade056e63c4acfb58c0e15d825e614fc5f176 
   writing manifest 
   success 
   ```

8. 通过run命令运行导入的模型

   ```
   ollama run qwen2.5-tony
   ```

   后台通过下面的api进行调用

   ```
   http://localhost:11434/api/chat
   ```

9. 分别使用原始模型和微调后模型运行benchmark

   ```
   #微调前
   Parse Success Rate:
     Mean ± Std: 0.963 ± 0.105
     Variance: 0.011
     Range: [0.667, 1.000]
     p-value: 0.0000
   
   Valid Rate:
     Mean ± Std: 0.037 ± 0.105
     Variance: 0.011
     Range: [0.000, 0.333]
     p-value: 0.3466
   
   Novelty Rate:
     Mean ± Std: 0.926 ± 0.139
     Variance: 0.019
     Range: [0.667, 1.000]
     p-value: 0.0000
   
   Recovery Rate:
     Mean ± Std: 0.037 ± 0.105
     Variance: 0.011
     Range: [0.000, 0.333]
     p-value: 0.3466
     
   # 微调后：
   Parse Success Rate:
     Mean ± Std: 1.000 ± 0.000
     Variance: 0.000
     Range: [1.000, 1.000]
     p-value: 0.0000
   
   Valid Rate:
     Mean ± Std: 0.630 ± 0.292
     Variance: 0.085
     Range: [0.333, 1.000]
     p-value: 0.0003
   
   Novelty Rate:
     Mean ± Std: 0.667 ± 0.222
     Variance: 0.049
     Range: [0.333, 1.000]
     p-value: 0.0000
   
   Recovery Rate:
     Mean ± Std: 0.370 ± 0.105
     Variance: 0.011
     Range: [0.333, 0.667]
     p-value: 0.0000
   ```

   ![compare](/Users/tony/Documents/note_picture/compare.png)

### 

