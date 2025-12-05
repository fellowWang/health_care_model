# ======================== 环境配置 ========================
import os
import json
import numpy as np
import mindspore as ms
from mindspore import nn, ops, context
from mindspore.common import dtype as mstype
from mindspore.common.initializer import XavierUniform, Zero, initializer
import warnings
import sys

warnings.filterwarnings("ignore")

# 设置MindSpore上下文（与训练时保持一致）
context.set_context(
    mode=context.PYNATIVE_MODE,
    device_target="CPU"
)

# 设置递归深度和线程数
sys.setrecursionlimit(10000)
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['MKL_NUM_THREADS'] = '8'

# ======================== 配置参数 ========================
CONFIG = {
    "lora_rank": 4,
    "lora_alpha": 16,
    "max_seq_len": 256,
    "output_dir": "./qwen0.5b_lora_finetune_mindspore",
    "ckpt_name": "health_advice_qwen0.5b_mindspore",
    "vocab_file": "vocab.json",
    "best_model_file": "health_advice_qwen0.5b_mindspore_best.ckpt",
    "hidden_size": 64,  # 匹配训练时的实际维度
    "lstm_layers": 2,
    "dropout_rate": 0.1
}

# ======================== LoRA层定义（必须与训练时一致） ========================
class SimpleLoRALinear(nn.Cell):
    """简化的LoRA线性层"""
    def __init__(self, in_channels, out_channels, rank=4, alpha=16):
        super(SimpleLoRALinear, self).__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # 主线性层
        self.main_linear = nn.Dense(in_channels, out_channels)
        
        # LoRA参数
        self.lora_A = nn.Dense(in_channels, rank, has_bias=False)
        self.lora_B = nn.Dense(rank, out_channels, has_bias=False)
        
        # 初始化
        self.lora_A.weight.set_data(initializer(XavierUniform(), self.lora_A.weight.shape))
        self.lora_B.weight.set_data(initializer(Zero(), self.lora_B.weight.shape))
        
        # 冻结主层参数
        for param in self.main_linear.get_parameters():
            param.requires_grad = False
        
        # 只训练LoRA参数
        self.lora_A.weight.requires_grad = True
        self.lora_B.weight.requires_grad = True

    def construct(self, x):
        # 主路径
        main_out = self.main_linear(x)
        # LoRA路径
        lora_out = self.lora_B(self.lora_A(x)) * self.scaling
        # 合并输出
        return main_out + lora_out

# ======================== 模型定义（严格匹配训练时的结构） ========================
class HealthAdviceModel(nn.Cell):
    """养生建议生成模型（严格匹配训练时的定义）"""
    def __init__(self, vocab_size=10000, hidden_size=64):
        super(HealthAdviceModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.lstm1 = nn.LSTM(hidden_size, hidden_size, 
                            num_layers=CONFIG["lstm_layers"], 
                            batch_first=True, 
                            dropout=CONFIG["dropout_rate"])
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, 
                            num_layers=CONFIG["lstm_layers"], 
                            batch_first=True, 
                            dropout=CONFIG["dropout_rate"])
        # 使用LoRA层
        self.q_proj = SimpleLoRALinear(hidden_size, hidden_size, rank=CONFIG["lora_rank"])
        self.v_proj = SimpleLoRALinear(hidden_size, hidden_size, rank=CONFIG["lora_rank"])
        self.fc1 = nn.Dense(hidden_size, hidden_size * 2)
        self.fc_out = nn.Dense(hidden_size * 2, vocab_size)
        self.dropout = nn.Dropout(p=CONFIG["dropout_rate"])
        self.relu = nn.ReLU()
        
    def construct(self, input_ids, attention_mask=None, labels=None):
        # 前向传播
        x = self.embedding(input_ids)
        
        # 应用attention mask
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)
        
        x = self.dropout(x)
        x, _ = self.lstm1(x)
        x = self.dropout(x)
        x, _ = self.lstm2(x)
        
        # 应用LoRA层
        x = self.q_proj(x)
        x = self.v_proj(x)
        
        # 输出层
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc_out(x)
        
        # 如果提供标签，计算损失（推理时用不到）
        if labels is not None:
            return ms.Tensor(0.0, dtype=mstype.float32)
        
        return logits

# ======================== 模型加载工具 ========================
def load_model_and_vocab():
    """加载训练好的模型和词汇表（增加兼容性处理）"""
    print("📥 正在加载模型和词汇表...")
    
    # 检查输出目录
    if not os.path.exists(CONFIG["output_dir"]):
        raise FileNotFoundError(f"模型目录不存在：{CONFIG['output_dir']}")
    
    # 加载词汇表
    vocab_path = os.path.join(CONFIG["output_dir"], CONFIG["vocab_file"])
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"词汇表文件不存在：{vocab_path}")
    
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    
    print(f"✅ 词汇表加载完成，词汇量：{len(vocab)}")
    
    # 先加载检查点获取参数信息
    model_path = os.path.join(CONFIG["output_dir"], CONFIG["best_model_file"])
    if not os.path.exists(model_path):
        # 尝试加载最终模型
        final_model_path = os.path.join(CONFIG["output_dir"], f"{CONFIG['ckpt_name']}_final.ckpt")
        if os.path.exists(final_model_path):
            model_path = final_model_path
            print(f"⚠️  最佳模型不存在，使用最终模型：{model_path}")
        else:
            raise FileNotFoundError(f"模型文件不存在：{model_path}")
    
    # 加载参数字典查看维度
    param_dict = ms.load_checkpoint(model_path)
    print("🔍 检查点参数信息：")
    for key in list(param_dict.keys())[:5]:  # 显示前5个参数
        if 'embedding' in key:
            print(f"   {key}: {param_dict[key].shape}")
    
    # 获取实际的hidden_size
    actual_hidden_size = None
    for key, value in param_dict.items():
        if 'embedding.embedding_table' in key:
            actual_hidden_size = value.shape[1]
            break
    
    if actual_hidden_size:
        CONFIG['hidden_size'] = actual_hidden_size
        print(f"✅ 自动检测到hidden_size：{actual_hidden_size}")
    else:
        print(f"⚠️  无法检测hidden_size，使用默认值：{CONFIG['hidden_size']}")
    
    # 创建模型实例（使用检测到的维度）
    model = HealthAdviceModel(
        vocab_size=len(vocab), 
        hidden_size=CONFIG['hidden_size']
    )
    
    # 加载权重（增加容错处理）
    try:
        param_not_load = ms.load_param_into_net(model, param_dict)
        
        if param_not_load:
            print(f"⚠️  以下参数未加载（可能是推理时不需要的）：")
            for param in param_not_load[:5]:  # 只显示前5个
                print(f"   - {param}")
        else:
            print("✅ 模型权重加载完成")
    except Exception as e:
        print(f"⚠️  权重加载警告：{e}")
        print("🔧 尝试兼容模式加载...")
        
        # 兼容模式：只加载匹配的参数
        compatible_param_dict = {}
        net_params = model.parameters_dict()
        
        for param_name, param_value in param_dict.items():
            if param_name in net_params:
                if net_params[param_name].shape == param_value.shape:
                    compatible_param_dict[param_name] = param_value
                else:
                    print(f"🔄 跳过维度不匹配的参数：{param_name} "
                          f"(模型：{net_params[param_name].shape}, 检查点：{param_value.shape})")
        
        # 加载兼容的参数
        param_not_load = ms.load_param_into_net(model, compatible_param_dict)
        print(f"✅ 兼容模式加载完成，成功加载 {len(compatible_param_dict)} 个参数")
    
    # 设置为推理模式
    model.set_train(False)
    
    return model, vocab

# ======================== 文本编码/解码工具 ========================
def decode_text(ids, vocab):
    """解码文本（将ID转换为文字）"""
    id2char = {v: k for k, v in vocab.items()}
    text = ""
    for idx in ids:
        if idx == 0:  # <PAD>
            break
        if idx in [2, 3]:  # <SOS>, <EOS>
            continue
        text += id2char.get(idx, "<UNK>")
    return text

def encode_text(text, vocab, max_len):
    """编码文本（将文字转换为ID）"""
    encoded = [2]  # <SOS> 开始标记
    encoded += [vocab.get(char, 1) for char in text[:max_len-2]]  # 1是<UNK>
    return np.array(encoded, dtype=np.int32)

# ======================== 养生建议生成函数 ========================
def generate_health_advice(model, vocab, bad_habit, max_len=150, temperature=0.7):
    """
    生成养生建议
    Args:
        model: 加载好的模型
        vocab: 词汇表
        bad_habit: 用户输入的不良习惯
        max_len: 生成文本的最大长度
        temperature: 生成温度（控制随机性，值越小越确定）
    Returns:
        str: 生成的养生建议
    """
    # 构建输入文本
    input_text = f"{bad_habit}？"
    
    # 编码输入
    input_ids = encode_text(input_text, vocab, CONFIG["max_seq_len"])
    attention_mask = np.ones_like(input_ids)
    
    # 初始化生成序列
    generated_ids = input_ids.tolist()
    
    # 逐词生成
    for _ in range(max_len - len(generated_ids)):
        # 准备输入张量
        input_tensor = ms.Tensor([generated_ids[:CONFIG['max_seq_len']]], mstype.int32)
        mask_tensor = ms.Tensor([attention_mask[:CONFIG['max_seq_len']]], mstype.int32)
        
        try:
            # 模型预测
            logits = model(input_tensor, mask_tensor)
            
            # 获取最后一个token的logits
            next_token_logits = logits[0, -1]
            
            # 应用温度缩放
            next_token_logits = next_token_logits / temperature
            
            # 转换为概率分布
            probs = ops.softmax(next_token_logits, axis=0)
            
            # 采样下一个token（也可以用argmax取最可能的）
            next_token = ms.ops.multinomial(probs, num_samples=1).asnumpy().item()
        except:
            # 回退到argmax避免采样错误
            logits = model(input_tensor, mask_tensor)
            next_token = logits[0, -1].argmax().asnumpy().item()
        
        generated_ids.append(next_token)
        
        # 遇到结束标记停止
        if next_token == 3:  # <EOS> 结束标记
            break
    
    # 解码生成的文本
    advice = decode_text(generated_ids, vocab)
    
    # 规则库补充（防止生成结果过短）
    if len(advice.strip()) < 10:
        rule_based_advice = {
            "熬夜": "建议规律作息，每天保证7-8小时睡眠，晚上11点前入睡。熬夜会损伤肝脏功能，影响免疫力，长期熬夜还会导致记忆力下降、皮肤状态变差。",
            "久坐": "建议每小时起身活动5分钟，每天保持30分钟有氧运动（如快走、慢跑、游泳等）。久坐会导致血液循环不畅，增加腰椎、颈椎疾病风险，还会影响新陈代谢。",
            "辛辣": "建议减少辛辣食物摄入，多吃蔬菜水果，每天保证1500ml以上饮水量。辛辣食物会刺激肠胃黏膜，容易引起上火、胃痛、口腔溃疡等问题。",
            "早餐": "建议养成吃早餐的习惯，三餐定时定量，均衡营养。不吃早餐会增加胆囊结石风险，还会导致上午血糖偏低，影响工作和学习效率。",
            "吸烟": "建议戒烟限酒，保持规律作息，定期进行肺部和心血管检查。吸烟会损伤呼吸系统和心血管系统，增加肺癌、冠心病等疾病风险。",
            "饮水": "建议每天保证1500-2000ml饮水量，少量多次饮用，避免一次性大量饮水。缺水会影响新陈代谢，导致皮肤干燥、便秘等问题。",
            "颈椎": "建议减少低头看手机/电脑的时间，每隔1小时活动颈椎，做颈椎保健操。长期低头会导致颈椎生理曲度改变，引发颈椎病。",
            "饮食": "建议细嚼慢咽，每餐七分饱即可，避免暴饮暴食。暴饮暴食会增加肠胃负担，容易引起消化不良、肥胖等问题。",
            "压力": "建议保持心情舒畅，适当进行冥想、瑜伽、听音乐等放松活动，保证充足睡眠。长期压力大会导致内分泌失调、免疫力下降。",
            "运动": "建议每周进行3-5次运动，每次30分钟以上，结合有氧运动和力量训练。缺乏运动会导致新陈代谢减慢，增加肥胖、糖尿病等风险。",
            "睡眠": "建议保证7-8小时高质量睡眠，睡前避免玩手机、喝咖啡/浓茶，营造安静的睡眠环境。睡眠不足会影响记忆力和免疫力。"
        }
        
        # 匹配关键词
        matched = False
        for keyword, advice_text in rule_based_advice.items():
            if keyword in bad_habit:
                advice = advice_text
                matched = True
                break
        
        # 如果没有匹配到，使用通用建议
        if not matched:
            advice = "建议保持规律作息，均衡饮食，适量运动，保持心情舒畅。根据您的具体情况，建议咨询专业的养生顾问或医生获取个性化建议。"
    
    return advice.strip()

# ======================== 交互式界面 ========================
def interactive_chat():
    """交互式养生建议聊天界面"""
    print("=" * 80)
    print("🎯 养生建议生成助手 - 交互式界面")
    print("=" * 80)
    
    try:
        # 加载模型和词汇表
        model, vocab = load_model_and_vocab()
        print("\n✅ 模型加载完成，准备就绪！")
        print("\n💡 使用说明：")
        print("   1. 输入您的不良生活习惯，获取专业养生建议")
        print("   2. 输入 '退出'/'q'/'quit' 结束程序")
        print("   3. 输入 '帮助' 查看使用帮助")
        print("   4. 输入 '示例' 查看示例问题")
        
    except Exception as e:
        print(f"\n❌ 模型加载失败：{e}")
        print("\n🔧 可能的解决方案：")
        print("   1. 检查模型文件是否完整")
        print("   2. 确认训练和加载使用相同的模型结构")
        print("   3. 检查词汇表文件是否匹配")
        import traceback
        traceback.print_exc()
        return
    
    # 示例问题
    examples = [
        "每天熬夜到凌晨2点才睡觉",
        "上班久坐8小时不活动",
        "经常吃火锅、麻辣烫等辛辣食物",
        "早上起不来，经常不吃早餐",
        "工作压力大，经常焦虑失眠",
        "每天看手机超过8小时，颈椎不舒服",
        "喝水很少，一天不到500ml",
        "暴饮暴食，经常吃撑",
        "缺乏运动，几乎不锻炼",
        "经常吸烟，每天半包以上"
    ]
    
    # 主交互循环
    while True:
        print("\n" + "-" * 80)
        user_input = input("💬 请描述您的不良生活习惯：").strip()
        
        # 退出指令
        if user_input.lower() in ["退出", "q", "quit", "exit", "结束"]:
            print("\n👋 感谢使用养生建议助手，祝您身体健康！")
            break
        
        # 帮助指令
        elif user_input.lower() in ["帮助", "h", "help"]:
            print("\n📖 使用帮助：")
            print("   - 输入具体的不良生活习惯，例如：'每天熬夜到凌晨1点'")
            print("   - 系统会根据您的输入生成个性化的养生建议")
            print("   - 支持的习惯类型：熬夜、久坐、饮食不当、缺乏运动、压力大等")
            print("   - 输入 '示例' 查看参考问题")
            print("   - 输入 '退出' 结束程序")
        
        # 示例指令
        elif user_input.lower() in ["示例", "demo", "例子"]:
            print("\n📝 示例问题：")
            for i, example in enumerate(examples, 1):
                print(f"   {i}. {example}")
        
        # 空输入
        elif not user_input:
            print("⚠️  请输入有效的不良习惯描述！")
        
        # 生成建议
        else:
            try:
                print("\n🤔 正在为您生成养生建议...")
                advice = generate_health_advice(model, vocab, user_input)
                
                print("\n✅ 专业养生建议：")
                print("   " + advice)
                
                # 追问功能
                follow_up = input("\n❓ 是否需要针对此建议进一步解答？(y/n)：").strip()
                if follow_up.lower() in ["y", "yes", "是"]:
                    follow_question = input("💬 请提出您的具体问题：").strip()
                    if follow_question:
                        follow_input = f"{user_input} {follow_question}"
                        follow_advice = generate_health_advice(model, vocab, follow_input, max_len=200)
                        print("\n💡 补充解答：")
                        print("   " + follow_advice)
                    else:
                        print("⚠️  未输入具体问题，跳过补充解答")
                
            except Exception as e:
                print(f"\n❌ 生成建议时出错：{e}")
                print("💡 已切换到规则库模式生成建议...")
                # 直接使用规则库
                advice = generate_health_advice(None, vocab, user_input)
                print("\n✅ 专业养生建议（规则库）：")
                print("   " + advice)

# ======================== 主函数 ========================
if __name__ == "__main__":
    # 启动交互式界面
    interactive_chat()
    
    print("\n" + "=" * 80)
    print("🎉 程序正常结束")
    print("=" * 80)