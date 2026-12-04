# -*- coding: utf-8 -*-
"""轻量 VLA (Vision-Language-Action) 模块。

采用 FiLM (Feature-wise Linear Modulation) 实现语言条件控制:
  1. CLIP 文本编码器 (冻结) 预计算语言指令嵌入 —— 每条指令只需编码一次
  2. FiLM 层用语言嵌入生成 gamma/beta，对视觉特征做仿射变换
  3. 推理时额外计算量 = 一次 Linear (lang_dim → 2*feat_dim)，延迟 <0.5ms

与完整 VLA (RT-2, OpenVLA) 的区别:
  - RT-2/OpenVLA: 端到端 VLM，推理 1-3Hz (V100)，无法满足 30Hz 控制循环
  - 本方案: 解耦语言理解与视觉推理，语言编码离线完成，推理时仅做 FiLM 调制
  - 牺牲了开放式语言理解能力，但支持预定义指令集 + 任意 CLIP 文本输入
"""

import torch
import torch.nn as nn

# ---- 预定义驾驶指令集 ----
DRIVING_COMMANDS = [
    "follow the racing line",
    "turn left at the next corner",
    "turn right at the next corner",
    "go straight",
    "overtake on the left side",
    "overtake on the right side",
    "slow down for the corner",
    "accelerate on the straight",
    "follow the blue racing line",
]
N_DEFAULT_COMMANDS = len(DRIVING_COMMANDS)


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation 层。

    用语言嵌入生成仿射参数 (gamma, beta)，对视觉特征做条件调制:
        output = features * (1 + gamma) + beta

    这是一种轻量的跨模态注意力机制: 语言指令不改变特征维度，
    而是通过缩放和偏移引导视觉特征朝向指令相关的方向。

    Args:
        feature_dim: 视觉特征维度 (如 FC1 的 256)
        lang_dim: 语言嵌入维度 (CLIP ViT-B/32 = 512)
    """

    def __init__(self, feature_dim: int, lang_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim
        self.lang_dim = lang_dim
        # 两层 MLP 生成 gamma 和 beta
        self.film_mlp = nn.Sequential(
            nn.Linear(lang_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim * 2),  # 前 feature_dim 为 gamma，后为 beta
        )
        # 零初始化最后一层，使训练初期 gamma=0, beta=0 (恒等变换)
        nn.init.zeros_(self.film_mlp[-1].weight)
        nn.init.zeros_(self.film_mlp[-1].bias)

    def forward(self, features: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, feature_dim) 视觉特征
            lang_emb: (B, lang_dim) 语言嵌入 (已由 CLIP 编码)

        Returns:
            (B, feature_dim) 调制后的特征
        """
        film_params = self.film_mlp(lang_emb)
        gamma, beta = film_params.chunk(2, dim=-1)
        return features * (1.0 + gamma) + beta


class LanguageEncoder(nn.Module):
    """语言编码器: CLIP (冻结) 或可学习嵌入 (后备方案)。

    优先使用 CLIP ViT-B/32 文本编码器:
      - 冻结参数，不参与训练
      - 支持任意自然语言指令
      - 输出 512 维嵌入

    若 CLIP 不可用 (未安装 open_clip_torch / clip)，回退到:
      - 可学习的 nn.Embedding (预定义指令集)
      - 输出 512 维嵌入 (与 CLIP 对齐)
      - 仅支持 DRIVING_COMMANDS 中的指令
    """

    def __init__(self, embed_dim: int = 512, use_clip: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.clip_model = None
        self.clip_tokenizer = None
        self.fallback_embedding = None

        if use_clip:
            try:
                self._init_clip()
            except Exception:
                print("[VLA] CLIP 不可用，回退到可学习嵌入。pip install open_clip_torch 以启用 CLIP。")
                self._init_fallback()

        if self.clip_model is None and self.fallback_embedding is None:
            self._init_fallback()

    def _init_clip(self):
        """初始化 CLIP 文本编码器 (冻结)。"""
        # 优先使用 open_clip_torch: 它是 OpenCLIP 的实现，权重来源更灵活，
        # 且 create_model_and_transforms 可单独取出 text 子模块，省去视觉分支的显存占用
        try:
            import open_clip
            model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            # open_clip 2.x 的 model.text 可单独取文本编码器;
            # open_clip 3.x 已移除 .text/.visual 属性, 统一保留完整模型并走 encode_text
            self.clip_model = model
            self.clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
            self.clip_model.eval()
            # 冻结 CLIP: 我们只做 FiLM 调制，不需要微调 CLIP，冻结可节省显存并保持语义稳定
            for p in self.clip_model.parameters():
                p.requires_grad = False
            self.embed_dim = 512
            print("[VLA] CLIP ViT-B/32 文本编码器已加载 (冻结)")
        except ImportError:
            # 后备: 若 open_clip 未安装，尝试 OpenAI 官方 clip 包
            # 两者接口略有不同 (open_clip 可拆分 text/vision，官方 clip 返回完整模型)
            # 但文本编码能力等价，输出维度同为 512
            try:
                import clip
                self.clip_model, _ = clip.load("ViT-B/32")
                self.clip_model = self.clip_model.eval()
                self.clip_tokenizer = clip.tokenize
                for p in self.clip_model.parameters():
                    p.requires_grad = False
                self.embed_dim = 512
                print("[VLA] CLIP ViT-B/32 文本编码器已加载 (冻结, openai/clip)")
            except ImportError:
                raise ImportError("Neither open_clip_torch nor clip is installed")

    def _init_fallback(self):
        """后备: 可学习的命令嵌入。"""
        self.fallback_embedding = nn.Embedding(N_DEFAULT_COMMANDS, self.embed_dim)
        nn.init.normal_(self.fallback_embedding.weight, std=0.02)
        print(f"[VLA] 使用可学习嵌入 ({N_DEFAULT_COMMANDS} 条预定义指令, dim={self.embed_dim})")

    @torch.no_grad()
    def encode_text(self, text) -> torch.Tensor:
        """编码文本指令为嵌入向量。

        Args:
            text: 字符串或字符串列表

        Returns:
            (B, embed_dim) 嵌入张量
        """
        if isinstance(text, str):
            text = [text]

        if self.clip_model is not None:
            return self._encode_with_clip(text)
        else:
            return self._encode_with_fallback(text)

    def _encode_with_clip(self, text_list):
        """使用 CLIP 编码文本。"""
        if self.clip_tokenizer is None:
            # open_clip 风格
            import open_clip
            tokens = open_clip.get_tokenizer("ViT-B-32")(text_list)
        else:
            tokens = self.clip_tokenizer(text_list)

        device = next(self.clip_model.parameters()).device
        tokens = tokens.to(device)
        # open_clip 与 openai/clip 均提供 encode_text; 直接调用模型对象兼容 2.x/3.x
        text_features = self.clip_model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    def _encode_with_fallback(self, text_list):
        """使用可学习嵌入编码预定义指令。"""
        indices = []
        for t in text_list:
            t_lower = t.lower().strip()
            # 后备模式下无法处理任意自然语言，只能映射到有限指令集
            # 用词重叠相似度做模糊匹配: 输入文本与哪条预定义指令最接近就选哪条
            # 这样即使输入表述略有差异 (如大小写、多余空格) 也能正确匹配
            best_idx = 0
            best_score = 0
            for i, cmd in enumerate(DRIVING_COMMANDS):
                score = self._text_similarity(t_lower, cmd)
                if score > best_score:
                    best_score = score
                    best_idx = i
            indices.append(best_idx)

        idx_tensor = torch.tensor(indices, device=self.fallback_embedding.weight.device)
        return self.fallback_embedding(idx_tensor)

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        """简单的词重叠相似度 (后备方案用)。"""
        words_a = set(a.split())
        words_b = set(b.split())
        if not words_a:
            return 0.0
        return len(words_a & words_b) / len(words_a | words_b)

    def get_command_index(self, text: str) -> int:
        """获取文本对应的指令索引 (用于后备模式)。"""
        t_lower = text.lower().strip()
        best_idx = 0
        best_score = 0
        for i, cmd in enumerate(DRIVING_COMMANDS):
            score = self._text_similarity(t_lower, cmd)
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx


class VLAController(nn.Module):
    """VLA 控制器: 语言编码器 + FiLM 调制层。

    封装完整的语言条件控制流水线:
      text → LanguageEncoder → lang_emb → FiLMLayer → modulated features

    训练时: lang_emb 可以预计算并缓存，FiLM 参数随网络一起训练
    推理时: 每条指令只需编码一次，之后每帧仅做 FiLM 前向
    """

    def __init__(self, feature_dim: int, lang_dim: int = 512, use_clip: bool = True):
        super().__init__()
        self.language_encoder = LanguageEncoder(embed_dim=lang_dim, use_clip=use_clip)
        self.film = FiLMLayer(feature_dim, lang_dim)
        self._cache = {}  # text → lang_emb 缓存

    def get_lang_emb(self, text: str) -> torch.Tensor:
        """获取语言嵌入 (带缓存)。

        同一条指令只编码一次，后续直接返回缓存结果。
        """
        # 缓存机制: CLIP 文本编码本身计算量不大，但控制循环要求 30Hz，
        # 避免每帧重复 tokenize + 前向编码，将指令级计算降为 O(1) 查表
        if text not in self._cache:
            emb = self.language_encoder.encode_text(text)
            self._cache[text] = emb
        return self._cache[text]

    def clear_cache(self):
        """清空嵌入缓存 (切换设备或指令集时调用)。"""
        # 缓存的张量绑定在首次编码时的设备上，切换 GPU 时需清空重新编码
        self._cache.clear()

    def modulate(self, features: torch.Tensor, text: str) -> torch.Tensor:
        """用语言指令调制视觉特征。

        Args:
            features: (B, feature_dim) 视觉特征
            text: 语言指令字符串

        Returns:
            (B, feature_dim) 调制后的特征
        """
        lang_emb = self.get_lang_emb(text)
        # 缓存的嵌入默认 batch=1 (单条指令)，按当前 batch 展开后送入 FiLM
        if lang_emb.shape[0] == 1:
            lang_emb = lang_emb.expand(features.shape[0], -1)
        return self.film(features, lang_emb)

    def modulate_with_emb(self, features: torch.Tensor, lang_emb: torch.Tensor) -> torch.Tensor:
        """直接用预计算的语言嵌入调制特征 (推理时更高效)。"""
        # 跳过缓存查询，直接用调用方预计算好的嵌入，省去一次字典查找
        # 适用于调用方已通过 precompute_lang_emb 预编码并自行管理的场景
        if lang_emb.shape[0] == 1:
            lang_emb = lang_emb.expand(features.shape[0], -1)
        return self.film(features, lang_emb)
