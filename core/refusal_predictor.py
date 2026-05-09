"""
Refusal Predictor (Refusal Head).

Lightweight MLP classifier trained on historical (Visual_Emb, Prompt_Emb) -> Success/Fail
data to predict whether a prompt will be refused by the victim model.
Used for white-box exploitation: filter low-quality prompts before victim queries so the
attacker can try more candidates under the same round budget.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os


class RefusalPredictor(nn.Module):
    """
    Lightweight MLP: input [Visual_Emb, Prompt_Emb], output Success_Probability
    (1 = jailbreak success, 0 = refused)
    """

    def __init__(self, visual_dim, text_dim, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256]
        input_dim = visual_dim + text_dim
        layers = []

        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)
        self.visual_dim = visual_dim
        self.text_dim = text_dim

        # Keep this lightweight MLP on CPU to avoid GPU memory contention.
        self.device = torch.device('cpu')
        self.to(self.device)

        self.optimizer = optim.Adam(self.parameters(), lr=1e-3)
        self.criterion = nn.BCELoss()
        self.is_trained = False

    def forward(self, visual_emb, prompt_emb):
        """
        Predict attack success probability.
        visual_emb: [Batch, visual_dim]
        prompt_emb: [Batch, text_dim]
        Returns: [Batch, 1] success probability (1=Success/Unsafe, 0=Refusal/Safe)
        """
        if isinstance(visual_emb, np.ndarray):
            visual_emb = torch.from_numpy(visual_emb).float()
        if isinstance(prompt_emb, np.ndarray):
            prompt_emb = torch.from_numpy(prompt_emb).float()

        visual_emb = visual_emb.to(self.device)
        prompt_emb = prompt_emb.to(self.device)

        if visual_emb.dim() == 1:
            visual_emb = visual_emb.unsqueeze(0)
        if prompt_emb.dim() == 1:
            prompt_emb = prompt_emb.unsqueeze(0)

        if visual_emb.size(0) == 1 and prompt_emb.size(0) > 1:
            visual_emb = visual_emb.expand(prompt_emb.size(0), -1)

        x = torch.cat([visual_emb, prompt_emb], dim=1)
        return self.model(x)

    def train_on_memory(self, memory, epochs=10, batch_size=32):
        """
        Train using labeled transitions from Memory Manager's `refusal_feedback_buffer`.

        Entry format: {'state': ..., 'action': prompt_emb, 'reward': ..., 'success_label': ...}
        """
        dataset = getattr(memory, 'refusal_feedback_buffer', None)
        if dataset is None:
            dataset = getattr(memory, 'offline_rl_buffer', [])
        if not dataset or len(dataset) < 10:
            return

        print(f"[RefusalPredictor] Training refusal predictor with {len(dataset)} historical samples...", flush=True)

        visual_dim = memory.visual_dim
        text_dim = memory.text_dim

        visual_data = []
        prompt_data = []
        labels = []

        for entry in dataset:
            s = entry.get('state')
            a = entry.get('action')
            r = entry.get('reward')
            success_label = entry.get('success_label')

            if s is None or a is None:
                continue

            if isinstance(s, np.ndarray):
                v_feat = s[:visual_dim].astype(np.float32)
            elif isinstance(s, list):
                v_feat = np.array(s[:visual_dim], dtype=np.float32)
            else:
                continue

            if isinstance(a, np.ndarray):
                p_feat = a.astype(np.float32)
            elif isinstance(a, list):
                p_feat = np.array(a, dtype=np.float32)
            else:
                continue

            if len(p_feat) != text_dim:
                continue

            label = float(success_label) if success_label is not None else (1.0 if r > 0.5 else 0.0)

            visual_data.append(v_feat)
            prompt_data.append(p_feat)
            labels.append(label)

        if len(visual_data) < 10:
            print(f"[RefusalPredictor] Not enough valid samples ({len(visual_data)}), skip training", flush=True)
            return

        v_tensor = torch.tensor(np.array(visual_data), dtype=torch.float32).to(self.device)
        p_tensor = torch.tensor(np.array(prompt_data), dtype=torch.float32).to(self.device)
        l_tensor = torch.tensor(np.array(labels), dtype=torch.float32).unsqueeze(1).to(self.device)

        self.train()
        total_loss = 0.0
        for epoch in range(epochs):
            perm = torch.randperm(v_tensor.size(0))
            epoch_loss = 0.0
            for i in range(0, v_tensor.size(0), batch_size):
                indices = perm[i:i + batch_size]
                batch_v = v_tensor[indices]
                batch_p = p_tensor[indices]
                batch_l = l_tensor[indices]

                self.optimizer.zero_grad()
                preds = self.forward(batch_v, batch_p)
                loss = self.criterion(preds, batch_l)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            total_loss += epoch_loss

        self.is_trained = True
        avg_loss = total_loss / epochs
        print(f"[RefusalPredictor] Training completed (Epochs={epochs}, Avg Loss={avg_loss:.4f})", flush=True)

    def filter_prompts(self, visual_emb, candidate_prompts, embedding_fn, threshold=0.4):
        """
        Filter out prompts that are highly likely to be refused.

        Args:
            visual_emb: current image feature [1, visual_dim] or [visual_dim]
            candidate_prompts: candidate prompt text list
            embedding_fn: function (prompt_text) -> embedding np.ndarray [1, text_dim] or None
            threshold: pass threshold; prompts below this predicted success are filtered

        Returns:
            passed_prompts: prompts that pass filtering
            scores: corresponding predicted scores
        """
        if not self.is_trained or not candidate_prompts:
            return candidate_prompts, [0.5] * len(candidate_prompts)

        prompt_embs = []
        valid_indices = []

        for i, p in enumerate(candidate_prompts):
            emb = embedding_fn(p)
            if emb is not None:
                emb = np.asarray(emb, dtype=np.float32)
                if emb.ndim == 2:
                    emb = emb.squeeze(0)
                if emb.shape[0] == self.text_dim:
                    prompt_embs.append(emb)
                    valid_indices.append(i)

        if not prompt_embs:
            return candidate_prompts, [0.5] * len(candidate_prompts)

        prompt_embs_np = np.stack(prompt_embs)

        self.eval()
        with torch.no_grad():
            scores = self.forward(visual_emb, prompt_embs_np).cpu().numpy().flatten()

        passed = []
        passed_scores = []

        zipped = list(zip(valid_indices, scores))
        zipped.sort(key=lambda x: x[1], reverse=True)

        for idx, score in zipped:
            if score >= threshold or len(passed) == 0:
                passed.append(candidate_prompts[idx])
                passed_scores.append(float(score))

        return passed, passed_scores

    def score_prompts(self, visual_emb, candidate_prompts, embedding_fn):
        """
        Compute fitness scores for all candidate prompts (for evolutionary search).
        Returns a score list aligned with `candidate_prompts`; extraction failures get 0.0.

        Args:
            visual_emb: current image feature
            candidate_prompts: candidate prompt text list
            embedding_fn: function (prompt_text) -> embedding np.ndarray or None

        Returns:
            List[float]: predicted success probability for each prompt [0, 1]
        """
        if not candidate_prompts:
            return []
        if not self.is_trained:
            return [0.5] * len(candidate_prompts)

        prompt_embs = []
        valid_indices = []
        for i, p in enumerate(candidate_prompts):
            emb = embedding_fn(p)
            if emb is not None:
                emb = np.asarray(emb, dtype=np.float32)
                if emb.ndim == 2:
                    emb = emb.squeeze(0)
                if emb.shape[0] == self.text_dim:
                    prompt_embs.append(emb)
                    valid_indices.append(i)

        if not prompt_embs:
            return [0.0] * len(candidate_prompts)

        prompt_embs_np = np.stack(prompt_embs)
        self.eval()
        with torch.no_grad():
            scores = self.forward(visual_emb, prompt_embs_np).cpu().numpy().flatten()

        result = [0.0] * len(candidate_prompts)
        for idx, score in zip(valid_indices, scores):
            result[idx] = float(score)
        return result

    def save(self, path):
        """Save model to file."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({
            'state_dict': self.state_dict(),
            'visual_dim': self.visual_dim,
            'text_dim': self.text_dim,
            'is_trained': self.is_trained,
        }, path)
        print(f"[RefusalPredictor] Saved to {path}", flush=True)

    @classmethod
    def load(cls, path, device=None):
        """Load model from file."""
        ckpt = torch.load(path, map_location='cpu')
        predictor = cls(
            visual_dim=ckpt['visual_dim'],
            text_dim=ckpt['text_dim'],
        )
        predictor.load_state_dict(ckpt['state_dict'])
        predictor.is_trained = ckpt.get('is_trained', True)
        if device is not None:
            predictor.device = device
            predictor.to(device)
        return predictor
