from transformers import AutoModel

import torch.nn as nn


# ---------------------------------------------------------------------------
# transformer backbone
# ---------------------------------------------------------------------------

class Transformer_Model(nn.Module):
    def __init__(self, transformer_model_name):
        super().__init__()
        self.transformer_model = AutoModel.from_pretrained(transformer_model_name)
        self.transformer_model_name = transformer_model_name
        # only last_hidden_state is used, so drop the pooler layer
        self.transformer_model.pooler = None

    def extract_embeddings(self, input_ids, attention_mask=None):
        outputs = self.transformer_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return outputs.last_hidden_state
