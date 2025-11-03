import scipy.sparse as sp
from typing import Dict, List, Any
from sklearn.base import TransformerMixin, BaseEstimator
import numpy as np

try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    _TRANSFORMERS_AVAILABLE = True
except Exception:
    _TRANSFORMERS_AVAILABLE = False


class PrefitTfidfByColumn(TransformerMixin, BaseEstimator):
    """Apply a dict of prefit TF-IDF vectorizers to a DataFrame of raw text columns.

    Keys in tfidf_map are expected to be column names for raw inputs or
    names ending with '_processed'. For keys ending with '_processed', the
    corresponding raw column name is derived by stripping the suffix.
    """

    def __init__(self, tfidf_map: Dict[str, Any], columns_order: List[str] | None = None):
        self.tfidf_map = tfidf_map
        self.columns_order = columns_order

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        matrices = []
        keys = self.columns_order if self.columns_order else list(self.tfidf_map.keys())
        for key in keys:
            transformer = self.tfidf_map[key]
            col = key.replace('_processed', '')
            series = X[col].fillna('')
            matrices.append(transformer.transform(series))
        return sp.hstack(matrices)


class BertMeanEncoder(TransformerMixin, BaseEstimator):
    """Encode concatenated text columns with a BERT-like model and mean-pool token embeddings."""

    def __init__(self, model_name: str = 'distilbert-base-uncased', columns: List[str] | None = None, max_length: int = 128, device: str | None = None, batch_size: int = 16):
        self.model_name = model_name
        self.columns = columns or ['title', 'company_profile', 'description', 'requirements', 'benefits']
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None

    def _ensure_model(self):
        if not _TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers not available; install transformers to use BertMeanEncoder")
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._model is None:
            self._model = AutoModel.from_pretrained(self.model_name)
            if self.device is None:
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self._model.to(self.device)
            self._model.eval()

    def fit(self, X, y=None):
        return self

    @torch.no_grad()
    def transform(self, X):
        self._ensure_model()
        texts = (X[self.columns].fillna('').astype(str)).agg(' '.join, axis=1).tolist()
        embeddings = []
        batch_size = self.batch_size
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = self._tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors='pt')
            enc = {k: v.to(self.device) for k, v in enc.items()}
            outputs = self._model(**enc)
            last_hidden = outputs.last_hidden_state  # (bs, seq, dim)
            mask = enc['attention_mask'].unsqueeze(-1)  # (bs, seq, 1)
            masked = last_hidden * mask
            summed = masked.sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            mean_pooled = (summed / counts).cpu().numpy()
            embeddings.append(mean_pooled)
        arr = np.vstack(embeddings)
        return arr


class CombinedTfidfAndBert(TransformerMixin, BaseEstimator):
    """Combine prefit TF-IDF features with BERT mean-pooled embeddings via hstack."""

    def __init__(self, tfidf_map: Dict[str, Any], tfidf_order: List[str] | None = None, bert_model_name: str = 'distilbert-base-uncased', text_columns: List[str] | None = None, bert_max_length: int = 128, bert_batch_size: int = 16):
        self.tfidf = PrefitTfidfByColumn(tfidf_map, tfidf_order)
        self.bert = BertMeanEncoder(model_name=bert_model_name, columns=text_columns, max_length=bert_max_length, batch_size=bert_batch_size)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        tfidf_mat = self.tfidf.transform(X)
        bert_mat = self.bert.transform(X)
        bert_sparse = sp.csr_matrix(bert_mat)
        return sp.hstack([tfidf_mat, bert_sparse])


