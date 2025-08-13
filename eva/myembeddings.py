"""Wrapper around HuggingFace embedding models."""
from typing import Any, Dict, List, Optional
import torch
from pydantic import BaseModel, Extra, Field
from typing import List, Dict, Tuple, Iterable, Type, Union, Callable, Optional
from langchain.embeddings.base import Embeddings
from numpy import ndarray
from tqdm.autonotebook import trange
from transformers import BertTokenizer
from torch import nn, Tensor, device
import numpy as np
import logging
logger = logging.getLogger(__name__)
from setting import EMBEDDING_DEVICE, USE_MY

DEFAULT_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_INSTRUCT_MODEL = "hkunlp/instructor-large"
DEFAULT_EMBED_INSTRUCTION = "Represent the document for retrieval: "
DEFAULT_QUERY_INSTRUCTION = (
    "Represent the question for retrieving supporting documents: "
)


class MyEmbeddings(BaseModel, Embeddings):
    """Wrapper around sentence_transformers embedding models.

    To use, you should have the ``sentence_transformers`` python package installed.

    Example:
        .. code-block:: python

            from langchain.embeddings import HuggingFaceEmbeddings

            model_name = "sentence-transformers/all-mpnet-base-v2"
            model_kwargs = {'device': 'cpu'}
            hf = HuggingFaceEmbeddings(model_name=model_name, model_kwargs=model_kwargs)
    """

    client: Any  #: :meta private:
    model_name: Any
    """Model name to use."""
    cache_folder: Optional[str] = None
    """Path to store models. 
    Can be also set by SENTENCE_TRANSFORMERS_HOME environment variable."""
    model_kwargs: Dict[str, Any] = Field(default_factory=dict)
    """Key word arguments to pass to the model."""
    encode_kwargs: Dict[str, Any] = Field(default_factory=dict)
    """Key word arguments to pass when calling the `encode` method of the model."""

    def __init__(self, **kwargs: Any):
        """Initialize the sentence_transformer."""
        super().__init__(**kwargs)
        try:
            import sentence_transformers

        except ImportError as exc:
            raise ImportError(
                "Could not import sentence_transformers python package. "
                "Please install it with `pip install sentence_transformers`."
            ) from exc

        # self.client = sentence_transformers.SentenceTransformer(
        #     self.model_name, cache_folder=self.cache_folder, **self.model_kwargs
        # )
        self.client = self.model_name

    class Config:
        """Configuration for this pydantic object."""

        extra = Extra.forbid

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Compute doc embeddings using a HuggingFace transformer model.

        Args:
            texts: The list of texts to embed.

        Returns:
            List of embeddings, one for each text.
        """
        texts = list(map(lambda x: x.replace("\n", " "), texts))
        embeddings = self.encode(texts, **self.encode_kwargs)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Compute query embeddings using a HuggingFace transformer model.

        Args:
            text: The text to embed.

        Returns:
            Embeddings for the text.
        """
        text = text.replace("\n", " ")
        embedding = self.encode(text, **self.encode_kwargs)
        return embedding.tolist()
    
    def batch_to_device(self, batch, target_device: device):
        """
        send a pytorch batch to a device (CPU/GPU)
        """
        for key in batch:
            if isinstance(batch[key], Tensor):
                batch[key] = batch[key].to(target_device)
        return batch
    
    def _text_length(self, text: Union[List[int], List[List[int]]]):
        """
        Help function to get the length for the input text. Text can be either
        a list of ints (which means a single text as input), or a tuple of list of ints
        (representing several text inputs to the model).
        """

        if isinstance(text, dict):              #{key: value} case
            return len(next(iter(text.values())))
        elif not hasattr(text, '__len__'):      #Object has no len() method
            return 1
        elif len(text) == 0 or isinstance(text[0], int):    #Empty string or list of ints
            return len(text)
        else:
            return sum([len(t) for t in text])      #Sum of length of individual strings
    
    def encode(self, sentences: Union[str, List[str]],
             batch_size: int = 32,
             show_progress_bar: bool = None,
             output_value: str = 'sentence_embedding',
             convert_to_numpy: bool = True,
             convert_to_tensor: bool = False,
             device: str = None,
             normalize_embeddings: bool = False) -> Union[List[Tensor], ndarray, Tensor]:
        """
        Computes sentence embeddings

        :param sentences: the sentences to embed
        :param batch_size: the batch size used for the computation
        :param show_progress_bar: Output a progress bar when encode sentences
        :param output_value:  Default sentence_embedding, to get sentence embeddings. Can be set to token_embeddings to get wordpiece token embeddings. Set to None, to get all output values
        :param convert_to_numpy: If true, the output is a list of numpy vectors. Else, it is a list of pytorch tensors.
        :param convert_to_tensor: If true, you get one large tensor as return. Overwrites any setting from convert_to_numpy
        :param device: Which torch.device to use for the computation
        :param normalize_embeddings: If set to true, returned vectors will have length 1. In that case, the faster dot-product (util.dot_score) instead of cosine similarity can be used.

        :return:
            By default, a list of tensors is returned. If convert_to_tensor, a stacked tensor is returned. If convert_to_numpy, a numpy matrix is returned.
        """
        self.client.eval()
        tokenizer = BertTokenizer.from_pretrained('models/text2vec-large-chinese')
        if show_progress_bar is None:
            show_progress_bar = (logger.getEffectiveLevel()==logging.INFO or logger.getEffectiveLevel()==logging.DEBUG)

        if convert_to_tensor:
            convert_to_numpy = False

        if output_value != 'sentence_embedding':
            convert_to_tensor = False
            convert_to_numpy = False

        input_was_string = False
        if isinstance(sentences, str) or not hasattr(sentences, '__len__'): #Cast an individual sentence to a list with length 1
            sentences = [sentences]
            input_was_string = True

        if device is None:
            device = EMBEDDING_DEVICE

        self.client.to(device)

        all_embeddings = []
        length_sorted_idx = np.argsort([-self._text_length(sen) for sen in sentences])
        sentences_sorted = [sentences[idx] for idx in length_sorted_idx]

        for start_index in trange(0, len(sentences), batch_size, desc="Batches", disable=not show_progress_bar):
            sentences_batch = sentences_sorted[start_index:start_index+batch_size]
            features = tokenizer(sentences_batch, max_length=512, 
                                 truncation=True, padding='max_length', return_tensors='pt')
            features = self.batch_to_device(features, device)

            with torch.no_grad():
                out_features = self.client.forward(features["input_ids"], features["attention_mask"], features["token_type_ids"])

                # if output_value == 'token_embeddings':
                #     embeddings = []
                #     for token_emb, attention in zip(out_features[output_value], out_features['attention_mask']):
                #         last_mask_id = len(attention)-1
                #         while last_mask_id > 0 and attention[last_mask_id].item() == 0:
                #             last_mask_id -= 1

                #         embeddings.append(token_emb[0:last_mask_id+1])
                # elif output_value is None:  #Return all outputs
                #     embeddings = []
                #     for sent_idx in range(len(out_features['sentence_embedding'])):
                #         row =  {name: out_features[name][sent_idx] for name in out_features}
                #         embeddings.append(row)
                # else:   #Sentence embeddings
                #     embeddings = out_features[output_value]
                #     embeddings = embeddings.detach()
                #     if normalize_embeddings:
                #         embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

                #     # fixes for #522 and #487 to avoid oom problems on gpu with large datasets
                #     if convert_to_numpy:
                #         embeddings = embeddings.cpu()

                all_embeddings.extend(out_features)

        all_embeddings = [all_embeddings[idx] for idx in np.argsort(length_sorted_idx)]

        if convert_to_tensor:
            all_embeddings = torch.stack(all_embeddings)
        elif convert_to_numpy:
            all_embeddings = np.asarray([emb.cpu().numpy() for emb in all_embeddings])

        if input_was_string:
            all_embeddings = all_embeddings[0]

        return all_embeddings